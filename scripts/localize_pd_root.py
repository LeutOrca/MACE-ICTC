#!/usr/bin/env python3
"""PD Guard Root-Cause Localization.

Loads an MBD checkpoint, runs a single diagnostic forward with per-atom/pair
spectral contribution data, and identifies the atoms and pairs most responsible
for coupling matrix non-positive-definiteness.

Usage:
    conda activate ictc
    python scripts/localize_pd_root.py \
        --checkpoint ../archive/1-train-real-20260627/mol-crystals/mbd_eager_200ep/model.pth \
        --data-dir ../data/mace-ictc-test/mol-crystals
"""
from __future__ import annotations

import argparse, json, os, sys, numpy as np

_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo not in sys.path:
    sys.path.insert(0, _repo)

import torch
import h5py
from mace_ictc.models.pure_cartesian_ictd_fix import PureCartesianICTDFix
from mace_ictc.models.pure_cartesian_ictd_layers import _split_irreps
from mace_ictc.data.datasets import H5Dataset
from mace_ictc.data.collate import collate_fn_h5
from mace_ictc.models.radial_basis import mace_radial_embedding
from mace_ictc.models.ictd_irreps import direction_harmonics_all
from torch.utils.data import DataLoader


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--top-k", type=int, default=20, help="Number of top pairs to report")
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    dtype = torch.float64

    # Load model
    ckpt = torch.load(args.checkpoint, map_location=device)
    state = ckpt.get("e3trans_state_dict", ckpt)
    arch = ckpt.get("model_hyperparameters", ckpt.get("training_hyperparameters", {}))
    atomic_numbers = arch.get("atomic_numbers", [1, 6, 8])

    model = PureCartesianICTDFix(
        max_embed_radius=float(arch.get("max_radius", 5.0)),
        main_max_radius=float(arch.get("max_radius", 5.0)),
        main_number_of_basis=int(arch.get("number_of_basis", 8)),
        hidden_dim_conv=int(arch.get("channels", 32)),
        hidden_dim_sh=int(arch.get("hidden_dim_sh", 64)),
        hidden_dim=64,
        channel_in2=32, embedding_dim=16, max_atomvalue=10,
        atomic_numbers=list(atomic_numbers),
        num_interaction=int(arch.get("num_interaction", 1)),
        function_type_main=arch.get("function_type", "bessel"),
        lmax=int(arch.get("lmax", 2)),
        ictd_fix_route="baseline",
        ictd_fix_product_backend="ictd-bridge-u",
        save_contraction_order=int(arch.get("correlation", 1)),
        avg_num_neighbors=float(arch.get("avg_num_neighbors", 76)),
        device=device, internal_compute_dtype=dtype,
        long_range_dispersion_mode="mbd-slq",
        mbd_anisotropic_polarizability=True,
        mbd_operator_backend="edge_sparse",
        dispersion_slq_num_probes=4, dispersion_slq_lanczos_steps=8,
        ictd_fix_interaction_init="identity",
        ictd_fix_conv_tp_scale_init="none",
        angular_basis="ictd",
        polynomial_cutoff_p=6,
    ).to(device=device, dtype=dtype)
    model.load_state_dict(state, strict=False)
    model.eval()

    # Load one val batch
    ds = H5Dataset(prefix="val", data_dir=args.data_dir)
    loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_fn_h5)
    batch = next(iter(loader))
    pos = batch[0].to(device=device, dtype=dtype)
    A = batch[1].to(device)
    batch_idx = batch[2].to(device)
    edge_src = batch[5].to(device)
    edge_dst = batch[6].to(device)
    edge_shifts = batch[7].to(device=device, dtype=dtype)
    cell = batch[8].to(device=device, dtype=dtype)

    # Compute edge vectors
    edge_batch_idx = batch_idx[edge_src.long()]
    edge_cells = cell[edge_batch_idx]
    shift_vecs = torch.einsum("ni,nij->nj", edge_shifts, edge_cells)
    edge_vec = pos[edge_dst] - pos[edge_src] + shift_vecs
    edge_length = edge_vec.norm(dim=1)
    n = edge_vec / edge_length.clamp(min=1e-8).unsqueeze(-1)

    N = pos.shape[0]
    Y_list = direction_harmonics_all(n, model.ictd_fix_edge_lmax)
    edge_attrs = {l: Y_list[l].to(dtype=dtype).unsqueeze(-2) for l in range(model.ictd_fix_edge_lmax + 1)}
    edge_feats = mace_radial_embedding(edge_length, r_max=model.max_radius,
                                        number_of_basis=model.number_of_basis,
                                        function_type=model.function_type,
                                        polynomial_cutoff_p=model.polynomial_cutoff_p,
                                        sqrt_num_basis_norm=model.radial_sqrt_num_basis).to(dtype=dtype)
    edge_index = torch.stack([edge_src, edge_dst], dim=0)
    compact_idx = model.atomic_number_to_index[A.long()]
    node_attrs = torch.nn.functional.one_hot(compact_idx, num_classes=model.num_elements).to(dtype=dtype)
    h = model.node_embedding(node_attrs)

    # Get last preproduct state and disp features
    last_preproduct_state = None
    for layer_idx, (interaction, product) in enumerate(zip(model.interactions, model.products)):
        message, sc = interaction(node_attrs=node_attrs, node_feats=h, edge_attrs=edge_attrs,
                                  edge_feats=edge_feats, edge_index=edge_index, edge_mask=None,
                                  edge_env=None, node_type_idx=compact_idx, sync_after_scatter=None)
        h = product(node_feats=message, sc=sc, node_attrs=node_attrs)
        if layer_idx == model.num_interaction - 1:
            last_preproduct_state = message

    disp_l2 = None
    if last_preproduct_state is not None and model.lmax >= 2:
        disp_l2 = _split_irreps(last_preproduct_state, model.channels, model.lmax)[2]

    disp_feat = h if h.shape[-1] == model.channels else \
        _split_irreps(h, model.channels, model.lmax)[0].reshape(N, model.channels)

    # Run diagnostics with localization
    print("Running PD localization diagnostic...")
    diag = model.dispersion.term.run_diagnostics(
        node_feats=disp_feat, batch=batch_idx, edge_src=edge_src,
        edge_dst=edge_dst, edge_vec=edge_vec, l2_feats=disp_l2, cell=cell,
        return_localization=True,
    )

    loc = diag.get("localization", {})
    if not loc:
        print("ERROR: localization data not captured. Check return_localization=True in run_diagnostics().")
        sys.exit(1)

    # --- Analyze per-atom Gershgorin contributions ---
    all_gersh = np.concatenate([np.atleast_1d(g) for g in loc["per_atom_gersh"]])
    all_omega = np.concatenate([np.atleast_1d(o) for o in loc["per_atom_omega"]])
    atom_nums = A.numpy()[:len(all_gersh)] if len(all_gersh) <= len(A) else A.numpy()

    print(f"\n=== Per-Atom Gershgorin Spectral Contributions ===")
    print(f"Atoms: {len(all_gersh)}, max Gershgorin: {all_gersh.max():.4f}, mean: {all_gersh.mean():.4f}")
    top_atoms = np.argsort(all_gersh)[-args.top_k:][::-1]
    print(f"\nTop-{args.top_k} atoms (highest Gershgorin = biggest spectral contributors):")
    print(f"{'Atom':>5} {'gersh':>8} {'omega':>8} {'Z':>4}")
    print("-" * 30)
    elem_names = {1: "H", 6: "C", 8: "O", 7: "N", 79: "Au"}
    for a in top_atoms:
        z = int(atom_nums[a]) if a < len(atom_nums) else 0
        print(f"{a:>5} {all_gersh[a]:>8.4f} {all_omega[a]:>8.4f} {elem_names.get(z,str(z)):>4}")

    # --- Analyze per-pair block contributions ---
    all_li = np.concatenate([np.atleast_1d(d["li"]) for d in loc["per_pair_blocks"]])
    all_lj = np.concatenate([np.atleast_1d(d["lj"]) for d in loc["per_pair_blocks"]])
    all_dist = np.concatenate([np.atleast_1d(d["dist"]) for d in loc["per_pair_blocks"]])
    all_pair_contrib = np.concatenate([np.atleast_1d(d["pair_contrib"]) for d in loc["per_pair_blocks"]])
    all_block_norm = np.concatenate([np.atleast_1d(d["block_norm"]) for d in loc["per_pair_blocks"]])

    print(f"\n=== Per-Pair Block Contributions ===")
    print(f"Total pairs: {len(all_li)}, max pair contrib: {all_pair_contrib.max():.6f}")
    top_pairs = np.argsort(all_pair_contrib)[-args.top_k:][::-1]
    print(f"\nTop-{args.top_k} pairs (highest ||block||/(Omega_i*Omega_j)):")
    print(f"{'i':>5} {'j':>5} {'dist(Å)':>8} {'||block||':>10} {'contrib':>10} {'pair_type':>10}")
    print("-" * 55)
    for p in top_pairs:
        i, j = int(all_li[p]), int(all_lj[p])
        zi = int(atom_nums[i]) if i < len(atom_nums) else 0
        zj = int(atom_nums[j]) if j < len(atom_nums) else 0
        pair_type = f"{elem_names.get(zi,'?')}-{elem_names.get(zj,'?')}"
        print(f"{i:>5} {j:>5} {all_dist[p]:>8.3f} {all_block_norm[p]:>10.6f} {all_pair_contrib[p]:>10.6f} {pair_type:>10}")

    # --- Summary statistics ---
    print(f"\n=== Summary ===")
    print(f"rho_M_max: {diag.get('rho_M_max', 'N/A'):.4f}")
    print(f"pd_guard_triggered: {diag.get('pd_guard_triggered', 'N/A')}")
    print(f"B_eigval_min_mean: {diag.get('B_eigval_min_mean', 'N/A'):.4f}")

    # --- Save for plotting ---
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        loc_out = {
            "per_atom_gersh": all_gersh.tolist(),
            "per_atom_omega": all_omega.tolist(),
            "atom_numbers": atom_nums[:len(all_gersh)].tolist(),
            "top_atoms_gersh": [(int(a), float(all_gersh[a])) for a in top_atoms],
            "top_pairs": [
                {"i": int(all_li[p]), "j": int(all_lj[p]),
                 "dist": float(all_dist[p]), "block_norm": float(all_block_norm[p]),
                 "contrib": float(all_pair_contrib[p])}
                for p in top_pairs
            ],
            "rho_M_max": diag.get("rho_M_max", 0),
            "pd_guard_triggered": diag.get("pd_guard_triggered", 0),
        }
        path = os.path.join(args.out_dir, "pd_localization.json")
        with open(path, "w") as f:
            json.dump(loc_out, f, indent=2)
        print(f"\nLocalization data saved to {path}")


if __name__ == "__main__":
    main()
