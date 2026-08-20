"""Torch evaluation helpers for matched electrostatic-head ablations."""

from __future__ import annotations

import torch

from mace_ictc.utils.tensor_utils import map_tensor_values


def _graph_sum(values: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
    per_atom = values.reshape(values.shape[0], -1).sum(dim=1)
    return values.new_zeros(num_graphs).index_add(0, batch, per_atom)


def _move_batch(batch, *, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    extras = batch[10] if len(batch) > 10 else {}
    cell = batch[8].to(device=device, dtype=dtype)
    total_charge = extras.get("total_charge")
    if total_charge is None:
        total_charge = torch.zeros(cell.shape[0], device=device, dtype=dtype)
    else:
        total_charge = total_charge.to(device=device, dtype=dtype).reshape(-1)
    force_mask = extras.get("force_mask")
    if force_mask is None:
        force_mask = torch.ones(batch[0].shape[0], device=device, dtype=torch.bool)
    else:
        force_mask = force_mask.to(device=device, dtype=torch.bool).reshape(-1)
        if force_mask.numel() != batch[0].shape[0]:
            raise ValueError("force_mask must contain one value per atom")
    return {
        "pos": batch[0].to(device=device, dtype=dtype),
        "atomic_numbers": batch[1].to(device=device, dtype=torch.long),
        "batch": batch[2].to(device=device, dtype=torch.long),
        "reference_force": batch[3].to(device=device, dtype=dtype),
        "reference_energy": batch[4].to(device=device, dtype=dtype).reshape(-1),
        "edge_src": batch[5].to(device=device, dtype=torch.long),
        "edge_dst": batch[6].to(device=device, dtype=torch.long),
        "edge_shifts": batch[7].to(device=device, dtype=dtype),
        "cell": cell,
        "total_charge": total_charge,
        "force_mask": force_mask,
    }


def _forward_energy_force(
    model,
    tensors: dict[str, torch.Tensor],
    *,
    atomic_energy_keys: torch.Tensor,
    atomic_energy_values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    pos = tensors["pos"].detach().requires_grad_(True)
    output = model(
        pos,
        tensors["atomic_numbers"],
        tensors["batch"],
        tensors["edge_src"],
        tensors["edge_dst"],
        tensors["edge_shifts"],
        tensors["cell"],
        total_charge=tensors["total_charge"],
    )
    atom_energy = output[0] if isinstance(output, tuple) else output
    num_graphs = int(tensors["cell"].shape[0])
    interaction_energy = _graph_sum(atom_energy, tensors["batch"], num_graphs)
    atomic_offset = map_tensor_values(
        tensors["atomic_numbers"],
        atomic_energy_keys.to(device=pos.device),
        atomic_energy_values.to(device=pos.device, dtype=pos.dtype),
    )
    energy = interaction_energy + _graph_sum(atomic_offset, tensors["batch"], num_graphs)
    force = -torch.autograd.grad(energy.sum(), pos, create_graph=False)[0]
    return energy.detach(), force.detach()


def evaluate_matched_batch(
    model,
    batch,
    *,
    atomic_energy_keys: torch.Tensor,
    atomic_energy_values: torch.Tensor,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Evaluate one batch with the electrostatic module enabled and disabled."""
    try:
        dtype = next(model.parameters()).dtype
    except StopIteration:
        dtype = atomic_energy_values.dtype
    tensors = _move_batch(batch, device=device, dtype=dtype)
    total_energy, total_force = _forward_energy_force(
        model,
        tensors,
        atomic_energy_keys=atomic_energy_keys,
        atomic_energy_values=atomic_energy_values,
    )
    rank_ablated_energy = None
    rank_ablated_force = None
    rank_ablation_l = None
    readout = getattr(model, "multipole_readout", None)
    max_multipole_l = int(getattr(model, "long_range_max_multipole_l", 0))
    if readout is not None and max_multipole_l in (1, 2):
        mix = getattr(readout, "mix", None)
        if mix is None or len(mix) <= max_multipole_l:
            raise RuntimeError("multipole readout lacks the requested highest-rank mixer")
        highest_weight = mix[max_multipole_l].weight
        saved_weight = highest_weight.detach().clone()
        with torch.no_grad():
            highest_weight.zero_()
        try:
            rank_ablated_energy, rank_ablated_force = _forward_energy_force(
                model,
                tensors,
                atomic_energy_keys=atomic_energy_keys,
                atomic_energy_values=atomic_energy_values,
            )
        finally:
            with torch.no_grad():
                highest_weight.copy_(saved_weight)
        rank_ablation_l = max_multipole_l
    saved_head = getattr(model, "long_range_module", None)
    model.long_range_module = None
    try:
        backbone_energy, backbone_force = _forward_energy_force(
            model,
            tensors,
            atomic_energy_keys=atomic_energy_keys,
            atomic_energy_values=atomic_energy_values,
        )
    finally:
        model.long_range_module = saved_head
    result = {
        "reference_energy": tensors["reference_energy"].detach(),
        "reference_force": tensors["reference_force"].detach(),
        "total_energy": total_energy,
        "total_force": total_force,
        "backbone_energy": backbone_energy,
        "backbone_force": backbone_force,
        "atom_counts": torch.bincount(
            tensors["batch"], minlength=int(tensors["cell"].shape[0])
        ).detach(),
        "batch": tensors["batch"].detach(),
        "total_charge": tensors["total_charge"].detach(),
        "force_mask": tensors["force_mask"].detach(),
    }
    if rank_ablation_l is not None:
        result.update(
            {
                "rank_ablated_energy": rank_ablated_energy,
                "rank_ablated_force": rank_ablated_force,
                "rank_ablation_l": rank_ablation_l,
            }
        )
    return result


def extract_reciprocal_source(
    model,
    batch,
    *,
    device: torch.device,
) -> dict | None:
    """Run the checkpoint's deployment source path without evaluating its kernel."""
    if getattr(model, "long_range_module", None) is None:
        return None
    if not bool(getattr(model, "long_range_exports_reciprocal_source", False)):
        return None
    try:
        dtype = next(model.parameters()).dtype
    except StopIteration:
        dtype = torch.float64
    tensors = _move_batch(batch, device=device, dtype=dtype)
    with torch.no_grad():
        output = model(
            tensors["pos"],
            tensors["atomic_numbers"],
            tensors["batch"],
            tensors["edge_src"],
            tensors["edge_dst"],
            tensors["edge_shifts"],
            tensors["cell"],
            total_charge=tensors["total_charge"],
            return_reciprocal_source=True,
        )
    if not isinstance(output, tuple) or len(output) < 2:
        raise RuntimeError("model declared reciprocal-source export but returned no source")
    packed = output[-1]
    max_multipole_l = int(getattr(model, "long_range_max_multipole_l", 0))
    readout = getattr(model, "multipole_readout", None)
    source_owner = readout if readout is not None else model.long_range_module
    source_channels = int(getattr(source_owner, "source_channels", 1))
    gate = getattr(readout, "source_scale", None) if readout is not None else None
    return {
        "packed": packed.detach(),
        "batch": tensors["batch"].detach(),
        "total_charge": tensors["total_charge"].detach(),
        "source_channels": source_channels,
        "max_multipole_l": max_multipole_l,
        "multipole_gate": (
            float(gate.detach().cpu()) if torch.is_tensor(gate) else None
        ),
    }
