"""Deterministic dense-QHO MBD teacher for identifiability experiments.

The parameters are synthetic and deliberately recorded as such.  This module
tests whether the trainable MBD branch can recover a many-body response; it is
not a replacement for paired first-principles MBD labels.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import h5py
import numpy as np
import torch

from mace_ictc.dispersion_delta import paired_geometry_sha256


TEACHER_COUPLING_SCALE = 0.55
TEACHER_BETA = 1.25
TEACHER_EIGENVALUE_FLOOR = 1.0e-8


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _teacher_settings(dispersion_cutoff: float) -> dict[str, float | str]:
    return {
        "schema": "mace-ictc-synthetic-dense-mbd-teacher-v1",
        "omega_formula": "0.70 + 0.010 * sqrt(Z)",
        "alpha_formula": "0.40 + 0.025 * cbrt(Z)",
        "coupling_scale": TEACHER_COUPLING_SCALE,
        "beta": TEACHER_BETA,
        "eigenvalue_floor": TEACHER_EIGENVALUE_FLOOR,
        "dispersion_cutoff_A": float(dispersion_cutoff),
        "boundary_condition": "nonperiodic",
    }


def teacher_atomic_parameters(atomic_numbers: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return deterministic positive ``(omega, alpha)`` parameters by element."""

    z = atomic_numbers.to(dtype=torch.float64)
    omega = 0.70 + 0.010 * torch.sqrt(z)
    alpha = 0.40 + 0.025 * torch.pow(z, 1.0 / 3.0)
    return omega, alpha


def directed_cutoff_edges(
    positions: np.ndarray,
    cutoff: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a deterministic nonperiodic directed graph without self edges."""

    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    if cutoff <= 0.0:
        raise ValueError("cutoff must be positive")
    displacement = positions[:, None, :] - positions[None, :, :]
    distance_squared = np.einsum("ijk,ijk->ij", displacement, displacement)
    mask = (distance_squared < float(cutoff) ** 2) & (distance_squared > 0.0)
    destination, source = np.nonzero(mask)
    return source.astype(np.int64), destination.astype(np.int64)


def replicate_nonperiodic_system(
    positions: np.ndarray,
    atomic_numbers: np.ndarray,
    *,
    base_edge_src: np.ndarray,
    base_edge_dst: np.ndarray,
    copies: int,
    translation: np.ndarray,
    connect_copies: bool,
    cutoff: float,
) -> dict[str, np.ndarray | int]:
    """Replicate one system with either block-diagonal or rebuilt interactions."""

    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    atomic_numbers = np.asarray(atomic_numbers, dtype=np.int64).reshape(-1)
    base_edge_src = np.asarray(base_edge_src, dtype=np.int64).reshape(-1)
    base_edge_dst = np.asarray(base_edge_dst, dtype=np.int64).reshape(-1)
    translation = np.asarray(translation, dtype=np.float64).reshape(3)
    if positions.shape[0] != atomic_numbers.shape[0]:
        raise ValueError("positions and atomic_numbers must contain the same atoms")
    if base_edge_src.shape != base_edge_dst.shape:
        raise ValueError("base edge arrays must have the same shape")
    if copies <= 0:
        raise ValueError("copies must be positive")
    if cutoff <= 0.0:
        raise ValueError("cutoff must be positive")
    if not np.isfinite(translation).all() or (copies > 1 and np.linalg.norm(translation) == 0.0):
        raise ValueError("translation must be finite and nonzero for multiple copies")

    num_atoms = positions.shape[0]
    replicated_positions = np.concatenate(
        [positions + copy_index * translation for copy_index in range(copies)],
        axis=0,
    )
    replicated_numbers = np.tile(atomic_numbers, copies)
    copy_ids = np.repeat(np.arange(copies, dtype=np.int64), num_atoms)
    if connect_copies:
        edge_src, edge_dst = directed_cutoff_edges(replicated_positions, cutoff)
    else:
        edge_src = np.concatenate(
            [base_edge_src + copy_index * num_atoms for copy_index in range(copies)]
        )
        edge_dst = np.concatenate(
            [base_edge_dst + copy_index * num_atoms for copy_index in range(copies)]
        )
    cross_copy_edges = int(np.count_nonzero(copy_ids[edge_src] != copy_ids[edge_dst]))
    return {
        "positions": replicated_positions,
        "atomic_numbers": replicated_numbers,
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "copy_ids": copy_ids,
        "cross_copy_edges": cross_copy_edges,
    }


def pairwise_c6_teacher_energy_forces(
    positions: torch.Tensor,
    atomic_numbers: torch.Tensor,
    edge_src: torch.Tensor,
    edge_dst: torch.Tensor,
    *,
    scale: float = 0.08,
    beta: float = TEACHER_BETA,
) -> tuple[float, torch.Tensor]:
    """Evaluate a deterministic pairwise-only control on the same graph."""

    pos = positions.detach().to(dtype=torch.float64).clone().requires_grad_(True)
    numbers = atomic_numbers.detach().to(device=pos.device, dtype=torch.long)
    src = edge_src.detach().to(device=pos.device, dtype=torch.long)
    dst = edge_dst.detach().to(device=pos.device, dtype=torch.long)
    if pos.ndim != 2 or pos.shape[1] != 3 or numbers.shape != (pos.shape[0],):
        raise ValueError("positions and atomic_numbers have incompatible shapes")
    if src.shape != dst.shape or src.ndim != 1:
        raise ValueError("edge arrays must be matching vectors")
    if scale <= 0.0 or beta <= 0.0:
        raise ValueError("scale and beta must be positive")
    canonical = (src < dst) & (src != dst)
    src = src[canonical]
    dst = dst[canonical]
    energy = 0.0 * pos.sum()
    if src.numel():
        distances = (pos[dst] - pos[src]).norm(dim=-1).clamp_min(1.0e-6)
        _omega, alpha = teacher_atomic_parameters(numbers)
        radii = alpha[src].pow(1.0 / 3.0) + alpha[dst].pow(1.0 / 3.0) + 1.0e-6
        damping = 1.0 - torch.exp(-torch.pow(distances / (float(beta) * radii), 6))
        c6 = float(scale) * torch.sqrt(alpha[src] * alpha[dst])
        energy = energy - torch.sum(c6 * damping / distances.pow(6))
    forces = -torch.autograd.grad(energy, pos, create_graph=False)[0]
    return float(energy.detach()), forces.detach()


def dense_mbd_teacher_energy_forces(
    positions: torch.Tensor,
    atomic_numbers: torch.Tensor,
    edge_src: torch.Tensor,
    edge_dst: torch.Tensor,
    *,
    coupling_scale: float = TEACHER_COUPLING_SCALE,
    beta: float = TEACHER_BETA,
) -> tuple[float, torch.Tensor, dict[str, float | int]]:
    """Evaluate a cutoff graph with an exact dense coupled-oscillator solve."""

    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape [N, 3]")
    if atomic_numbers.ndim != 1 or atomic_numbers.shape[0] != positions.shape[0]:
        raise ValueError("atomic_numbers must have shape [N]")
    if edge_src.shape != edge_dst.shape or edge_src.ndim != 1:
        raise ValueError("edge_src and edge_dst must be matching one-dimensional arrays")
    if coupling_scale <= 0.0 or beta <= 0.0:
        raise ValueError("coupling_scale and beta must be positive")

    pos = positions.detach().to(dtype=torch.float64).clone().requires_grad_(True)
    numbers = atomic_numbers.detach().to(device=pos.device, dtype=torch.long)
    src = edge_src.detach().to(device=pos.device, dtype=torch.long)
    dst = edge_dst.detach().to(device=pos.device, dtype=torch.long)
    num_atoms = int(numbers.numel())
    if num_atoms == 0:
        raise ValueError("dense MBD teacher requires at least one atom")
    if src.numel() and (
        int(src.min()) < 0
        or int(dst.min()) < 0
        or int(src.max()) >= num_atoms
        or int(dst.max()) >= num_atoms
    ):
        raise ValueError("edge index is outside the atom range")

    omega, alpha = teacher_atomic_parameters(numbers)
    omega = omega.to(device=pos.device)
    alpha = alpha.to(device=pos.device)
    cmat = torch.diag(omega.repeat_interleave(3).square())
    canonical = (src < dst) & (src != dst)
    src = src[canonical]
    dst = dst[canonical]
    if src.numel():
        vectors = pos[dst] - pos[src]
        distances = vectors.norm(dim=-1).clamp_min(1.0e-6)
        directions = vectors / distances.unsqueeze(-1)
        eye3 = torch.eye(3, dtype=pos.dtype, device=pos.device)
        tensors = (
            3.0 * directions.unsqueeze(-1) * directions.unsqueeze(-2) - eye3
        ) / distances.pow(3).view(-1, 1, 1)
        radii = alpha[src].pow(1.0 / 3.0) + alpha[dst].pow(1.0 / 3.0) + 1.0e-6
        damping = 1.0 - torch.exp(-torch.pow(distances / (float(beta) * radii), 6))
        prefactor = (
            float(coupling_scale)
            * omega[src]
            * omega[dst]
            * torch.sqrt(alpha[src] * alpha[dst])
            * damping
        )
        blocks = prefactor.view(-1, 1, 1) * tensors
        rows = 3 * dst[:, None] + torch.arange(3, device=pos.device)[None, :]
        cols = 3 * src[:, None] + torch.arange(3, device=pos.device)[None, :]
        cmat.index_put_((rows[:, :, None], cols[:, None, :]), blocks, accumulate=True)
        cmat.index_put_(
            (cols[:, :, None], rows[:, None, :]),
            blocks.transpose(-1, -2),
            accumulate=True,
        )

    eigenvalues = torch.linalg.eigvalsh(cmat)
    minimum_eigenvalue = float(eigenvalues.min().detach())
    if minimum_eigenvalue <= TEACHER_EIGENVALUE_FLOOR:
        raise ValueError(
            "synthetic MBD teacher is not positive definite: "
            f"minimum eigenvalue={minimum_eigenvalue:.6e}"
        )
    energy = 0.5 * eigenvalues.sqrt().sum() - 1.5 * omega.sum()
    forces = (
        -torch.autograd.grad(energy, pos, create_graph=False)[0]
        if energy.requires_grad
        else torch.zeros_like(pos)
    )

    diagonal = torch.diag(omega.repeat_interleave(3).square())
    inverse_scale = omega.repeat_interleave(3).reciprocal()
    normalized_coupling = (
        inverse_scale[:, None] * (cmat - diagonal) * inverse_scale[None, :]
    )
    rho_m = float(torch.linalg.eigvalsh(normalized_coupling).abs().max().detach())
    diagnostics: dict[str, float | int] = {
        "num_atoms": num_atoms,
        "num_undirected_edges": int(src.numel()),
        "minimum_eigenvalue": minimum_eigenvalue,
        "rho_M": rho_m,
        "pd_guard_triggered": 0,
        "coupling_scale": float(coupling_scale),
        "beta": float(beta),
        "energy_eV": float(energy.detach()),
        "force_rms_eV_A": float(torch.sqrt(torch.mean(forces.square())).detach()),
    }
    if not math.isfinite(diagnostics["energy_eV"]) or not torch.isfinite(forces).all():
        raise FloatingPointError("synthetic MBD teacher produced a non-finite label")
    return float(energy.detach()), forces.detach(), diagnostics


def build_synthetic_delta_h5(
    source_path: str | Path,
    output_path: str | Path,
    *,
    frame_indices: list[int],
) -> dict:
    """Copy selected 4 A/8 A graphs and replace total labels with dense MBD delta."""

    source_path = Path(source_path)
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite paired-delta dataset: {output_path}")
    if not frame_indices or len(set(frame_indices)) != len(frame_indices):
        raise ValueError("frame_indices must be a non-empty list of unique indices")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial = output_path.with_suffix(output_path.suffix + ".part")
    if partial.exists():
        raise FileExistsError(f"refusing to overwrite partial dataset: {partial}")

    frame_reports = []
    try:
        with h5py.File(source_path, "r") as source, h5py.File(partial, "w") as output:
            source_keys = sorted(
                source.keys(),
                key=lambda value: int(value.rsplit("_", 1)[-1]),
            )
            if min(frame_indices) < 0 or max(frame_indices) >= len(source_keys):
                raise IndexError(
                    f"frame index outside source range [0, {len(source_keys) - 1}]"
                )
            if not bool(source.attrs.get("explicit_dispersion_edges", False)):
                raise ValueError("source H5 has no explicit dispersion-edge contract")
            dispersion_cutoff = float(source.attrs.get("dispersion_cutoff_A", 0.0))
            if dispersion_cutoff <= 0.0:
                raise ValueError("source H5 has no positive dispersion_cutoff_A")
            for name, value in source.attrs.items():
                output.attrs[name] = value
            settings = _teacher_settings(dispersion_cutoff)
            settings_json = json.dumps(settings, sort_keys=True, separators=(",", ":"))
            settings_hash = hashlib.sha256(settings_json.encode()).hexdigest()
            output.attrs["label_kind"] = "synthetic-mbd"
            output.attrs["base_method"] = "no-dispersion"
            output.attrs["reference_method"] = "dense-qho-mbd-teacher-v1"
            output.attrs["reference_backend"] = "dense-eigh"
            output.attrs["reference_settings_sha256"] = settings_hash
            output.attrs["reference_settings_json"] = settings_json
            output.attrs["boundary_condition"] = "nonperiodic"
            output.attrs["source_h5_sha256"] = _sha256(source_path)

            for output_index, source_index in enumerate(frame_indices):
                source_key = source_keys[source_index]
                target_key = f"sample_{output_index}"
                source.copy(source[source_key], output, name=target_key)
                group = output[target_key]
                shifts = np.asarray(group["dispersion_edge_shifts"][:])
                if not np.allclose(shifts, 0.0, atol=1.0e-12, rtol=0.0):
                    raise ValueError(
                        f"{source_key} has periodic dispersion shifts; synthetic gate is nonperiodic"
                    )
                positions = np.asarray(group["pos"][:], dtype=np.float64)
                atomic_numbers = np.asarray(group["A"][:], dtype=np.int64).reshape(-1)
                energy, forces, diagnostics = dense_mbd_teacher_energy_forces(
                    torch.from_numpy(positions),
                    torch.from_numpy(atomic_numbers),
                    torch.from_numpy(np.asarray(group["dispersion_edge_src"][:], dtype=np.int64)),
                    torch.from_numpy(np.asarray(group["dispersion_edge_dst"][:], dtype=np.int64)),
                )
                del group["y"]
                del group["force"]
                group.create_dataset("y", data=energy / len(atomic_numbers))
                group.create_dataset("force", data=forces.cpu().numpy())
                group.attrs["paired_geometry_sha256"] = paired_geometry_sha256(
                    positions, atomic_numbers
                )
                group.attrs["source_frame_index"] = int(source_index)
                group.attrs["source_frame_key"] = source_key
                group.attrs["teacher_diagnostics_json"] = json.dumps(
                    diagnostics, sort_keys=True
                )
                frame_reports.append({
                    "output_key": target_key,
                    "source_index": int(source_index),
                    "source_key": source_key,
                    **diagnostics,
                })
        partial.replace(output_path)
    except Exception:
        partial.unlink(missing_ok=True)
        raise

    return {
        "schema": "mace-ictc-synthetic-mbd-delta-dataset-v1",
        "source_h5": str(source_path),
        "source_h5_sha256": _sha256(source_path),
        "output_h5": str(output_path),
        "output_h5_sha256": _sha256(output_path),
        "num_frames": len(frame_reports),
        "teacher_settings": _teacher_settings(dispersion_cutoff),
        "frames": frame_reports,
    }
