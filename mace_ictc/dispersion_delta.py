"""Contracts shared by paired-delta dispersion training and evaluation.

The paired label is the dispersion-only difference between two calculations on
the same geometry.  MBD labels are intentionally kept distinct from D3 labels:
the latter can validate a pairwise channel but cannot establish many-body
response.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

import h5py
import numpy as np


DELTA_MODES = ("c6", "mbd-isotropic", "mbd-anisotropic")
MBD_LABEL_KINDS = ("synthetic-mbd", "vasp-mbd-rsscs")
DELTA_LABEL_KINDS = (*MBD_LABEL_KINDS, "d3-bj")
MBD_OPERATOR_BACKENDS = ("edge_sparse", "pme_fft")


@dataclass(frozen=True)
class DispersionModeSpec:
    requested_mode: str
    model_mode: str
    operator_backend: str
    mbd_anisotropic: bool


@dataclass(frozen=True)
class PairedDeltaSummary:
    path: Path
    label_kind: str
    base_method: str
    reference_method: str
    reference_backend: str
    reference_settings_sha256: str
    boundary_condition: str
    num_frames: int
    energy_scale: float
    force_scale: float


@dataclass(frozen=True)
class CheckpointDispersionSpec:
    requested_mode: str
    model_mode: str
    operator_backend: str
    mbd_anisotropic: bool
    pme_mesh_size: int
    pme_assignment: str


def expected_boundary_for_label_kind(label_kind: str) -> str:
    """Return the boundary contract carried by each MBD label family."""

    if label_kind == "synthetic-mbd":
        return "nonperiodic"
    if label_kind == "vasp-mbd-rsscs":
        return "periodic"
    raise ValueError(f"no MBD boundary contract for label kind {label_kind!r}")


def validate_label_backend(label_kind: str, operator_backend: str) -> None:
    """Reject the periodic mesh backend for a nonperiodic teacher label."""

    boundary = expected_boundary_for_label_kind(label_kind)
    if operator_backend == "pme_fft" and boundary != "periodic":
        raise ValueError(
            "pme_fft is a periodic research backend and cannot be used with "
            f"{label_kind!r} ({boundary})"
        )


def resolve_mode(mode: str, operator_backend: str) -> DispersionModeSpec:
    """Resolve the public comparison mode to the underlying model flags."""

    if mode not in DELTA_MODES:
        raise ValueError(f"unsupported dispersion delta mode: {mode!r}")
    if operator_backend not in MBD_OPERATOR_BACKENDS:
        raise ValueError(f"unsupported MBD operator backend: {operator_backend!r}")
    if mode == "c6":
        if operator_backend != "edge_sparse":
            raise ValueError("pme_fft is only valid for MBD modes")
        return DispersionModeSpec(mode, "pairwise-c6", "edge_sparse", False)
    return DispersionModeSpec(
        mode,
        "mbd-slq",
        operator_backend,
        mode == "mbd-anisotropic",
    )


def checkpoint_dispersion_spec(checkpoint: dict, requested_model: str) -> CheckpointDispersionSpec:
    """Resolve reconstruction flags while enforcing checkpoint/model agreement."""

    requested_modes = {
        "pairwise_c6": "c6",
        "isotropic_mbd": "mbd-isotropic",
        "anisotropic_mbd": "mbd-anisotropic",
    }
    if requested_model not in requested_modes:
        raise ValueError(f"unsupported requested model: {requested_model!r}")
    requested_mode = requested_modes[requested_model]
    metadata: dict = {}
    model_metadata = checkpoint.get("model_hyperparameters", {})
    training_metadata = checkpoint.get("training_hyperparameters", {})
    if isinstance(model_metadata, dict):
        metadata.update(model_metadata)
    if isinstance(training_metadata, dict):
        metadata.update(training_metadata)
    recorded_mode = metadata.get("dispersion_comparison_mode")
    if recorded_mode is not None and str(recorded_mode) != requested_mode:
        raise ValueError(
            f"requested model {requested_mode!r} conflicts with checkpoint mode "
            f"{recorded_mode!r}"
        )
    backend = str(metadata.get("mbd_operator_backend", "edge_sparse"))
    mode = resolve_mode(requested_mode, backend)
    recorded_anisotropic = bool(
        metadata.get("mbd_anisotropic_polarizability", mode.mbd_anisotropic)
    )
    if recorded_anisotropic != mode.mbd_anisotropic:
        raise ValueError(
            "requested model anisotropy conflicts with checkpoint "
            "mbd_anisotropic_polarizability"
        )
    pme_mesh_size = int(metadata.get("mbd_pme_mesh_size", 32))
    pme_assignment = str(metadata.get("mbd_pme_assignment", "cic"))
    if pme_mesh_size <= 0:
        raise ValueError("checkpoint mbd_pme_mesh_size must be positive")
    if pme_assignment not in {"ngp", "cic", "pcs"}:
        raise ValueError(f"unsupported checkpoint mbd_pme_assignment: {pme_assignment!r}")
    return CheckpointDispersionSpec(
        requested_mode=requested_mode,
        model_mode=mode.model_mode,
        operator_backend=mode.operator_backend,
        mbd_anisotropic=mode.mbd_anisotropic,
        pme_mesh_size=pme_mesh_size,
        pme_assignment=pme_assignment,
    )


def paired_geometry_sha256(positions: np.ndarray, atomic_numbers: np.ndarray) -> str:
    """Hash the ordered species and Cartesian coordinates used by both labels."""

    digest = hashlib.sha256()
    digest.update(np.asarray(atomic_numbers, dtype=np.int64).reshape(-1).tobytes())
    digest.update(np.asarray(positions, dtype=np.float64).reshape(-1, 3).tobytes())
    return digest.hexdigest()


def periodic_geometry_sha256(
    positions: np.ndarray,
    atomic_numbers: np.ndarray,
    cell: np.ndarray,
    pbc,
) -> str:
    """Hash ordered atoms together with the periodic lattice contract."""

    digest = hashlib.sha256()
    digest.update(np.asarray(atomic_numbers, dtype=np.int64).reshape(-1).tobytes())
    digest.update(np.asarray(positions, dtype=np.float64).reshape(-1, 3).tobytes())
    digest.update(np.asarray(cell, dtype=np.float64).reshape(3, 3).tobytes())
    digest.update(np.asarray(pbc, dtype=np.bool_).reshape(3).tobytes())
    return digest.hexdigest()


def _is_sha256(value: str) -> bool:
    return re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _h5_sort_key(value: str) -> tuple[int, str]:
    match = re.search(r"(\d+)$", value)
    return (int(match.group(1)), value) if match else (2**63 - 1, value)


def _required_text_attr(h5: h5py.File, name: str) -> str:
    value = str(h5.attrs.get(name, "")).strip()
    if not value:
        raise ValueError(f"{h5.filename} missing required paired-delta attribute {name!r}")
    return value


def validate_paired_delta_h5(
    path: str | Path,
    *,
    expected_label_kind: str,
    requested_cutoff: float,
    require_explicit_edges: bool,
) -> PairedDeltaSummary:
    """Validate label provenance, geometry pairing, and graph prerequisites.

    Strict provenance is mandatory for MBD labels.  Legacy D3 H5 files are
    handled by their compatibility entry point and are not silently promoted to
    MBD evidence.
    """

    if expected_label_kind not in MBD_LABEL_KINDS:
        raise ValueError(
            "strict paired provenance is reserved for MBD labels; "
            f"received {expected_label_kind!r}"
        )
    path = Path(path)
    energies: list[float] = []
    forces: list[np.ndarray] = []
    edge_names = {
        "dispersion_edge_src",
        "dispersion_edge_dst",
        "dispersion_edge_shifts",
    }
    with h5py.File(path, "r") as h5:
        label_kind = _required_text_attr(h5, "label_kind")
        if label_kind != expected_label_kind:
            raise ValueError(
                f"{path} label_kind={label_kind!r}, expected {expected_label_kind!r}"
            )
        base_method = _required_text_attr(h5, "base_method")
        reference_method = _required_text_attr(h5, "reference_method")
        reference_backend = _required_text_attr(h5, "reference_backend")
        settings_hash = _required_text_attr(h5, "reference_settings_sha256")
        if not _is_sha256(settings_hash):
            raise ValueError(f"{path} reference_settings_sha256 is not a SHA-256 digest")
        boundary = _required_text_attr(h5, "boundary_condition")
        expected_boundary = expected_boundary_for_label_kind(expected_label_kind)
        if boundary != expected_boundary:
            raise ValueError(
                f"{path} boundary_condition={boundary!r}, expected "
                f"{expected_boundary!r} for {expected_label_kind!r}"
            )

        if require_explicit_edges:
            if not bool(h5.attrs.get("explicit_dispersion_edges", False)):
                raise ValueError(f"{path} is not marked as an explicit-dispersion-edge dataset")
            stored_cutoff = float(h5.attrs.get("dispersion_cutoff_A", 0.0))
            if stored_cutoff + 1.0e-9 < requested_cutoff:
                raise ValueError(
                    f"stored dispersion cutoff {stored_cutoff} < requested {requested_cutoff}"
                )

        for key in sorted(h5.keys(), key=_h5_sort_key):
            group = h5[key]
            missing_labels = {"pos", "A", "y", "force"}.difference(group.keys())
            if missing_labels:
                raise ValueError(f"{key} missing paired-delta datasets: {sorted(missing_labels)}")
            expected_geometry_hash = str(group.attrs.get("paired_geometry_sha256", ""))
            actual_geometry_hash = paired_geometry_sha256(group["pos"][:], group["A"][:])
            if expected_geometry_hash != actual_geometry_hash:
                raise ValueError(
                    f"{key} paired_geometry_sha256 does not match its ordered species/coordinates"
                )
            if boundary == "periodic":
                if "cell" not in group:
                    raise ValueError(f"{key} periodic paired delta is missing its cell")
                expected_periodic_hash = str(
                    group.attrs.get("periodic_geometry_sha256", "")
                )
                actual_periodic_hash = periodic_geometry_sha256(
                    group["pos"][:],
                    group["A"][:],
                    group["cell"][:],
                    [True, True, True],
                )
                if expected_periodic_hash != actual_periodic_hash:
                    raise ValueError(
                        f"{key} periodic_geometry_sha256 does not match species, "
                        "coordinates, cell, and PBC"
                    )
            if require_explicit_edges:
                missing_edges = edge_names.difference(group.keys())
                if missing_edges:
                    raise ValueError(
                        f"{key} missing explicit dispersion datasets: {sorted(missing_edges)}"
                    )
                if len(group["dispersion_edge_src"]) == 0:
                    raise ValueError(f"{key} has an empty explicit dispersion graph")
            energies.append(float(group["y"][()]))
            forces.append(np.asarray(group["force"][:], dtype=float).reshape(-1))

    if not energies:
        raise ValueError(f"{path} contains no paired-delta frames")
    energy_scale = max(float(np.std(energies)), 1.0e-8)
    force_scale = max(float(np.std(np.concatenate(forces))), 1.0e-8)
    return PairedDeltaSummary(
        path=path,
        label_kind=label_kind,
        base_method=base_method,
        reference_method=reference_method,
        reference_backend=reference_backend,
        reference_settings_sha256=settings_hash,
        boundary_condition=boundary,
        num_frames=len(energies),
        energy_scale=energy_scale,
        force_scale=force_scale,
    )


def three_fragment_increment(*, abc, ab, ac, bc, a, b, c):
    """Return the nonadditive three-fragment contribution for energy or force."""

    value = (
        np.asarray(abc)
        - np.asarray(ab)
        - np.asarray(ac)
        - np.asarray(bc)
        + np.asarray(a)
        + np.asarray(b)
        + np.asarray(c)
    )
    return float(value) if value.ndim == 0 else value


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    ranks[order] = np.arange(values.size, dtype=float)
    for value in np.unique(values):
        mask = values == value
        if np.count_nonzero(mask) > 1:
            ranks[mask] = float(ranks[mask].mean())
    return ranks


def _spearman(first: np.ndarray, second: np.ndarray) -> float:
    if first.size < 2 or np.std(first) < 1.0e-12 or np.std(second) < 1.0e-12:
        return float("nan")
    return float(np.corrcoef(_rankdata(first), _rankdata(second))[0, 1])


def response_statistics(prediction, reference) -> dict[str, float]:
    """Compute response metrics without collapsing their different meanings."""

    prediction = np.asarray(prediction, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if prediction.shape != reference.shape:
        raise ValueError(
            f"prediction and reference must have the same shape, got "
            f"{prediction.shape} and {reference.shape}"
        )
    prediction_flat = prediction.reshape(-1)
    reference_flat = reference.reshape(-1)
    prediction_norm = float(np.linalg.norm(prediction_flat))
    reference_norm = float(np.linalg.norm(reference_flat))
    denominator = prediction_norm * reference_norm
    cosine = (
        float(np.dot(prediction_flat, reference_flat) / denominator)
        if denominator > 1.0e-20
        else float("nan")
    )
    direction_threshold = max(float(np.max(np.abs(reference_flat))) * 1.0e-3, 1.0e-12)
    direction_mask = np.abs(reference_flat) >= direction_threshold
    direction_rate = (
        float(np.mean(np.sign(prediction_flat[direction_mask]) == np.sign(reference_flat[direction_mask])))
        if np.any(direction_mask)
        else float("nan")
    )
    difference = prediction_flat - reference_flat
    return {
        "prediction_norm": prediction_norm,
        "reference_norm": reference_norm,
        "response_reference_ratio": (
            prediction_norm / reference_norm if reference_norm > 1.0e-20 else float("nan")
        ),
        "response_cosine": cosine,
        "direction_rate": direction_rate,
        "spearman": _spearman(prediction_flat, reference_flat),
        "mae": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(np.square(difference)))),
        "per_component_rms_prediction": float(np.sqrt(np.mean(np.square(prediction_flat)))),
        "per_component_rms_reference": float(np.sqrt(np.mean(np.square(reference_flat)))),
    }


def paired_bootstrap_error_improvement(
    candidate,
    baseline,
    reference,
    *,
    n_resamples: int = 2000,
    seed: int = 0,
    minimum_samples: int = 3,
) -> dict[str, float | int]:
    """Bootstrap baseline-minus-candidate error over independent systems.

    Axis 0 is the independent-system axis.  Remaining axes are averaged inside
    each system before resampling so atoms or Cartesian components are never
    treated as independent bootstrap observations.
    """

    candidate = np.asarray(candidate, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if candidate.shape != baseline.shape or candidate.shape != reference.shape:
        raise ValueError("candidate, baseline, and reference must have the same shape")
    if candidate.size == 0:
        raise ValueError("paired bootstrap requires at least one value")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    if minimum_samples <= 1:
        raise ValueError("minimum_samples must be greater than one")
    if candidate.ndim == 0:
        candidate = candidate.reshape(1, 1)
        baseline = baseline.reshape(1, 1)
        reference = reference.reshape(1, 1)
    elif candidate.ndim == 1:
        candidate = candidate.reshape(-1, 1)
        baseline = baseline.reshape(-1, 1)
        reference = reference.reshape(-1, 1)
    else:
        candidate = candidate.reshape(candidate.shape[0], -1)
        baseline = baseline.reshape(baseline.shape[0], -1)
        reference = reference.reshape(reference.shape[0], -1)
    num_samples = int(candidate.shape[0])
    if num_samples < minimum_samples:
        raise ValueError(
            f"paired bootstrap requires at least {minimum_samples} independent "
            f"systems on axis 0, found {num_samples}"
        )
    paired_improvement = (
        np.abs(baseline - reference).mean(axis=1)
        - np.abs(candidate - reference).mean(axis=1)
    )
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, num_samples, size=(int(n_resamples), num_samples))
    bootstrap = paired_improvement[indices].mean(axis=1)
    return {
        "mean_absolute_error_improvement": float(paired_improvement.mean()),
        "ci95_low": float(np.quantile(bootstrap, 0.025)),
        "ci95_high": float(np.quantile(bootstrap, 0.975)),
        "n_samples": num_samples,
        "n_values": int(candidate.size),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }
