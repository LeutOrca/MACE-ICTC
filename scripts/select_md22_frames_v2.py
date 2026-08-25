#!/usr/bin/env python3
"""Deterministic, dependency-light frame selection for MD22 MBD labels.

The selector deliberately uses NumPy only.  Its descriptor combines the
source energy per atom with three rigid-motion-invariant size statistics and
a normalized pair-distance histogram.  FPS is then applied to the scaled
descriptor matrix with SHA256-based tie breaking.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from scripts.md22_mbd_data import iter_extended_xyz, sha256_file


_SYSTEMS = {
    "AT-AT": {
        "xyz_name": "md22_AT-AT.xyz",
        "num_frames": 20_001,
        "num_atoms": 60,
        "numerical_frames": (3000, 11800, 15000),
    },
    "AT-AT-CG-CG": {
        "xyz_name": "md22_AT-AT-CG-CG.xyz",
        "num_frames": 10_153,
        "num_atoms": 118,
        "numerical_frames": (404, 4040, 2828),
    },
}

_SPLIT_MODES = {
    11: {"train": 7, "validation": 2, "test": 2},
    15: {"train": 9, "validation": 3, "test": 3},
}


def frame_descriptor(
    positions_A: np.ndarray,
    energy_kcal_mol: float,
    *,
    histogram_bins: int = 32,
) -> np.ndarray:
    """Return the frozen rigid-motion-invariant descriptor for one frame."""

    positions = np.asarray(positions_A, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] < 2:
        raise ValueError("positions_A must have shape (natoms, 3), natoms >= 2")
    if not np.isfinite(positions).all() or not np.isfinite(energy_kcal_mol):
        raise ValueError("frame contains a non-finite coordinate or energy")
    if histogram_bins <= 0:
        raise ValueError("histogram_bins must be positive")

    displacement = positions[:, None, :] - positions[None, :, :]
    pair_matrix = np.linalg.norm(displacement, axis=-1)
    pair_distances = pair_matrix[np.triu_indices(positions.shape[0], k=1)]
    diameter = float(pair_distances.max())
    if diameter <= 0.0:
        raise ValueError("frame diameter must be positive")

    centered = positions - positions.mean(axis=0, keepdims=True)
    radius_of_gyration = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))
    normalized_distances = pair_distances / diameter
    histogram, _ = np.histogram(
        normalized_distances,
        bins=histogram_bins,
        range=(0.0, 1.0),
    )
    histogram = histogram.astype(np.float64)
    histogram /= histogram.sum()

    scalars = np.asarray(
        [
            float(energy_kcal_mol) / positions.shape[0],
            diameter,
            radius_of_gyration,
            float(normalized_distances.mean()),
        ],
        dtype=np.float64,
    )
    return np.concatenate((scalars, histogram))


def _sha_rank(system: str, frame_index: int) -> str:
    return hashlib.sha256(f"{system}:{int(frame_index)}".encode("utf-8")).hexdigest()


def deterministic_fps(
    descriptors: np.ndarray,
    frame_indices: np.ndarray,
    *,
    count: int,
    system: str,
    min_frame_gap: int = 0,
    initial_frame: int | None = None,
) -> list[int]:
    """Select frames by deterministic greedy maximin (farthest-point) sampling.

    Columns are standardized before Euclidean distances are evaluated.  The
    first point is either ``initial_frame`` or the point farthest from the
    descriptor centroid.  Exact ties are resolved by a stable SHA256 rank.
    """

    matrix = np.asarray(descriptors, dtype=np.float64)
    indices = np.asarray(frame_indices, dtype=np.int64)
    if matrix.ndim != 2 or matrix.shape[0] != indices.shape[0]:
        raise ValueError("descriptors and frame_indices have incompatible shapes")
    if matrix.shape[0] == 0 or not np.isfinite(matrix).all():
        raise ValueError("descriptors must be non-empty and finite")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("frame_indices must be unique")
    if count <= 0 or count > len(indices):
        raise ValueError("count must be between one and the number of frames")
    if min_frame_gap < 0:
        raise ValueError("min_frame_gap must be non-negative")

    order = np.argsort(indices, kind="stable")
    indices = indices[order]
    matrix = matrix[order]
    scale = matrix.std(axis=0)
    scale[scale == 0.0] = 1.0
    scaled = (matrix - matrix.mean(axis=0)) / scale
    ranks = [_sha_rank(system, frame_index) for frame_index in indices]

    if initial_frame is not None:
        locations = np.flatnonzero(indices == initial_frame)
        if len(locations) != 1:
            raise ValueError("initial_frame is absent from frame_indices")
        first = int(locations[0])
    else:
        centroid_distance = np.sum(scaled * scaled, axis=1)
        maximum = float(centroid_distance.max())
        tied = np.flatnonzero(np.isclose(centroid_distance, maximum, rtol=0.0, atol=1e-15))
        first = min((int(location) for location in tied), key=lambda location: ranks[location])

    chosen_locations = [first]
    while len(chosen_locations) < count:
        eligible = [
            location
            for location, frame_index in enumerate(indices)
            if location not in chosen_locations
            and all(
                abs(int(frame_index) - int(indices[selected])) >= min_frame_gap
                for selected in chosen_locations
            )
        ]
        if not eligible:
            raise ValueError(
                f"cannot select {count} frames with min_frame_gap={min_frame_gap}"
            )
        distances = np.sum(
            (scaled[eligible, None, :] - scaled[np.asarray(chosen_locations), :]) ** 2,
            axis=2,
        )
        minimum_distances = distances.min(axis=1)
        maximum = float(minimum_distances.max())
        tied = [
            eligible[offset]
            for offset in np.flatnonzero(
                np.isclose(minimum_distances, maximum, rtol=0.0, atol=1e-15)
            )
        ]
        chosen_locations.append(min(tied, key=lambda location: ranks[location]))

    return [int(indices[location]) for location in chosen_locations]


def continuous_blocks(num_frames: int, num_blocks: int) -> list[tuple[int, int]]:
    """Partition ``range(num_frames)`` into contiguous, near-equal blocks."""

    if num_frames <= 0 or num_blocks <= 0 or num_blocks > num_frames:
        raise ValueError("require 0 < num_blocks <= num_frames")
    edges = np.asarray(
        [(block * num_frames) // num_blocks for block in range(num_blocks + 1)],
        dtype=np.int64,
    )
    return [(int(start), int(end)) for start, end in zip(edges[:-1], edges[1:])]


def production_eligibility_mask(
    frame_indices: np.ndarray,
    *,
    numerical_frames: Sequence[int],
    exclusion_window: int,
) -> np.ndarray:
    """Mark frames outside every inclusive numerical-frame neighbour window."""

    indices = np.asarray(frame_indices, dtype=np.int64)
    if indices.ndim != 1 or len(np.unique(indices)) != len(indices):
        raise ValueError("frame_indices must be a one-dimensional unique array")
    if exclusion_window < 0:
        raise ValueError("exclusion_window must be non-negative")
    mask = np.ones(indices.shape, dtype=bool)
    for numerical_frame in numerical_frames:
        mask &= np.abs(indices - int(numerical_frame)) > exclusion_window
    return mask


def _standardize_columns(matrix: np.ndarray) -> np.ndarray:
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale[scale == 0.0] = 1.0
    return (matrix - mean) / scale


def assign_block_splits(
    block_ids: np.ndarray,
    block_descriptors: np.ndarray,
    *,
    system: str,
    train_blocks: int,
    validation_blocks: int,
    test_blocks: int,
) -> tuple[dict[int, str], dict]:
    """Choose a block-disjoint split minimizing standardized mean imbalance."""

    ids = np.asarray(block_ids, dtype=np.int64)
    descriptors = np.asarray(block_descriptors, dtype=np.float64)
    if ids.ndim != 1 or descriptors.ndim != 2 or descriptors.shape[0] != len(ids):
        raise ValueError("block_ids and block_descriptors have incompatible shapes")
    if len(np.unique(ids)) != len(ids) or not np.isfinite(descriptors).all():
        raise ValueError("block identifiers must be unique and descriptors finite")
    if train_blocks + validation_blocks + test_blocks != len(ids):
        raise ValueError("split block counts must cover every block")
    if min(train_blocks, validation_blocks, test_blocks) <= 0:
        raise ValueError("every split must contain at least one block")

    standardized = _standardize_columns(descriptors)
    locations = tuple(range(len(ids)))
    best: tuple[float, str, tuple[int, ...], tuple[int, ...]] | None = None
    best_means: dict[str, np.ndarray] | None = None
    for validation_locations in itertools.combinations(locations, validation_blocks):
        validation_set = set(validation_locations)
        remaining = tuple(location for location in locations if location not in validation_set)
        for test_locations in itertools.combinations(remaining, test_blocks):
            test_set = set(test_locations)
            train_locations = tuple(
                location for location in remaining if location not in test_set
            )
            groups = {
                "train": train_locations,
                "validation": validation_locations,
                "test": test_locations,
            }
            means = {
                split: standardized[np.asarray(group)].mean(axis=0)
                for split, group in groups.items()
            }
            differences = [
                np.abs(means[left] - means[right])
                for left, right in itertools.combinations(groups, 2)
            ]
            score = float(np.max(np.stack(differences)))
            identity = ";".join(
                f"{split}=" + ",".join(str(int(ids[location])) for location in groups[split])
                for split in ("train", "validation", "test")
            )
            tie_rank = hashlib.sha256(f"{system}:{identity}".encode("utf-8")).hexdigest()
            candidate = (score, tie_rank, validation_locations, test_locations)
            if best is None or candidate[:2] < best[:2]:
                best = candidate
                best_means = means

    assert best is not None and best_means is not None
    validation_set = set(best[2])
    test_set = set(best[3])
    assignment = {
        int(block_id): (
            "validation"
            if location in validation_set
            else "test"
            if location in test_set
            else "train"
        )
        for location, block_id in enumerate(ids)
    }
    diagnostics = {
        "max_standardized_mean_difference": best[0],
        "standardized_split_means": {
            split: [float(value) for value in values]
            for split, values in best_means.items()
        },
        "tie_break_sha256": best[1],
    }
    return assignment, diagnostics


def kabsch_rmsd(reference_A: np.ndarray, candidate_A: np.ndarray) -> float:
    """Return ordered-atom RMSD after optimal proper rotation and translation."""

    reference = np.asarray(reference_A, dtype=np.float64)
    candidate = np.asarray(candidate_A, dtype=np.float64)
    if reference.shape != candidate.shape or reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError("reference and candidate must have matching shape (natoms, 3)")
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("coordinates must be finite")

    reference = reference - reference.mean(axis=0, keepdims=True)
    candidate = candidate - candidate.mean(axis=0, keepdims=True)
    left, _, right_transpose = np.linalg.svd(reference.T @ candidate)
    rotation = left @ right_transpose
    if np.linalg.det(rotation) < 0.0:
        left[:, -1] *= -1.0
        rotation = left @ right_transpose
    residual = reference @ rotation - candidate
    return float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))


def cross_split_min_rmsd(
    positions_by_frame: Mapping[int, np.ndarray],
    split_by_frame: Mapping[int, str],
) -> dict:
    """Return the closest ordered-atom geometry pair from different splits."""

    frame_indices = sorted(int(frame) for frame in positions_by_frame)
    if set(frame_indices) != {int(frame) for frame in split_by_frame}:
        raise ValueError("positions and split mappings must contain the same frames")
    best: tuple[float, int, int] | None = None
    for left_offset, left_frame in enumerate(frame_indices):
        for right_frame in frame_indices[left_offset + 1 :]:
            if split_by_frame[left_frame] == split_by_frame[right_frame]:
                continue
            rmsd = kabsch_rmsd(
                positions_by_frame[left_frame], positions_by_frame[right_frame]
            )
            candidate = (rmsd, left_frame, right_frame)
            if best is None or candidate < best:
                best = candidate
    if best is None:
        raise ValueError("at least two different splits are required")
    return {
        "rmsd_A": best[0],
        "left_frame": best[1],
        "left_split": split_by_frame[best[1]],
        "right_frame": best[2],
        "right_split": split_by_frame[best[2]],
    }


def _selection_attempt(
    *,
    system: str,
    descriptors: np.ndarray,
    positions: np.ndarray,
    source_records: Sequence[Mapping],
    numerical_frames: Sequence[int],
    num_blocks: int,
    frames_per_block: int,
    min_frame_gap: int,
    exclusion_window: int,
    descriptor_mean_threshold: float,
    rmsd_threshold_A: float,
) -> dict:
    """Build one 11-block or 15-block selection attempt for a system."""

    frame_indices = np.arange(len(descriptors), dtype=np.int64)
    eligible = production_eligibility_mask(
        frame_indices,
        numerical_frames=numerical_frames,
        exclusion_window=exclusion_window,
    )
    selected_by_block: dict[int, list[int]] = {}
    for block_id, (start, end) in enumerate(continuous_blocks(len(descriptors), num_blocks)):
        block_mask = eligible[start:end]
        block_frames = frame_indices[start:end][block_mask]
        block_descriptors = descriptors[start:end][block_mask]
        selected_by_block[block_id] = deterministic_fps(
            block_descriptors,
            block_frames,
            count=frames_per_block,
            system=f"{system}:block-{block_id}",
            min_frame_gap=min_frame_gap,
        )

    split_counts = _SPLIT_MODES[num_blocks]
    block_scalar_means = np.asarray(
        [descriptors[selected_by_block[block_id], :4].mean(axis=0) for block_id in range(num_blocks)]
    )
    block_assignment, balance = assign_block_splits(
        np.arange(num_blocks),
        block_scalar_means,
        system=system,
        train_blocks=split_counts["train"],
        validation_blocks=split_counts["validation"],
        test_blocks=split_counts["test"],
    )

    split_by_frame = {
        frame: block_assignment[block_id]
        for block_id, frames in selected_by_block.items()
        for frame in frames
    }
    selected_positions = {frame: positions[frame] for frame in split_by_frame}
    near_duplicate = cross_split_min_rmsd(selected_positions, split_by_frame)
    pass_balance = (
        balance["max_standardized_mean_difference"] <= descriptor_mean_threshold
    )
    pass_leakage = near_duplicate["rmsd_A"] >= rmsd_threshold_A

    records = []
    for block_id in range(num_blocks):
        for frame in selected_by_block[block_id]:
            source_record = source_records[frame]
            records.append(
                {
                    "system": system,
                    "source_frame_index": frame,
                    "source_geometry_sha256": source_record["geometry_sha256"],
                    "source_molecular_geometry_sha256": source_record[
                        "molecular_geometry_sha256"
                    ],
                    "role": "production_label",
                    "primary_split": split_by_frame[frame],
                    "time_block": block_id,
                    "descriptor": [float(value) for value in descriptors[frame]],
                }
            )
    records.sort(key=lambda record: (record["time_block"], record["source_frame_index"]))
    return {
        "system": system,
        "num_blocks": num_blocks,
        "frames_per_block": frames_per_block,
        "production_count": len(records),
        "split_counts": {
            split: sum(record["primary_split"] == split for record in records)
            for split in ("train", "validation", "test")
        },
        "block_assignment": {
            str(block_id): block_assignment[block_id] for block_id in range(num_blocks)
        },
        "descriptor_balance": balance,
        "cross_split_min_kabsch_rmsd": near_duplicate,
        "descriptor_balance_pass": pass_balance,
        "near_duplicate_leakage_pass": pass_leakage,
        "pass": pass_balance and pass_leakage,
        "records": records,
    }


def _load_system(
    xyz_path: Path,
    *,
    num_frames: int,
    num_atoms: int,
    histogram_bins: int,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    descriptors = np.empty((num_frames, 4 + histogram_bins), dtype=np.float64)
    positions = np.empty((num_frames, num_atoms, 3), dtype=np.float64)
    symbols: tuple[str, ...] | None = None
    count = 0
    for frame in iter_extended_xyz(xyz_path):
        if frame["index"] != count:
            raise ValueError(f"{xyz_path.name}: non-contiguous frame index {frame['index']}")
        if len(frame["symbols"]) != num_atoms:
            raise ValueError(f"{xyz_path.name}: frame {count} atom-count mismatch")
        if symbols is None:
            symbols = frame["symbols"]
        elif frame["symbols"] != symbols:
            raise ValueError(f"{xyz_path.name}: frame {count} atom order changed")
        if count >= num_frames:
            raise ValueError(f"{xyz_path.name}: more than {num_frames} frames")
        positions[count] = frame["positions_A"]
        descriptors[count] = frame_descriptor(
            frame["positions_A"],
            frame["energy_kcal_mol"],
            histogram_bins=histogram_bins,
        )
        count += 1
    if count != num_frames or symbols is None:
        raise ValueError(f"{xyz_path.name}: expected {num_frames} frames, found {count}")
    return descriptors, positions, symbols


def _semantic_sha256(payload: Mapping) -> str:
    semantic = dict(payload)
    semantic.pop("semantic_sha256", None)
    encoded = json.dumps(
        semantic, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_selection(
    *,
    data_dir: str | Path,
    source_audit_path: str | Path,
    histogram_bins: int = 32,
    frames_per_block: int = 10,
    min_frame_gap: int = 20,
    exclusion_window: int = 20,
    descriptor_mean_threshold: float = 0.5,
    rmsd_threshold_A: float = 1.0e-3,
) -> dict:
    """Rebuild the complete deterministic MD22 selection artifact."""

    source_audit = json.loads(Path(source_audit_path).read_text(encoding="utf-8"))
    if source_audit.get("schema") != "mace-ictc-md22-source-audit-v2":
        raise ValueError("source audit schema mismatch")
    if set(source_audit.get("systems", {})) != set(_SYSTEMS):
        raise ValueError("source audit system set mismatch")

    loaded = {}
    attempts_11 = {}
    for system, contract in _SYSTEMS.items():
        xyz_path = Path(data_dir) / contract["xyz_name"]
        audit_system = source_audit["systems"][system]
        source_contract = audit_system["source_contract"]
        if source_contract["num_frames"] != contract["num_frames"]:
            raise ValueError(f"{system}: source-audit frame count mismatch")
        if source_contract["num_atoms"] != contract["num_atoms"]:
            raise ValueError(f"{system}: source-audit atom count mismatch")
        if sha256_file(xyz_path) != source_contract["xyz_sha256"]:
            raise ValueError(f"{system}: XYZ SHA256 mismatch")
        descriptors, positions, symbols = _load_system(
            xyz_path,
            num_frames=contract["num_frames"],
            num_atoms=contract["num_atoms"],
            histogram_bins=histogram_bins,
        )
        source_records = audit_system["xyz_audit"]["frame_records"]
        if len(source_records) != contract["num_frames"]:
            raise ValueError(f"{system}: source-audit record count mismatch")
        loaded[system] = (descriptors, positions, symbols, source_records)
        attempts_11[system] = _selection_attempt(
            system=system,
            descriptors=descriptors,
            positions=positions,
            source_records=source_records,
            numerical_frames=contract["numerical_frames"],
            num_blocks=11,
            frames_per_block=frames_per_block,
            min_frame_gap=min_frame_gap,
            exclusion_window=exclusion_window,
            descriptor_mean_threshold=descriptor_mean_threshold,
            rmsd_threshold_A=rmsd_threshold_A,
        )

    use_fallback = not all(attempt["pass"] for attempt in attempts_11.values())
    final_num_blocks = 15 if use_fallback else 11
    attempts_15 = {}
    if use_fallback:
        for system, contract in _SYSTEMS.items():
            descriptors, positions, _, source_records = loaded[system]
            attempts_15[system] = _selection_attempt(
                system=system,
                descriptors=descriptors,
                positions=positions,
                source_records=source_records,
                numerical_frames=contract["numerical_frames"],
                num_blocks=15,
                frames_per_block=frames_per_block,
                min_frame_gap=min_frame_gap,
                exclusion_window=exclusion_window,
                descriptor_mean_threshold=descriptor_mean_threshold,
                rmsd_threshold_A=rmsd_threshold_A,
            )
    final_attempts = attempts_15 if use_fallback else attempts_11

    systems = {}
    for system, contract in _SYSTEMS.items():
        descriptors, _, symbols, source_records = loaded[system]
        numerical_records = []
        for frame in contract["numerical_frames"]:
            source_record = source_records[frame]
            numerical_records.append(
                {
                    "system": system,
                    "source_frame_index": frame,
                    "source_geometry_sha256": source_record["geometry_sha256"],
                    "source_molecular_geometry_sha256": source_record[
                        "molecular_geometry_sha256"
                    ],
                    "role": "numerical_gate_only",
                    "primary_split": None,
                    "time_block": None,
                    "descriptor": [float(value) for value in descriptors[frame]],
                }
            )
        systems[system] = {
            "xyz_name": contract["xyz_name"],
            "xyz_sha256": source_audit["systems"][system]["source_contract"][
                "xyz_sha256"
            ],
            "num_source_frames": contract["num_frames"],
            "num_atoms": contract["num_atoms"],
            "atom_order": list(symbols),
            "numerical_gate_records": numerical_records,
            "initial_11_block_attempt": attempts_11[system],
            "fallback_15_block_attempt": attempts_15.get(system),
            "final_attempt": final_attempts[system],
        }

    production_total = sum(
        system_payload["final_attempt"]["production_count"]
        for system_payload in systems.values()
    )
    artifact_pass = all(
        system_payload["final_attempt"]["pass"] for system_payload in systems.values()
    ) and production_total in (220, 300)
    payload = {
        "schema": "mace-ictc-md22-frame-selection-v2",
        "dataset": "MD22",
        "scope": list(_SYSTEMS),
        "source_audit_semantic_sha256": source_audit["semantic_sha256"],
        "selection_contract": {
            "implementation": "numpy-deterministic-fps-v1",
            "external_descriptor_package": None,
            "descriptor_fields": [
                "source_energy_kcal_mol_per_atom",
                "molecular_diameter_A",
                "radius_of_gyration_A",
                "mean_pair_distance_over_diameter",
                f"normalized_pair_distance_histogram_{histogram_bins}_bins",
            ],
            "fps_metric": "euclidean_on_per-call_zscore_descriptor",
            "fps_initialization": "farthest_from_centroid",
            "fps_tie_break": "sha256(system_or_block:source_frame_index)",
            "frames_per_block": frames_per_block,
            "min_source_frame_gap": min_frame_gap,
            "numerical_frame_exclusion_window": exclusion_window,
            "primary_mode_blocks": 11,
            "fallback_mode_blocks": 15,
            "descriptor_mean_threshold": descriptor_mean_threshold,
            "cross_split_kabsch_rmsd_threshold_A": rmsd_threshold_A,
        },
        "final_num_blocks_per_system": final_num_blocks,
        "fallback_used": use_fallback,
        "production_total": production_total,
        "numerical_gate_only_total": 6,
        "label_contract": "mbd-energy-component-v1",
        "force_label_available": False,
        "stress_label_available": False,
        "raw_or_derived_geometry_public_redistribution_allowed": False,
        "license_identifier": "NOASSERTION",
        "artifact_valid": artifact_pass,
        "pass": artifact_pass,
        "systems": systems,
    }
    payload["semantic_sha256"] = _semantic_sha256(payload)
    return payload


def _write_new_json(path: Path, payload: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    temporary = path.with_name(f".{path.name}.part.{os.getpid()}")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--source-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--histogram-bins", type=int, default=32)
    parser.add_argument("--frames-per-block", type=int, default=10)
    parser.add_argument("--min-frame-gap", type=int, default=20)
    parser.add_argument("--exclusion-window", type=int, default=20)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    payload = build_selection(
        data_dir=args.data_dir,
        source_audit_path=args.source_audit,
        histogram_bins=args.histogram_bins,
        frames_per_block=args.frames_per_block,
        min_frame_gap=args.min_frame_gap,
        exclusion_window=args.exclusion_window,
    )
    _write_new_json(args.output, payload)
    print(
        "md22_frame_selection "
        f"pass={payload['pass']} production_total={payload['production_total']} "
        f"fallback_used={payload['fallback_used']} "
        f"semantic_sha256={payload['semantic_sha256']}"
    )
    return 0 if payload["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
