#!/usr/bin/env python3
"""Strict, dependency-light helpers for the MD22 MBD energy-label workflow.

The historical MD22 manifest in this workspace is not authoritative.  This
module provides the streaming parser and frozen charge contracts used by the
v2 source audit and later deterministic frame-selection stages.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import re
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import numpy as np


_ENERGY_RE = re.compile(r"(?:^|\s)Energy\s*=\s*([^\s]+)")
_DEFAULT_ZVAL = {"H": 1, "C": 4, "N": 5, "O": 6}
_CHARGE_CONTRACTS = {
    "AT-AT": {
        "element_counts": {"C": 20, "H": 22, "N": 14, "O": 4},
        "formal_charge": 0,
        "expected_valence_electrons": 196,
    },
    "AT-AT-CG-CG": {
        "element_counts": {"C": 38, "H": 42, "N": 30, "O": 8},
        "formal_charge": 0,
        "expected_valence_electrons": 392,
    },
}


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA256 digest of *path* without loading it into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_geometry_bytes(
    symbols: Sequence[str], positions: np.ndarray, *, center: bool
) -> bytes:
    array = np.asarray(positions, dtype=np.float64)
    if array.shape != (len(symbols), 3):
        raise ValueError(
            "geometry shape does not match symbols: "
            f"positions={array.shape}, symbols={len(symbols)}"
        )
    if not np.isfinite(array).all():
        raise ValueError("geometry contains non-finite coordinates")
    if any(not symbol or "\0" in symbol for symbol in symbols):
        raise ValueError("geometry contains an invalid element symbol")

    if center:
        array = array - array.mean(axis=0, keepdims=True)

    # Source coordinates are printed to finite decimal precision.  Rounding
    # suppresses insignificant subtraction noise introduced by translation
    # while retaining far more precision than the leakage threshold.
    array = np.round(array, decimals=10)
    array[array == 0.0] = 0.0  # canonicalise negative zero
    header = "\0".join(symbols).encode("ascii") + b"\0"
    return header + np.asarray(array, dtype="<f8").tobytes(order="C")


def geometry_sha256(symbols: Sequence[str], positions: np.ndarray) -> str:
    """Hash an ordered molecular geometry in its original coordinate frame."""

    return hashlib.sha256(
        _canonical_geometry_bytes(symbols, positions, center=False)
    ).hexdigest()


def molecular_geometry_sha256(
    symbols: Sequence[str], positions: np.ndarray
) -> str:
    """Hash an ordered geometry after removing its centroid translation."""

    return hashlib.sha256(
        _canonical_geometry_bytes(symbols, positions, center=True)
    ).hexdigest()


def iter_extended_xyz(path: str | Path) -> Iterator[dict]:
    """Yield strictly validated frames from the MD22 extended-XYZ format.

    Each atom row must contain ``species, x, y, z, fx, fy, fz``.  Energies,
    forces, and coordinates are parsed for source-integrity checks; only the
    coordinates are passed to the VASP label workflow.
    """

    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        frame_index = 0
        while True:
            natoms_line = handle.readline()
            while natoms_line and not natoms_line.strip():
                natoms_line = handle.readline()
            if not natoms_line:
                return

            try:
                natoms = int(natoms_line.strip())
            except ValueError as exc:
                raise ValueError(
                    f"frame {frame_index}: invalid atom count {natoms_line.strip()!r}"
                ) from exc
            if natoms <= 0:
                raise ValueError(f"frame {frame_index}: atom count must be positive")

            comment = handle.readline()
            if not comment:
                raise ValueError(f"frame {frame_index}: truncated before comment line")
            match = _ENERGY_RE.search(comment)
            if match is None:
                raise ValueError(f"frame {frame_index}: comment is missing Energy=")
            try:
                energy = float(match.group(1))
            except ValueError as exc:
                raise ValueError(f"frame {frame_index}: invalid energy") from exc
            if not np.isfinite(energy):
                raise ValueError(f"frame {frame_index}: non-finite energy")

            symbols: list[str] = []
            positions = np.empty((natoms, 3), dtype=np.float64)
            forces = np.empty((natoms, 3), dtype=np.float64)
            for atom_index in range(natoms):
                atom_line = handle.readline()
                if not atom_line:
                    raise ValueError(
                        f"frame {frame_index}: truncated at atom {atom_index}/{natoms}"
                    )
                fields = atom_line.split()
                if len(fields) != 7:
                    raise ValueError(
                        f"frame {frame_index}, atom {atom_index}: expected 7 fields, "
                        f"found {len(fields)}"
                    )
                symbols.append(fields[0])
                try:
                    values = np.asarray([float(value) for value in fields[1:]], dtype=np.float64)
                except ValueError as exc:
                    raise ValueError(
                        f"frame {frame_index}, atom {atom_index}: invalid numeric field"
                    ) from exc
                if not np.isfinite(values).all():
                    raise ValueError(
                        f"frame {frame_index}, atom {atom_index}: non-finite value"
                    )
                positions[atom_index] = values[:3]
                forces[atom_index] = values[3:]

            yield {
                "index": frame_index,
                "comment": comment.rstrip("\n"),
                "symbols": tuple(symbols),
                "positions_A": positions,
                "forces_kcal_mol_A": forces,
                "energy_kcal_mol": energy,
            }
            frame_index += 1


def audit_extended_xyz(
    path: str | Path, *, expected_natoms: int | None = None
) -> dict:
    """Stream a complete XYZ and return a reproducible source-integrity audit."""

    first_symbols: tuple[str, ...] | None = None
    counts: dict[str, int] | None = None
    exact_groups: defaultdict[str, list[int]] = defaultdict(list)
    molecular_groups: defaultdict[str, list[int]] = defaultdict(list)
    frame_records: list[dict] = []

    for frame in iter_extended_xyz(path):
        symbols = frame["symbols"]
        positions = frame["positions_A"]
        natoms = len(symbols)
        if expected_natoms is not None and natoms != expected_natoms:
            raise ValueError(
                f"frame {frame['index']}: atom count {natoms} != expected {expected_natoms}"
            )
        if first_symbols is None:
            first_symbols = symbols
            counts = dict(sorted(Counter(symbols).items()))
        elif natoms != len(first_symbols):
            raise ValueError(
                f"frame {frame['index']}: atom count {natoms} != first frame "
                f"{len(first_symbols)}"
            )
        elif symbols != first_symbols:
            raise ValueError(f"frame {frame['index']}: atom order differs from first frame")

        exact_hash = geometry_sha256(symbols, positions)
        molecular_hash = molecular_geometry_sha256(symbols, positions)
        exact_groups[exact_hash].append(frame["index"])
        molecular_groups[molecular_hash].append(frame["index"])
        frame_records.append(
            {
                "frame_index": frame["index"],
                "energy_kcal_mol": frame["energy_kcal_mol"],
                "geometry_sha256": exact_hash,
                "molecular_geometry_sha256": molecular_hash,
            }
        )

    if first_symbols is None or counts is None:
        raise ValueError("XYZ contains no frames")

    duplicate_frame_groups = sorted(
        (indices for indices in exact_groups.values() if len(indices) > 1),
        key=lambda indices: indices[0],
    )
    molecular_duplicate_frame_groups = sorted(
        (indices for indices in molecular_groups.values() if len(indices) > 1),
        key=lambda indices: indices[0],
    )
    return {
        "path": str(Path(path).resolve()),
        "xyz_sha256": sha256_file(path),
        "num_frames": len(frame_records),
        "num_atoms": len(first_symbols),
        "element_counts": counts,
        "atom_order": list(first_symbols),
        "all_finite": True,
        "duplicate_frame_groups": duplicate_frame_groups,
        "molecular_duplicate_frame_groups": molecular_duplicate_frame_groups,
        "frame_records": frame_records,
    }


def validate_charge_contract(system: str, element_counts: Mapping[str, int]) -> dict:
    """Validate a system against the frozen neutral-molecule charge contract."""

    if system not in _CHARGE_CONTRACTS:
        raise ValueError(f"unknown MD22 system {system!r}")
    contract = _CHARGE_CONTRACTS[system]
    actual_counts = dict(sorted((str(key), int(value)) for key, value in element_counts.items()))
    expected_counts = dict(sorted(contract["element_counts"].items()))
    if actual_counts != expected_counts:
        raise ValueError(
            f"{system}: element counts {actual_counts} != frozen contract {expected_counts}"
        )

    computed_electrons = sum(_DEFAULT_ZVAL[symbol] * count for symbol, count in actual_counts.items())
    if computed_electrons != contract["expected_valence_electrons"]:
        raise ValueError(
            f"{system}: computed valence electrons {computed_electrons} != frozen "
            f"contract {contract['expected_valence_electrons']}"
        )
    return {
        "system": system,
        "element_counts": expected_counts,
        "formal_charge": contract["formal_charge"],
        "default_zval": dict(_DEFAULT_ZVAL),
        "expected_valence_electrons": computed_electrons,
        "incar_nelect_override": False,
    }

