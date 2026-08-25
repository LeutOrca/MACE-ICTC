#!/usr/bin/env python3
"""Copy a processed MACE-ICTC H5 and add canonical ``total_charge`` scalars.

The legacy name ``charge`` is intentionally mapped only when ``--from-legacy-charge``
is supplied.  Without it, missing values become neutral (zero).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


def convert(source: Path, destination: Path, *, from_legacy_charge: bool) -> None:
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite {destination}")
    with h5py.File(source, "r") as src, h5py.File(destination, "w") as dst:
        for key, value in src.attrs.items():
            dst.attrs[key] = value
        dst.attrs["total_charge_schema"] = "per_graph_scalar_v1"
        dst.attrs["total_charge_legacy_charge_mapped"] = bool(from_legacy_charge)
        for name in src:
            src.copy(name, dst)
            group = dst[name]
            if not isinstance(group, h5py.Group) or "total_charge" in group:
                continue
            if from_legacy_charge and "charge" in group:
                raw = np.asarray(group["charge"][()])
                if raw.size != 1:
                    raise ValueError(f"{name}/charge is not scalar: shape={raw.shape}")
                value = float(raw.reshape(-1)[0])
            else:
                value = 0.0
            group.create_dataset("total_charge", data=np.float64(value))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--from-legacy-charge",
        action="store_true",
        help="explicitly map each scalar sample/charge dataset to total_charge",
    )
    args = parser.parse_args()
    convert(args.source, args.destination, from_legacy_charge=args.from_legacy_charge)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
