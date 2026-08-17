#!/usr/bin/env python3
"""Static policy audit for complex-electrostatics Slurm scripts."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("script", type=Path)
    args = parser.parse_args()
    text = args.script.read_text()
    is_gpu = "#SBATCH --partition=GPU-A100" in text
    is_cpu = "#SBATCH --partition=CPU-AMD" in text
    array_match = re.search(r"#SBATCH --array=.*%(\d+)\s*$", text, re.MULTILINE)
    checks = {
        "allowed_partition": is_gpu or is_cpu,
        "one_node": "#SBATCH --nodes=1" in text,
        "gpu_resource_policy": ("#SBATCH --gres=gpu:1" in text) if is_gpu else ("#SBATCH --gres=" not in text),
        "one_task": "#SBATCH --ntasks-per-node=1" in text,
        "eight_cpus": "#SBATCH --cpus-per-task=8" in text,
        "array_throttle": (
            array_match is None or int(array_match.group(1)) <= (3 if is_gpu else 4)
        ),
        "no_forbidden_cpu_partition": not any(name in text for name in ("CPU-INT", "CPU-Cheng")),
        "ictc_environment": "/miniconda3/envs/ictc/bin/python" in text,
    }
    if "run_complex_electrostatics_pilot.py" in text:
        checks["water_manifest_guard"] = "contains_explicit_water=false" in Path(
            "scripts/run_complex_electrostatics_pilot.py"
        ).read_text()
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} {name}")
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
