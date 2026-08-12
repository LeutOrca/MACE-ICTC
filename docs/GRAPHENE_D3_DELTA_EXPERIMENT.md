# Graphene D3-delta experiment record

## Objective

Test whether the MACE-ICTC pairwise-C6 head learns a transferable dispersion
response from labels that isolate the VASP D3(BJ) contribution:

`delta_E_D3 = E(PBE+D3, IVDW=12) - E(PBE, IVDW=0)`

`delta_F_D3 = F(PBE+D3, IVDW=12) - F(PBE, IVDW=0)`

The short-range graph must be limited to 3 A and an independent 12 A graph
must be stored in `dispersion_edge_*`.

## Frozen baseline

- Snapshot: `artifacts/frozen/graphene-c6-vasp110-20260810-v1`
- Snapshot size: 128 MB
- Git HEAD at freeze: `c86169a860df23d83a2178c5231e59ceb0405cf4`
- Dirty-worktree patch, environment, inputs, outputs, logs and SHA-256 files
  are included in the snapshot.
- The snapshot passed `sha256sum -c SHA256SUMS` and is read-only.

## Baseline audit finding

`vasp-residual/processed_train77.h5` contains no `dispersion_edge_*` datasets.
Its ordinary graph has maximum edge length about 4.99 A. Therefore the prior
amplitude-ratio result is useful evidence for parameter learning plus analytic
tail extrapolation, but is not the final 12 A training-connectivity result.

## Phase 1: nine-point paired audit

Sources: `src00`, `src07`, `src08`.

Separations: 3.2, 4.5 and 8.0 A.

New output root:

`0-data/public/graphene-colabfit-PRB2019/vasp-d3-paired`

The existing `vasp-residual` tree is immutable input. New PBE-only calculations
use the same POSCAR, POTCAR, KPOINTS and electronic settings, with `IVDW=0`.
`LWAVE` and `LCHARG` are disabled to avoid another large restart-data tree.

Hard audit gates:

1. Nine results and three complete source curves are present.
2. Every PBE-only calculation is electronically converged and run-complete.
3. Paired Cartesian positions differ by no more than 2e-6 A.
4. `delta_E_D3` matches VASP `Edisp` within 2e-4 eV.
5. Net D3-delta force norm is at most 2e-4 eV/A.
6. D3 energy is monotonic over 3.2, 4.5 and 8.0 A for every source.
7. The layer-normal D3 force has a consistent direction for every source.

Full 110-point PBE-only production is forbidden until this gate passes.

## Phase 2: full paired dataset

- 10 sources x 11 separations = 110 strictly paired calculations.
- Source split: src00-06 train (77), src07-09 held out (33).
- Build regular 3 A edges plus explicit 12 A `dispersion_edge_*` edges.
- Preserve source and separation annotations in `dataset_manifest.csv`.
- Record label scales in `dataset_summary.json` before selecting loss weights.

## Phase 3: model gate

Run three learned C6 seeds, a shuffled-label control, a fixed/untrained prior,
an energy-only ablation and a no-long-range-edge ablation. Use unique checkpoint
names containing the experiment tag and SLURM job ID.

Pre-registered paper-level gates:

- held-out-source direction consistency >= 0.90;
- median Spearman >= 0.80;
- median amplitude ratio in [0.50, 2.00];
- consistent conclusion across three seeds;
- shuffle control fails and learned model beats fixed/untrained prior;
- both atom-force and layer-normal-force error improve;
- learned C6/R0/s6 do not collapse to numerical floors.

Isotropic MBD is gated on C6 passing. Anisotropic MBD, production MD and AOTI
deployment remain out of scope until the scientific gate passes.

## Execution log

- 2026-08-11: frozen baseline created and verified.
- 2026-08-11: nine paired PBE-only input directories and hash-linked manifest created.
- 2026-08-11: static Python and SLURM checks passed.
- 2026-08-11: temporary end-to-end smoke test passed; regular cutoff was
  3.0 A and explicit dispersion edges reached 11.9999 A.
- 2026-08-11: submitted nine-point paired PBE-only audit as SLURM array job
  `54893` (`1-9%3`, partition `CPU-INT`). Initial state: `PENDING`.
- 2026-08-11: submitted gate job `54897` with dependency `afterany:54893`.
  It writes `audit_report.json`; only a true gate prepares the 110-point full
  manifest and submits `vasp_pbe_pair_full.sbatch`. A failed or incomplete gate
  exits before any full calculation is submitted.
- 2026-08-11: submitted post-gate scheduler job `54898` with dependency
  `afterok:54897`. On a passed gate it schedules dataset construction after the
  full PBE array, then schedules the seven-task C6/control matrix only after the
  110-point dataset and SHA-256 verification succeed.
- 2026-08-11: submitted evaluation scheduler job `54899` with dependency
  `afterok:54898`. It schedules held-out D3-delta energy and force evaluation
  after the seven-task training array, including the pre-registered direction,
  Spearman, amplitude-ratio, shuffle-control and fixed-prior gates.
