# ADR-0001: Make long-range training and deployment boundaries explicit

## Status

Accepted

## Date

2026-08-19

## Context

The P3 code review found four independent reliability hazards around the long-range stack:

- the SLQ square-root safety ceiling introduced a measurable bias on a healthy MBD spectrum;
- nonperiodic direct Coulomb and Cartesian multipole evaluation retained quadratic pair activations
  during force backpropagation;
- the converter parity test imported the optional `mace` package unconditionally;
- cuEquivariance 0.10.0 called a PyTorch FX probe name that is absent in the project runtime.

The user-facing manuals also did not state the canonical graph-charge contract, finite-cutoff
nonperiodic behavior, pairwise-only dispersion switching, or the difference between raw PD-spectrum
validation and the guarded SLQ surrogate. The repository must remain usable in the base `ictc`
environment without silently installing or pinning external packages.

## Decision

1. Keep dense `mbd` as an O(N³) reference/oracle and use `mbd-slq` as the matrix-free production
   approximation. Replace the first-order spectral ceiling with a fourth-order log-domain soft cap;
   it is effectively neutral on physical Ritz values while keeping runaway values finite. The
   detached PD rescaling remains a safety guard, not a substitute for validating the raw symmetric
   coupled-oscillator spectrum on a small representative graph. The manuals require checking
   `eigvalsh((C + C.T)/2)` before any guard or clamp and distinguish `rho_M_max`/`pd_guard_triggered`
   diagnostics from raw eigenvalues.
2. Evaluate nonperiodic monopole and multipole Coulomb interactions in row/column blocks with the
   default `pair_chunk_size=256`. In eager autograd, use recompute-on-backward custom functions so
   saved force activations remain bounded; TorchScript/compile tracing keeps the ordinary helper.
   The finite-cutoff vacuum path remains in the core and does not emit a packed reciprocal source.
3. Make the `mace-torch` converter test's optional dependency contract explicit with
   `pytest.importorskip("mace")`.
   Collection in a base environment must succeed, while converter parity remains unclaimed until a
   separately approved environment supplies the package.
4. Before importing cuEquivariance Torch primitives, install a narrow conditional compatibility
   alias from `torch.fx._symbolic_trace.is_fx_tracing` to
   `is_fx_symbolic_tracing` when the latter is absent. Do not upgrade, pin, or install cuEq/PyTorch
   as part of this repair; GPU validation remains an environment-dependent acceptance item.
5. Keep the English and Chinese manuals semantically aligned with these boundaries, including total
   charge projection (`q' = q - mean(q) + Q/N`), deployment limits, cutoff switching semantics, and
   dense-versus-SLQ expectations.

## Alternatives considered

### Use the old first-order SLQ ceiling

Rejected: `ceil*g/(ceil+g)` perturbs every normal eigenvalue by a first-order term and failed the
dense-vs-SLQ physical-spectrum oracle. A fourth-order log-domain cap preserves the safety role with
negligible healthy-spectrum bias.

### Retain plain chunking for direct Coulomb

Rejected: row/column chunking alone still lets autograd retain every block graph, recreating an
N-squared activation footprint. Recompute-on-backward is required for the memory bound.

### Install or pin a newer converter/cuEq dependency

Rejected for this repair: dependency installation requires explicit approval and would change the
runtime contract. The converter is explicitly optional and the cuEq mismatch is handled by a
version-conditional shim while preserving real GPU tests.

### Treat a finite guarded MBD output as PD evidence

Rejected: the spectral floor, ceiling, and detached rescaling intentionally mask unphysical raw
operators. Raw `C` eigenvalues must be audited separately before interpreting guard activity.

## Consequences

- Healthy MBD dense/SLQ comparisons no longer carry the former ceiling bias, while runaway Ritz
  values still produce finite outputs.
- Nonperiodic force training has bounded activation memory but retains quadratic pair work; large
  systems should choose a reciprocal/mesh boundary when physically valid.
- Dense MBD is not an AOTI deployment mode; deployed MBD uses the matching C++ operator and a
  stochastic trace estimator that is not bitwise identical to training.
- The compatibility shim is intentionally narrow and should be removed once the supported
  PyTorch/cuEq pair exposes the same FX probe name. CUDA/cuEq make-FX coverage is still required on
  a GPU host.

## Verification evidence

The implementation is split across local commits on `fix/mbd-slq-operator-consistency`:

- `6a671e8` — unbiased/finite SLQ spectral ceiling and MBD regressions;
- `4a0b8f6` — bounded direct-Coulomb blocks, higher-order gradients, compile/export checks;
- `0aeb2e1` — optional converter import contract;
- `a65f27d` — conditional cuEq/PyTorch FX bridge.

Focused regressions passed in `ictc`: total-charge/direct-Coulomb (`10 passed`), multipole long-range
(`16 passed`), cuEq CPU parity (`2 passed, 3 skipped` without CUDA), and AOTI export (`4 passed`).
The full-suite baseline exceptions and the unavailable GPU validation are recorded in
`todo/06-repair-long-range-review-findings.md`; no Slurm outputs or benchmark paths were modified.
