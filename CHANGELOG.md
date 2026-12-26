# Changelog

Dates and entries come from the commit history.

## Unreleased

- `singularity_cli` refuses a malformed or non-finite number. Before, `--spin abc` rendered a non-spinning hole and `--spin 0.9x` was read as 0.9.
- The web demo shows its fallback message when WebGPU is present but no adapter is, where it showed a black canvas.
- Docs: the validation table in `PHYSICS.md` names test files that exist, and the about page states the tested tolerances.

## 2026-12

- CPU physics gate for the geodesic integrator, run by ctest.
- CI and release runners moved to macOS 15.
- README redesign; stale claims in the docs fixed.

## 2026-07

- Radius-adaptive integrator step and a faster web demo with a performance panel and Learn cards.
- Analytic Hamiltonian partials, which removed the seam on the Kerr polar axis.

## 1.0.0 (2026-04-25)

- First release.
