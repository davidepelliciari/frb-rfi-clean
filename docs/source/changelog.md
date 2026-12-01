# Changelog

## 0.1 (development)

- Renamed to **RFINE** (RFI Filtering for Impulsive and Non-stationary Emission): repository `rfine`, Python
  package `rfine` (the old `frbclean` package is kept as a deprecated alias).
- Step 1: optional multi-pass channel mask (`--mask-passes`) and intermittent-RFI criterion
  (`--mask-pct`), both off by default; block statistics saved in the diagnostic `.npz`.
- Completeness campaigns: comparison searches with `rfifind` and IQRM (`STEPS=... presto iqrm ...`).
- `plot_dynspec.py`: `--lang en` for English labels.
- Step 4: level of each channel from the block mean, interpolated between blocks (no block steps).
- Step 3: peeling of disjoint impulses in a group, two-stage dispersion veto, region growing, local
  replacement level.
- `rfi_pipeline.py`: the whole pipeline with one command.
- First versions of steps 1–4, RFI survey, injector, completeness tools.
