# Output and diagnostic files

## Single tools

| File | Written by | Content |
|---|---|---|
| `OUT.clean.json` | step 1 | masked channels and reasons, changepoints, replaced cells/intervals, protected events |
| `OUT.clean.npz` | step 1 | level and noise per channel vs time, mask, block statistics |
| `OUT.periodic.json` | step 2 | lines before/after, harmonic families, dispersion test, decisions |
| `OUT.periodic_spectrum.png/.npz` | step 2 | zero-DM spectrum before and after |
| `OUT.impulses.json` | step 3 | events found, removed, protected; fraction of data replaced |
| `OUT.impulses_events.csv` | step 3 | one row per event |
| `OUT.commonmode.json/.npz` | step 4 | zero-DM noise excess before/after, split excess, gains |

## `rfi_pipeline.py`

`OUTPUT.pipeline/` contains:

- `pipeline.json` — the command, the code version (git commit, with a flag if there are local
  changes), start time, status, run time and the main numbers of every step;
- `stepN.log` — the screen output of every step, starting with the exact command;
- the files above, renamed `stepN.<suffix>` (e.g. `step1.clean.json`, `step3.impulses_events.csv`);
- with `--keep`, the intermediate filterbanks `NAME.step1.fil`, `NAME.step2.fil`, `NAME.step3.fil`.

Example of the summary printed by `rfi_pipeline.py` for the synthetic observation of {doc}`../example`
(messages translated; the tools currently print them in Italian):

```text
step 1 (basic cleaning: mask, normalisation, anomalous cells) ...
       done in 0.1 min. masked channels 1, gain steps 2, cells replaced 0.026%
step 2 (periodic RFI) ...
       done in 0.1 min. periodic lines 31 -> 0
step 3 (zero-DM impulses) ...
       done in 0.1 min. events 20, removed 20, protected 0, data replaced 0.05%
step 4 (common-mode noise) ...
       done in 0.1 min. zero-DM noise excess 7.51 -> 0.15, median gain 1.01
```

