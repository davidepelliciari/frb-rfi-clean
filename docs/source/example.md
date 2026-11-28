# Worked example (synthetic data)

This example runs the whole pipeline on a **synthetic** observation and shows what every step does. All
the figures in this documentation come from it; the script that builds them is
`docs/source/scripts/make_figures.py`.

## The synthetic observation

30 s, 128 channels of 1 MHz (1350–1478 MHz), 64 µs, 8 bit, with:

| Ingredient | Description |
|---|---|
| bandpass | non-flat level and noise across the band |
| gain step | all channels × 0.8 between 8.0 and 9.2 s |
| common-mode noise | red noise (∝ 1/f above 0.2 Hz) shared by all channels, with a channel-dependent coupling (0.5–1.5) |
| periodic interference | 1 ms pulses at 50 Hz in all channels |
| radar-like trains | 6 pulses of 0.5 ms every 3 ms at 5, 15 and 25 s; the one at 15 s only in the lower half of the band |
| bad channels | one impulsive channel and a block of four channels with three times the noise |
| FRB 1 | DM 300, 1 ms, at 15.05 s — right after the partial-band radar train |
| FRB 2 | DM 150, 2 ms, at 10.3 s |

## Running the pipeline

```bash
python3 tools/rfi_pipeline.py synthetic_processed.fil clean/synthetic_processed.fil --keep
```

Summary of the run (from `pipeline.json`; about 20 s in total for 30 s of data):

| Step | Result |
|---|---|
| 1 | 1 channel masked (the impulsive one: kurtosis z = +129); both edges of the gain step found (8.0 and 9.2 s); 0.03% of cells replaced |
| 2 | one family found, $f_0$ = 50.000 Hz with 31 lines, subtracted; 0 lines left |
| 3 | 20 zero-DM events found and removed (the three radar trains), none protected; 0.05% of the data replaced |
| 4 | zero-DM noise excess at 1 ms from 7.5 to 0.15; median gain 1.01 |

The block of four noisy channels is not masked: it is wider than half of the window used to compare a
channel with its neighbours (5 channels here), so its channels look normal to each other. They are
normalised by step 1, and Gaussian channels with a higher σ cost only a little sensitivity. See
{doc}`limitations`.

## Step by step

```{figure} _static/steps_dm0.png
:width: 100%

The 200 ms around FRB 1, at DM 0, in the original file and after each step (each panel with its own
colour scale). For each file: the time series (mean of the active channels), the dynamic spectrum and the
spectrum averaged over the window.
```

- **Original.** The bandpass dominates the spectrum; the radar train is the group of vertical lines at
  20–35 ms in the lower half of the band; the impulsive channel is the horizontal line near 1388 MHz; the
  50 Hz pulses and the common mode appear as faint vertical stripes. The FRB is the faint diagonal
  track.
- **Step 1.** The bandpass is flat and the bad channels are masked. Cells hit by the strongest radar
  pulses have been replaced; the rest of the train remains in the time series.
- **Step 2.** The 50 Hz pulses are gone (subtracted channel by channel).
- **Step 3.** The radar train is gone from the dynamic spectrum and from the time series; the FRB track,
  which crosses the same region of the band a few tens of ms later, is untouched. The common-mode
  variations are now the dominant structure of the time series.
- **Step 4.** The common mode is subtracted: the time series is flat at all scales and the FRB track is
  the most prominent feature.

```{figure} _static/gainstep_dm0.png
:width: 100%

3.5 s around the gain step (8.0–9.2 s), at DM 0, before and after the pipeline. The step, the bandpass
and the slow common-mode variations disappear; the dispersed track near 3.3 s is FRB 2 (DM 150).
```

```{figure} _static/frb_dm300.png
:width: 100%

FRB 1 dedispersed at DM 300, before and after the pipeline, in units of each channel's σ.
```

## Effect on a single-pulse search

The simplified CPU search of `frbclean.minisearch` (DM 25–400, S/N ≥ 7) on the original and on the
cleaned file:

| | Original | After the pipeline |
|---|---|---|
| FRB 1 (DM 300, 1 ms) and FRB 2 (DM 150, 2 ms) | neither detected | both detected (S/N 26.1 and 30.5) |
| false candidates | 1 (the radar train at 25 s) | 0 |

In the original file the bandpass, the noisy channels, the periodic signal and above all the
common-mode noise raise the noise of the dedispersed series so much that neither burst passes the
threshold. (The search uses a coarse DM grid for speed, so the S/N values are lower than the optimal
ones.)

:::{note}
This is an illustration on synthetic data with a simplified search. The performance of the pipeline with
a real search (Heimdall + FETCH) is measured with injection campaigns: see {doc}`completeness`.
:::
