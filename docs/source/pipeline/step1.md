# Step 1 — mask, normalisation and bad cells

```bash
python3 tools/rfi_clean.py input.fil step1.fil
```

Step 1 turns raw data into normalised channels with a common scale, removes the effect of gain
steps, masks bad channels and replaces time-frequency cells with anomalous variance. It reads the
file three times.

## 1. Gain steps (level changepoints)

Backends with automatic gain control, or other instabilities, produce sudden changes of level that
affect many channels at once. A running mean across such a step creates a slow artefact that the
search sees as a wide pulse.

- The zero-DM series of 16 sub-bands is built at 0.5 ms resolution.
- A step filter (difference of the means of two 20 ms windows) is run on every sub-band; a step is a
  local maximum of the largest sub-band response above 6 robust σ.
- **Persistence test.** The new level must persist: the mean of a 0.2 s window starting 0.1 s after the
  step must differ from that before the step by at least half of the step. A burst returns to the
  original level and is not mistaken for a step.

Detected changepoints split the observation into segments; statistics are never computed across them.

## 2. Level and noise per channel; channel mask

- In every segment, windows of 0.2 s (`--stat-window`) give a clipped mean and standard deviation per
  channel (samples within 3 robust σ, on a sub-sample of up to 1024 samples per window).
- These time series are smoothed with a running median over 5 windows (`--norm-span`) *within* each
  segment: the median follows steps but ignores disturbances shorter than about half its span.

**Automatic channel mask.** On blocks of 4 s the tool computes, for each channel, the standard
deviation, the excess kurtosis and the fraction of samples beyond 6σ. A channel is masked if, using
the median over time of these quantities:

- its noise deviates from a running median over ~nch/32 neighbouring channels by more than 5 robust σ
  (`--chan-z`) and by more than 10%;
- its kurtosis, or its outlier fraction (if above 0.1%), exceeds the distribution over all channels
  by more than 5 robust σ;
- it is dead (zero noise).

User masks can be added with `--mask-chans 110,121-127` or `--mask-file FILE` (one `min max` range per
line); `--no-auto-mask` disables the automatic mask.

:::{admonition} Optional mask extensions (off by default)
:class: note

Two extensions are implemented and tested but **disabled by default**, so that results stay
identical to the validated version:

- `--mask-passes 3`: from the second pass on, channels already masked are excluded from the *local*
  noise reference. A wide block of interference otherwise contaminates the reference of the channels
  at its edges, which then escape the mask. The global criteria (kurtosis, outliers) are not
  repeated: removing the tails at every pass would shrink their robust σ and mask channels in a
  cascade.
- `--mask-pct 90`: besides the median over time, the kurtosis exceeded by at least 10% of the 4 s
  blocks (and by at least 3 blocks) is tested. This catches interference present in a minority of the
  blocks, invisible to the median; a single episode is still left to the cell replacement.
:::

## 3. Normalisation and cell replacement

- Every sample is normalised, $z = (x - \mu(t)) / \sigma(t)$, with level and noise interpolated
  linearly between window centres (never across a changepoint), at 1 ms resolution.
- The data are divided into cells of 8 ms (`--cell`) per channel. The variance of each cell is
  estimated from the **differences between consecutive samples**, $\frac{1}{2}\langle (z_{i+1}-z_i)^2 \rangle$,
  which is insensitive to smooth signals such as a burst wider than a few samples but sensitive to the
  noise added by interference.
- Cells above the block median by more than 6 robust σ (`--cell-sigma`) are replaced with Gaussian noise.
- If more than half of the channels are anomalous in an interval (`--row-frac`), the whole interval is
  replaced.
- **Dispersion veto.** Before replacing an event that involves at least 2% of the channels, the
  event is dedispersed over DM 15–1000; if it is stronger along a dispersed track than at DM 0 (ratio
  ≥ 1.2 and S/N ≥ 7), the cells along the track are left untouched and the event is reported as
  *protected*.
- Output: $y = \mu_{out} + \sigma_{out}\, z$, rounded and clipped to the data type. Masked channels are
  set to $\mu_{out}$.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--mask-chans LIST` | — | channels to mask, e.g. `110,121-127,185` |
| `--mask-file FILE` | — | file with `min max` channel ranges |
| `--no-auto-mask` | off | disable the automatic mask |
| `--chan-z Z` | 5 | threshold of the automatic mask (robust σ) |
| `--mask-passes N` | 1 | passes of the automatic mask (3 recommended, see above) |
| `--mask-pct P` | 0 | percentile of the block kurtosis for intermittent RFI (90 recommended; 0 = off) |
| `--stat-window S` | 0.2 | window for level and noise [s] |
| `--norm-span N` | 5 | windows in the running median |
| `--cell S` | 0.008 | cell duration [s] |
| `--cell-sigma Z` | 6 | cell threshold (robust σ) |
| `--row-frac F` | 0.5 | fraction of bad channels for replacing a whole interval |
| `--sample-clip Z` | off | also replace single samples with \|z\| > Z |
| `--tmax T` | — | process only the first T seconds (statistics still use the whole file) |
| `--seed N` | 0 | random seed for the replacement noise |

## Outputs

- `OUT.clean.json`: masked channels with the reason, changepoints, fraction of cells and intervals
  replaced, saturated samples, protected events, the 20 blocks with most replaced cells.
- `OUT.clean.npz`: level and noise per channel and window, changepoints, mask, replaced fraction per
  block, block statistics used by the mask (noise, kurtosis, outlier fraction).

## Validated behaviour

On synthetic data with gain steps, noise bursts, an impulsive channel, glitches and broadband pulses
(`tests/test_clean.py`): changepoints are found within 5 ms, the impulsive channel is the only one
masked, the disturbances no longer produce candidates, and injected FRBs (0.05–50 ms, S/N 12–1000,
DM 30–500) keep their S/N within −6% / +10%. The gain comes from the normalisation, which gives all
channels the same weight.
