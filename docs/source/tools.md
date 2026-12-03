# Diagnostic tools

## `rfi_survey.py` — RFI census

```bash
python3 tools/rfi_survey.py obs.fil --out survey_obs/
python3 tools/rfi_survey.py obs.fil --out survey_obs/ --spectrum     # also the zero-DM power spectrum
python3 tools/rfi_survey.py obs.fil --out test/ --tmax 120           # first 120 s only
```

A single pass over the file (any band, sampling time and bit depth 1–32) that characterises the
interference. Products in the output directory:

| File | Content |
|---|---|
| `summary.json` | events per hour above several S/N thresholds, fraction of time occupied, events by width and by band fraction, the 20 strongest events, suspect channels, periodicities |
| `events.csv` | one zero-DM event per row: time, width, S/N (full band and best sub-band), sub-bands hit |
| `periodicity.csv` | periodicities in the zero-DM series and in the event trains (all events and broadband only); for event trains the period is refined with a Rayleigh test |
| `flagged_channels.txt` | suspect channels as `min max` ranges (usable as a mask file) |
| `channels.png` | bandpass, noise, kurtosis and outlier fraction per channel (median and 10–90% over time) |
| `dynspec.png` | dynamic spectrum of the whole observation: mean per bin (slow structure) and maximum per bin (impulses) |
| `events.png` | events in the width–time plane, cumulative rate vs S/N, band fraction, rate vs time |
| `zerodm.png` | full-band zero-DM series (~1 ms) |
| `survey.npz` | raw survey data (block statistics per channel, reduced dynamic spectra, zero-DM series) |

With `--spectrum`, the power spectrum of the zero-DM series (full band and 16 sub-bands) is computed
up to the native Nyquist frequency, and `spectrum.png`, `spectrum_lines.csv` (lines above 10 × the
continuum, with their harmonic family) and `spectrum.npz` are written.

| Option | Default | Meaning |
|---|---|---|
| `--nsub N` | 16 | sub-bands |
| `--max-width S` | 0.032 | maximum event width [s] |
| `--thresh Z` | 6 | event S/N threshold |
| `--block S` | automatic | block duration [s] |
| `--tmax T` | — | analyse only the first T seconds |
| `--spectrum` | off | zero-DM power spectrum |
| `--spectrum-fmax F` | Nyquist | maximum frequency of the spectrum [Hz] (lower values sum samples and can alias) |

How to read the survey dynamic spectrum:

- **Mean per bin.** Each pixel is the mean of a channel over the bin, minus the channel's typical level,
  divided by its single-sample σ. On white noise it fluctuates by only 1/√(samples per bin), so
  anything visible is real slow structure: horizontal lines are channels with a different but constant
  level (harmless), vertical stripes are broadband variations, localised patches are narrow-band
  emission lasting seconds.
- **Maximum per bin.** The largest sample of the bin, in the same units: it shows impulses. For Gaussian
  noise, values of 4–7σ are expected for bins of tens of thousands of samples.

### `compare_spectra.py`

```bash
python3 tools/compare_spectra.py survey_step1/ survey_step2/ --labels "step 1" "step 2" --out cmp/
```

Overlays two zero-DM spectra (from `rfi_survey.py --spectrum`), plots their ratio and, for every line of
the first, reports the fraction of power (above the continuum) left in the second.

## `plot_dynspec.py` — dynamic spectra, stacked

```bash
python3 tools/plot_dynspec.py original.fil cleaned.fil --labels original cleaned \
        --start 15.02 --window 80 --dm 300 --tres 0.25 --nchan 64 --units sigma --lang en -o frb.png
```

Draws, for one or more files, one above the other with the same time axis: the time series (mean over
active channels), the dynamic spectrum dedispersed at the chosen DM, and on the right the spectrum
averaged over the window, with its colour bar.

```{figure} _static/frb_dm300.png
:width: 100%

`plot_dynspec.py` on the synthetic observation: an FRB at DM 300 before (top) and after the full
pipeline (bottom), in units of each channel's σ. The bandpass slope and the slow structure are gone; the
burst is unchanged.
```

| Option | Default | Meaning |
|---|---|---|
| `--start S` | required | start time [s], at the highest-frequency channel |
| `--window MS` | required | duration shown [ms] |
| `--dm DM` | 0 | dedispersion DM |
| `--tres MS` | native | time resolution [ms] (clamped to the sampling time) |
| `--nchan N` | 64 | channels shown (groups of adjacent channels are averaged) |
| `--units {counts,sigma}` | counts | file values, or each channel in units of its own σ |
| `--ref S` | 2 | reference window for channel median and σ [s] |
| `--own-scale` | off | separate colour scale and y axis for each file |
| `--vmin/--vmax` | percentile | colour scale limits |
| `--cmap {gray,viridis,RdBu_r}` | gray | colour map |
| `--lang {it,en}` | it | language of the labels |
| `--labels ...` | file names | panel labels |

Masked channels (constant in the file) are shown in a light colour (pink with the grey colour map). A
group of channels is shown as masked only when all its channels are masked; a group with some live
channels shows their mean.

:::{tip}
With `--units counts` and the shared colour scale, files with a different scale (e.g. an original file
and a step-1 output, whose noise is rescaled to 8 counts) look different in contrast even if their S/N is
the same. Use `--units sigma` to compare signal visibility, or `--own-scale`.
:::

## `plot_cand.py` — candidate viewer

```bash
python3 tools/plot_cand.py original.fil cleaned.fil --t 15.05 --dm 300 --labels original cleaned -o cand.png
```

For a candidate time and DM, shows side by side for each file: the dedispersed profile, the
dedispersed dynamic spectrum, the zero-DM dynamic spectrum with the expected dispersed track, and the
DM–time plane. Channel statistics and boxcar normalisation use a ±1 s window (`--norm-win`), so that the
S/N of wide boxcars is not underestimated.

## `fil_cut.py` — cutting large files

```bash
python3 tools/fil_cut.py info obs.fil                                       # header and duration
python3 tools/fil_cut.py cut obs.fil cut.fil --start 300 --duration 60      # 60 s from t = 300 s
python3 tools/fil_cut.py cut obs.fil cand.fil --center 1234.56 --duration 4 # around a candidate
python3 tools/fil_cut.py sample obs.fil outdir/ --n 10 --duration 30        # 10 evenly spaced cuts
```

Standard library only; `tstart` in the header is updated to the start of each cut.

## `make_noise_fil.py` — synthetic noise with a real header

```bash
python3 tools/make_noise_fil.py --like obs.fil --out noise.fil --duration 300 --bandpass-from-data
```

Writes Gaussian noise with the header of an existing file; with `--bandpass-from-data` the mean and σ
of every channel are taken (median, MAD) from 8192 samples of that file. Used as the RFI-free reference
of completeness campaigns.

## `fil_decimate.py` — compact dynamic spectra

```bash
python3 tools/fil_decimate.py obs.fil obs_4ms.npz --factor 250 --start 0 --duration 300
```

Averages the dynamic spectrum in time (here 250 samples) and saves it as a compact `.npz` (float16 values
minus the per-channel median, plus the median, the frequencies and the sampling). Useful to move long
observations to another machine for offline diagnostics.

## `scaling_test.sh` — parallel scaling

```bash
bash tools/scaling_test.sh obs.fil /scratch/scaling 1 2 4 8 16 32
```

Runs the whole pipeline with each number of processes, writes the run time of every step to
`scaling.csv` and checks that every output is identical to the first one (only that one is kept). A first,
untimed run fills the page cache. Use an otherwise idle machine.
