# RFINE

**RFI Filtering for Impulsive and Non-stationary Emission** — automatic RFI excision for single-pulse (FRB)
searches in SIGPROC filterbank data.

RFINE cleans a filterbank *before* a single-pulse search (e.g. Heimdall + FETCH) and writes a
new filterbank with the same header and bit depth, so it can be dropped into an existing search
pipeline without other changes. It targets the interference that dominates millisecond-transient
searches: gain steps, periodic interference, impulsive zero-DM bursts (radars and similar) and noise
that is correlated across the band. Every step is designed to leave dispersed signals untouched.

```{figure} _static/steps_dm0.png
:width: 100%

A synthetic observation (no real data) after each step of the pipeline, at DM 0: a radar-like
train in the lower half of the band and, right after it, a dispersed FRB (DM 300). The radar disappears
at step 3, the band-wide correlated noise at step 4; the FRB track is preserved. See
{doc}`example`.
```

The pipeline has four steps, run in this order by a single command ({doc}`quickstart`):

| Step | Tool | What it removes |
|---|---|---|
| 1 | `rfi_clean.py` | bad channels, gain steps, per-channel bandpass and noise variations, anomalous time-frequency cells |
| 2 | `rfi_periodic.py` | periodic interference (e.g. power-line harmonics), subtracted channel by channel |
| 3 | `rfi_impulses.py` | impulsive zero-DM events (radars, broadband and partial-band bursts) |
| 4 | `rfi_commonmode.py` | noise common to all channels (red, channel-dependent coupling) |

It also provides diagnostic tools (RFI survey, dynamic spectra, candidate viewer) and a complete
framework to measure what the cleaning does to the search: FRB injection, completeness campaigns
and false-candidate statistics.

```{toctree}
:maxdepth: 2
:caption: Getting started

overview
installation
quickstart
example
```

```{toctree}
:maxdepth: 2
:caption: The pipeline

pipeline/index
pipeline/step1
pipeline/step2
pipeline/step3
pipeline/step4
pipeline/outputs
```

```{toctree}
:maxdepth: 2
:caption: Tools and validation

tools
completeness
limitations
```

```{toctree}
:maxdepth: 1
:caption: Reference

api
changelog
```
