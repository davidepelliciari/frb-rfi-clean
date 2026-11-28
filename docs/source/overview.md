# Overview

## The problem

A single-pulse search dedisperses the data over a grid of dispersion measures (DM) and looks for
peaks in the dedispersed time series. Radio-frequency interference (RFI) affects such a search in three
ways:

- **False candidates.** Strong impulsive interference is visible at all DMs, especially at low DM, and
  produces large numbers of candidates that must be classified (e.g. by FETCH) or inspected.
- **Lost sensitivity.** Interference raises the noise of the dedispersed series and masks real bursts.
  Noise that is correlated between channels is particularly harmful: it does not average down when
  channels are summed, so the effective noise of a dedispersed series can be several times the
  radiometer expectation.
- **Lost bursts.** A burst arriving during, or close to, a strong interference event may be removed or
  confused with it.

Standard tools mostly act on **channels** (masking frequency channels with persistent interference,
e.g. `rfifind`, IQRM). This is necessary but not sufficient for millisecond transients: much of the
harmful interference is short in time and broad in frequency.

## Design principles

1. **Do not touch dispersed signals.** Every step that removes or replaces data checks first whether
   the signal could be dispersed (a *dispersion veto*). Signals that are stronger at DM ≥ 15 than at
   DM 0 are protected.
2. **Same format in and out.** The output has the same header and bit depth as the input and can be
   searched with the same tools. For integer data the output is rescaled to a fixed mean and standard
   deviation (for 8-bit data: mean 128, σ = 8, i.e. a ±16σ dynamic range).
3. **General by construction.** Parameters derived from the header (band, sampling time, number of
   channels); thresholds relative to robust noise estimates; no observatory-specific values.
4. **Streaming.** All tools process the file in blocks; memory use does not depend on file size.
5. **Measurable.** Every step writes a JSON summary and diagnostic files, and the repository includes
   a framework to measure completeness and false-candidate rates after each step
   ({doc}`completeness`).

## How the steps fit together

```text
 input.fil
    │
    ▼
 step 1  rfi_clean.py        channel mask, gain steps, per-channel normalisation, bad cells
    │                        (dispersion veto before replacing multi-channel events)
    ▼
 step 2  rfi_periodic.py     periodic families found in the zero-DM spectrum, subtracted per channel
    │                        (families with a dispersed signature, e.g. pulsars, are kept)
    ▼
 step 3  rfi_impulses.py     zero-DM impulses in the full band and 16 sub-bands, replaced with noise
    │                        (dispersion veto per event)
    ▼
 step 4  rfi_commonmode.py   common-mode noise: per-channel coupling estimated and subtracted
    │
    ▼
 output.fil  ──►  single-pulse search (e.g. Heimdall + FETCH)
```

The order matters. Step 1 provides normalised channels and a mask for all later steps. Step 2 runs
before step 3 because strong periodic signals inflate the noise of the zero-DM series on which step 3
sets its thresholds. Step 4 runs last: it needs normalised, masked channels, and it removes the
zero-DM series on which steps 2 and 3 operate.

## What it does not do

- It does not replace a channel mask for persistent narrow-band interference; step 1 provides one,
  and external masks can be passed in.
- It cannot separate a wide burst from zero-DM interference when the burst is wider than a large
  fraction of its own dispersion sweep: see {doc}`limitations`.
