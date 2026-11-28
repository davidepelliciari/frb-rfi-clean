# Limitations and known issues

## Wide bursts at low DM

Zero-DM interference and a dispersed burst can be told apart only through the dispersion. When a
burst is wider than a large fraction of its own sweep across the band, it looks the same at DM 0 and at
its true DM.

- **Step 3** protects a burst bright enough to be detected at DM 0 only if its width is at most
  ≈ 0.7 × its sweep, and only above DM ≈ 20. Fainter bursts, not detected at DM 0, are never touched.
- **Step 4** removes ≈ width / sweep of every burst. The loss is negligible for narrow bursts and
  large for bursts wider than their sweep.

The sweep across a band from $f_{lo}$ to $f_{hi}$ (MHz) is

$$
\Delta t \simeq 4.15\ \mathrm{ms}\ \times \mathrm{DM} \times \left[\left(\frac{f_{lo}}{\mathrm{GHz}}\right)^{-2} - \left(\frac{f_{hi}}{\mathrm{GHz}}\right)^{-2}\right],
$$

so narrow bands and high frequencies make the problem worse.

```{figure} _static/dm_width.png
:width: 100%

Expected problem regions in the DM–width plane for two L-band setups (simple model, **to be verified**
with injection campaigns; `docs/source/scripts/dm_width_diagram.py`). Coloured areas: fraction of the
burst removed by step 4 (≈ w / sweep). Hatched area: bursts that step 3 may remove *if they are bright
enough to be detected at DM 0* (w > 0.7 × sweep, or DM < 20). The completeness campaign
({doc}`completeness`) injects bursts in these regions to measure the actual losses.
```

For pulsars with wide pulses and low DM,
step 4 can remove most of the folded signal; for searches of such sources, run steps 1–3 only
(`--steps 1 2 3`) or compare searches with and without step 4.

## Residual correlated noise

A single common mode does not describe all the correlation between channels when different parts of
the band are correlated differently. After step 4 the remaining slow structure can produce candidates
with very large boxcars (tens to hundreds of ms) at low DM; a classifier rejects them, but they cost
processing time. Options under study: subtracting 2–3 components, or limiting the maximum boxcar of the
search.

## Channel mask

- The automatic mask uses the **median over time** of the channel statistics: interference present in
  less than half of the time does not move it. It is handled by cell replacement (step 1) and impulse
  removal (step 3), but channels with persistent intermittent interference may remain unmasked. The
  optional `--mask-pct 90` addresses this.
- The noise criterion compares each channel with its neighbours: a block of interference as wide as half
  of the comparison window hides the channels at its edges. The optional `--mask-passes 3` addresses
  this.
- Persistent constant narrow-band emission (including astronomical lines, e.g. HI at 1420.4 MHz) is
  normalised by step 1 and not masked. This is usually the right behaviour: a constant offset does not
  affect a single-pulse search.

## Fixed parameters

- The number of sub-bands (16) is fixed; for narrow bands it could be tied to the bandwidth.
- The defaults have been tested on L-band setups (tens to a few hundred MHz of bandwidth, sampling of a
  few to tens of µs); data with very different setups should be checked with the survey and an injection
  test.

## Performance

The pipeline runs on CPU at roughly real time for 256 channels at 16 µs; files with 1024 channels at
4 µs (16× the data rate) take several hours per hour of data. Parallelisation is planned.

## Messages in Italian

The command-line tools currently print their messages and write some plot labels in Italian. The
structure of the output files (JSON keys, CSV columns) is stable.
