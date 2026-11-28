# The pipeline

The four steps share a few conventions.

**Input and output.** Every step reads a SIGPROC filterbank and writes one with the same header and
bit depth (1, 2, 4, 8 or 32 bits). Steps 2–4 preserve the scaling produced by step 1; step 1 rescales
integer data to a fixed mean and standard deviation (8 bits: 128 and 8).

**Masked channels.** Step 1 sets masked channels to a constant (the output mean). Later steps detect
constant channels and leave them untouched; they are excluded from every statistic.

**Robust statistics.** Noise levels are estimated with the median absolute deviation (MAD, scaled by
1.4826) or with clipped estimators, so that interference does not bias the thresholds.

**Dispersion veto.** Steps 1 and 3 replace data only after checking that the signal is not better
explained by a dispersed source. The check dedisperses the sub-band series around the event over a
grid of DMs and protects the event when the best S/N at DM ≥ 15 exceeds the best S/N at low DM by a
set ratio. Step 2 applies the same idea to periodic signals (a pulsar has a dispersion delay between
sub-bands; terrestrial periodic interference does not).

**Integer outputs.** When data are modified by a fractional amount (steps 2 and 4), integer outputs
use stochastic rounding (*dithering*), so that the correction is preserved on average even when it is
smaller than one count.

**Diagnostics.** Every tool writes `OUTPUT.<step>.json` (and often `.npz`, `.csv`, `.png`) next to
its output. {doc}`outputs` lists them.

| Step | Typical run time (256 channels, 16 µs, 8 bit) |
|---|---|
| 1 | ~1–2 s per second of data (three reads of the file) |
| 2 | ~0.6 s per second of data |
| 3 | ~2 s per second of data |
| 4 | ~1 s per second of data |

Run times scale roughly with the data rate (channels / sampling time).
