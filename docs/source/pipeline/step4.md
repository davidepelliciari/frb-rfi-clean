# Step 4 — common-mode noise

```bash
python3 tools/rfi_commonmode.py step3.fil step4.fil                 # coupling estimated per channel
python3 tools/rfi_commonmode.py step3.fil step4.fil --mode zerodm   # classic zero-DM filter (g = 1)
```

Noise that is common to all channels — from the receiver chain, the digitiser, or broadband
interference — does not average down when channels are summed. In a dedispersed series it can make the
noise several times larger than the radiometer expectation, mostly on long time scales ("red" noise),
and it reduces the S/N of every burst. Step 4 estimates the common mode and how strongly each channel
couples to it, and subtracts it.

## Model

For every active channel $c$, on the normalised data $z_c = (x_c - \mu_c(t)) / \sigma_c$:

$$
z_c(t) = g_c\, m(t) + n_c(t),
$$

where $m(t)$ is the mean of $z$ over all active channels (the common mode) and $g_c$ is the coupling of
the channel. The output is $x_c - \sigma_c\, g_c\, m(t)$.

- **Coupling.** In each block (4 s, `--block`) $g_c$ is estimated by regressing $z_c$ on $m$ at 1 ms
  resolution (`--fit-res`), where the common mode dominates over white noise. $m$ is computed **without
  the channel itself** (leave-one-out), to avoid a bias towards 1 when the common mode is weak. Gains
  are limited to [−1, 3].
- **Level.** $\mu_c(t)$ is the **mean** of the channel in the block, interpolated linearly between the
  centres of neighbouring blocks. With the mean, the common mode has zero mean, so the subtraction
  introduces no offset; with the interpolation the level is continuous, so there are no steps between
  blocks. (With integer data or positive interference, mean and median differ: a median-based level
  would be subtracted as a step different for each block and channel, visible as stripes in a dynamic
  spectrum.)
- Variations of the common mode slower than a few blocks remain in $\mu_c(t)$ and in the data (the
  search removes its own baseline); faster ones are subtracted.
- `--mode zerodm` sets $g_c = 1$ for all channels (the zero-DM filter of Eatough et al. 2009).

Masked (constant) channels are unchanged. Integer outputs use stochastic rounding.

## Order and cost for bursts

Step 4 must run **after** step 3: it needs normalised and masked channels (step 1), and it removes the
zero-DM series on which steps 2 and 3 operate. Partial-band impulses must also be removed first: a mean
subtraction would turn them into negative imprints in the other channels.

A burst loses approximately the fraction **width / sweep** of its signal, because at any instant it
occupies only that fraction of the channels, which enters the mean. The loss is negligible for narrow
bursts at high DM and large for wide bursts at low DM, which look like the common mode itself.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--mode {regress,zerodm}` | regress | per-channel coupling, or g = 1 |
| `--block S` | 4.0 | block duration [s] |
| `--fit-res S` | 0.001 | resolution of the gain fit [s] |
| `--no-dither` | off | deterministic rounding (not recommended) |

## Outputs

- `OUT.commonmode.json` and `.npz`, per block: the noise of the full-band zero-DM series (averaged over
  `fit_res`) divided by the value expected for independent channels, before and after (≈ 0 after, by
  construction); the same for the difference between the upper and lower half of the band, which the
  subtraction does not cancel and therefore measures the correlation left (1 = none); the gains $g_c$.

## Validated behaviour

`tests/test_commonmode.py`, synthetic data with red common-mode noise and a zero-DM noise excess of 6:
1 ms bursts at DM 30–700 go from S/N 2–6 to 10.4–12.4 (11–12.7 without common mode); 4 ms bursts are
recovered from DM 100; 16 ms bursts at DM ≤ 100 remain reduced (4.5–9 instead of 28–30) but are much
better than without step 4 (0.3–1.6). On white noise the S/N is unchanged, and no steps are introduced
between blocks.

:::{note}
A single common mode may not describe all the correlation: if the upper and lower parts of the band
are correlated differently, a residual remains (see the "split excess" diagnostic). Slow residuals can
produce candidates at very large boxcar widths; a classifier such as FETCH rejects them, but they cost
processing time. Subtracting more than one component is a possible extension.
:::
