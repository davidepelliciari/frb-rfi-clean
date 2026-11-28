# Step 2 — periodic interference

```bash
python3 tools/rfi_periodic.py step1.fil step2.fil              # automatic search
python3 tools/rfi_periodic.py step1.fil step2.fil --freq 50    # only the given fundamentals
```

Periodic interference (power-line harmonics, switching electronics, pulsed transmitters) is
continuous: each cycle is weak, far below the threshold of a single event, but the sum over many
cycles is strong. It shows up as narrow lines in the power spectrum of the zero-DM series. Step 2
finds the harmonic families automatically and subtracts their average waveform, channel by channel.

## 1. Analysis

- The zero-DM series of the full band is built at **native resolution**, and its power spectrum
  (Welch, Hann window, segments of ~4 s) is computed up to the native Nyquist frequency, so there is no
  aliasing.
- **Lines** are local maxima of spectrum / continuum (running median over 2 Hz) above 8
  (`--line-thresh`).
- **Families.** For each candidate fundamental $f_0$ (a line divided by an integer) the weights
  $\log_{10}$(ratio) of the lines falling on a harmonic $n f_0$ are summed, minus the contribution
  expected by chance. The $f_0$ with the largest excess is chosen, its lines are removed, and the
  procedure is repeated (up to 8 families). When two families share a sub-multiple (e.g. 50 Hz and
  166.67 Hz → 16.667 Hz), the common one is preferred because it explains more lines. Fundamentals below
  5 Hz (`--fmin`) are not considered.
- **Frequency refinement.** The series is folded in segments; the drift of the folded profile in time
  is measured by circular correlation and $f_0$ is corrected (precision ≈ tsamp / (P × duration)).

## 2. Dispersion test

The four quarters of the band are folded separately and the delay between their profiles is
measured. A family whose delays are compatible with DM ≥ 2 (`--protect-dm`) is a dispersed periodic
source — a pulsar — and is **not** subtracted. Families for which the test is inconclusive are also
kept (prudence) and reported.

## 3. Subtraction

For every channel and segment (at least 10 s and 200 periods, `--segment`) the clipped mean profile at
native resolution (one phase bin per sample) is subtracted according to phase. Subtracting the mean
per phase removes the power at all harmonics $n f_0$ up to Nyquist without creating new lines.
A burst contributes to the profile only ≈ 1/(number of periods) of its amplitude, and its bright samples
are excluded by the clipping. Families with a period shorter than 8 samples are not subtracted.

## 4. Verification

The spectrum of the output is computed; if subtractable families remain, the procedure is repeated
(`--iterations`, default 2). On data without periodic interference the output is identical to the
input.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--freq F` | automatic | manual fundamental [Hz] (repeatable) |
| `--line-thresh X` | 8 | spectrum/continuum threshold for lines |
| `--fmin F` | 5 | lowest fundamental [Hz] |
| `--max-families N` | 8 | maximum number of families |
| `--iterations N` | 2 | analysis–subtraction iterations |
| `--no-protect` | off | disable the dispersion test |
| `--protect-dm DM` | 2 | minimum DM for protecting a family |
| `--segment S` | 10 | minimum segment duration for the subtraction [s] |

## Outputs

- `OUT.periodic.json`: lines before and after, families (fundamental, number of lines, power fraction,
  refinement, dispersion test, decision), iterations.
- `OUT.periodic_spectrum.png` and `.npz`: spectrum before and after.

## Validated behaviour

`tests/test_periodic.py`: with 50 Hz interference and a 166.67 Hz pulse train, the common fundamental
16.667 Hz is found; a synthetic pulsar (DM 40) is recognised and left intact; injected FRBs keep ≥ 95%
of the S/N they have in the file without interference; without periodicities the output equals the
input.

:::{tip}
`rfi_survey.py --spectrum` computes the same zero-DM spectrum and lists the lines, and
`tools/compare_spectra.py` compares two spectra (e.g. before and after step 2). See {doc}`../tools`.
:::

:::{note}
Periodic interference also affects period searches: a harmonic of an interference family can fall
close to the period of a pulsar being folded and produce a spurious peak in the period search. Step 2
removes such families before any folding or search.
:::
