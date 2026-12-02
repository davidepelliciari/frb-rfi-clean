# Measuring the effect on the search: injections and completeness

Cleaning can help a search (fewer false candidates, lower noise) and can also hurt it (signal
removed together with the interference). The repository includes the tools to measure both, with
the real search pipeline, by injecting synthetic FRBs.

## The injector: `inject_frb.py`

```bash
python3 injection/inject_frb.py --fil obs.fil --params bursts.params --out injected.fil --seed 1
```

`bursts.params` has one burst per line: `ToA[s] S/N width_FWHM[s] DM` (optional extra columns for
partial-band bursts and a spectral index). The injector:

- adds all bursts in a single streaming pass;
- models a Gaussian profile, intra-channel dispersion smearing and the ToA at the highest channel;
- defines the S/N as the best boxcar S/N after dedispersion with integer shifts, the same way a
  single-pulse search does;
- estimates the noise of each channel with the MAD (robust to interference) and scales the amplitude
  with the channel noise, so the burst follows the bandpass like a real one;
- uses stochastic rounding for integer data, so that bursts weaker than one count per channel are
  preserved on average, and clips (and counts) saturated samples;
- writes a truth catalogue `OUT.truth.csv`.

`--snr-calib SLOPE,OFFSET` interprets the requested S/N as the S/N measured by the search, using a
calibration measured on synthetic noise (see below).

## Planning a campaign: `completeness_plan.py`

```bash
python3 injection/completeness_plan.py --fil obs.fil --outdir camp --seed 1
```

Five scans, mixed at random in time with at least 2 s between bursts, distributed over as many
*realisations* (injected copies of the file) as needed:

| Scan | Varies | Fixed | Values |
|---|---|---|---|
| A | S/N | w = 1 ms, DM 250 | 5, 6, 7, 8, 9, 10, 12, 15, 20, 30 |
| B | width at fixed **fluence** | fluence such that the 32 ms burst has S/N 7, DM 250 | 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32 ms |
| C | width at fixed S/N | S/N 20, DM 250 | as B |
| D | DM | w = 1 ms, S/N 20 | 30, 50, 75, 100, 150, 250, 400, 550, 700 |
| E | DM × width | S/N 20 | DM 30, 50, 100 × 2, 4, 8, 16 ms |

In scan B the fluence is expressed as S/N$_{1\,\rm ms}$, the S/N the burst would have if it were 1 ms
wide at the same DM: the amplitude per channel is fixed and the expected S/N follows the width, as for
a real burst. By default the fluence is chosen so that the widest burst (32 ms) has S/N 7
(`--fluence-snr-min`), i.e. S/N$_{1\,\rm ms}$ ≈ 40 for millisecond sampling; `--fluence-snr-1ms`
sets S/N$_{1\,\rm ms}$ directly. Scan C, at fixed S/N, separates losses due to the cleaning from those due to the burst
being faint. With 40 bursts per point (`--per-point`) the full plan has 1960 bursts.

Products: `plan.csv` (one burst per row), `real_XX.params` (one per realisation), `campaign.json`.

## Running a realisation: `run_realization.sh`

```bash
STEPS="orig iqrm step1 step2 step3 step4" \
    bash injection/run_realization.sh obs.fil camp/real_01.params /work/camp_r01 1
```

For one realisation: injection into the **original** file, then the search on the injected file, then
optional comparison searches, then steps 1 → 4 with a search after each. Files are deleted as soon as
they are no longer needed (at most two at a time; `KEEP=1` keeps them).

| Variable | Meaning |
|---|---|
| `STEPS` | searches to run: `orig`, `presto`, `iqrm`, `step1` … `step4` (default `orig step1 step2 step3 step4`). Without `stepN` the script stops after the searches on the injected file. |
| `FINDER` | search command without `--proc_path` (default: the production Heimdall + FETCH search) |
| `CODE` | path of `rfine` (default: the clone containing the script) |
| `KEEP` | `1` to keep all intermediate filterbanks |

Further comparison searches: `iqrmr` (IQRM in the configuration recommended by its authors: 1-s blocks, threshold 3,
radius 10% of the channels), `rficlean` (RFIClean, Maan et al. 2021; options in `RFICLEAN_ARGS`) and `zerodm` (the
classic zero-DM filter, Eatough et al. 2009). The comparison searches run on the injected file before any cleaning: `presto` with `rfifind`
(only channels are excluded in the search; the masked time intervals are not applied) and `iqrm` with
IQRM channel replacement.

:::{note}
The search wrapper selects input files by name (`*_processed.fil`, at least 1 MB, in a sub-directory of
`--proc_path`); the script names every file accordingly and stops if a search produces no candidate
file.
:::

## Matching and report: `recover.py`

```bash
python3 injection/recover.py match --plan camp/plan.csv --realization 1 \
    --step orig R/orig --step step1 R/step1 --step step4 R/step4 --out camp/matched_r01.csv
python3 injection/recover.py report --matched 'camp/matched_r*.csv' --out camp/report
```

**`match`** associates candidates and bursts for each step (time within 20 ms + 2 × width, DM within
max(0.2 DM, 10)) and writes one row per burst and step (detected, measured S/N, DM, width, FETCH
probability, and the S/N found below threshold in the full candidate list). It also writes
`MATCHED_false.csv`: for every searched file, the candidates selected by the search that match no
burst — **false candidates** — split into *near* (within 0.5 s + sweep of an injected burst: spurious or
double detections) and *far*, with the counts classified by FETCH ≥ 0.5 and ≥ 0.7.

**`report`** produces for every scan and step: completeness with 68% Wilson intervals, the median
ratio measured S/N / expected S/N, the fraction classified by FETCH, plots per scan
(`scan_A.png`, …), and the false-candidate table.

## The RFI-free reference

```bash
python3 tools/make_noise_fil.py --like obs.fil --out noise.fil --duration 300 --bandpass-from-data
STEPS=orig bash injection/run_realization.sh noise.fil camp/real_01.params /work/rnoise 1
```

The same bursts injected into synthetic noise with the same header and bandpass give the **ideal
completeness** of the search and the **calibration** between the injector's S/N and the S/N measured by
the search. Running the full pipeline on this file (default `STEPS`) checks that the cleaning costs
nothing when there is nothing to clean.

## Reading the results

- **Completeness vs S/N** (scan A) shows the effective detection threshold: compare it with the
  RFI-free reference.
- **Measured / expected S/N** shows the sensitivity loss independently of the threshold; it includes
  correlated noise left in the data.
- **Scans B, C, E** show the cost of the cleaning for wide bursts at low DM (steps 3 and 4).
- **False candidates per file** show what the cleaning saves in classification and inspection.
- Comparing `orig`, `presto`, `iqrm` and the steps shows what each method adds.
