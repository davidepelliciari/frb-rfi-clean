# Quick start

## Clean a file with one command

```bash
python3 tools/rfi_pipeline.py /data/obs/x_processed.fil /data/clean/obs/
```

This runs steps 1 → 2 → 3 → 4 and writes:

- `/data/clean/obs/x_processed.fil` — the cleaned filterbank (same header and bit depth as the input);
- `/data/clean/obs/x_processed.fil.pipeline/` — diagnostics:
  - `pipeline.json`: command, code version, run time and main numbers of each step;
  - `stepN.log`: screen output of each step;
  - `stepN.<...>`: the summary and diagnostic files of each step (`.json`, `.npz`, `.csv`, `.png`).

If the second argument ends with `/` (or is an existing directory), the output keeps the input name.

Intermediate files are as large as the input. Without `--keep`, at most two exist at any time and they
are deleted as soon as they are no longer needed. The command stops at the first step that fails and
tells you which log to read.

## Useful options

```bash
# try on the first 60 s
python3 tools/rfi_pipeline.py in.fil out.fil --tmax 60

# keep the intermediate files (e.g. to compare the steps)
python3 tools/rfi_pipeline.py in.fil out.fil --keep

# run only some steps
python3 tools/rfi_pipeline.py in.fil out.fil --steps 1 3

# use 16 processes (same output as with one)
OMP_NUM_THREADS=1 python3 tools/rfi_pipeline.py in.fil out.fil --nproc 16

# pass options to a single step (note the "=": the value starts with a dash)
python3 tools/rfi_pipeline.py in.fil out.fil --step1-args="--mask-chans 110,121-127" \
                                             --step3-args="--thresholds 10 8 6"
```

| Option | Meaning |
|---|---|
| `--steps N [N ...]` | steps to run, in the order 1–4 (default: all) |
| `--stepN-args="..."` | options passed unchanged to the tool of step N |
| `--keep` | keep the intermediate files (moved into `OUTPUT.pipeline/`) |
| `--tmpdir DIR` | directory for intermediate files (default `OUTPUT.pipeline/tmp`) |
| `--tmax T` | process only the first T seconds |
| `--force` | overwrite an existing output |
| `--nproc N` | number of processes for every step (default 1) |

The result is byte-identical to running the four tools by hand, one after the other.

## Parallel execution

Every step processes the file in independent blocks of a few seconds. With `--nproc N` (in
`rfi_pipeline.py` and in each tool) the blocks are processed by N processes, which read their part of the
input and write their part of the output directly; the global quantities (statistics, channel mask,
periodic families) are computed first, also in parallel where possible. The random numbers used to replace
data and for the dithering depend only on the seed, the step and the block, so **the output is identical
for any number of processes**.

Set `OMP_NUM_THREADS=1` (and `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) so that each process uses one
thread. Memory grows with N (about two blocks per process in flight, a few hundred MB per process for
typical L-band files). The speed-up is limited by the disk when many processes read and write at the same
time.

## Running the steps by hand

```bash
python3 tools/rfi_clean.py      input.fil  step1.fil
python3 tools/rfi_periodic.py   step1.fil  step2.fil
python3 tools/rfi_impulses.py   step2.fil  step3.fil
python3 tools/rfi_commonmode.py step3.fil  step4.fil
```

Each tool writes its diagnostics next to its output (`step1.fil.clean.json`, `step2.fil.periodic.json`,
…). See {doc}`pipeline/outputs`.

## Using the output in a search

The cleaned file is searched exactly like the original. A few practical notes:

- Search pipelines often select input files by name (for example `*_processed.fil`): keep the same
  naming for the cleaned file. `rfi_pipeline.py` warns if the output name does not end with
  `_processed.fil`.
- For 8-bit data the output has mean 128 and σ = 8: S/N values are unaffected, but fluxes computed from
  raw counts must account for the rescaling.
- Masked channels are constant in the output (set to the output mean). They carry no noise and do
  not need to be excluded again.

## Looking at the result

```bash
# dynamic spectra of two files, one above the other, same time axis
python3 tools/plot_dynspec.py in.fil out.fil --labels original cleaned \
        --start 100 --window 500 --dm 0 --tres 1 --nchan 64 -o compare.png

# RFI survey before and after
python3 tools/rfi_survey.py in.fil  --out survey_in/
python3 tools/rfi_survey.py out.fil --out survey_out/
```

See {doc}`tools`.
