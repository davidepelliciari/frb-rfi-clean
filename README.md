# RFINE

**RFI Filtering for Impulsive and Non-stationary Emission** — automatic removal of radio-frequency interference
from SIGPROC filterbank data before a single-pulse (FRB) search, with a dispersion veto that protects dispersed
signals.

📖 **Documentation: <https://rfine.readthedocs.io/en/latest/>**

## Installation

```bash
git clone https://github.com/davidepelliciari/rfine.git
cd rfine
pip install -e ".[plots]"        # numpy, scipy, matplotlib; Python >= 3.7
```

The command-line tools can also be run directly from the clone, without installing.

## Usage

Clean a filterbank with the whole pipeline (steps 1–4) in one command:

```bash
python3 tools/rfi_pipeline.py input.fil cleaned/           # output: cleaned/input.fil
```

The output has the same header and bit depth as the input and can be searched as usual (e.g. Heimdall + FETCH).
Diagnostics are written to `cleaned/input.fil.pipeline/`. Useful options: `--tmax 60` (first 60 s only),
`--keep` (keep the intermediate files), `--steps 1 2 3` (run only some steps), `--stepN-args="..."` (options
for a single step), `--nproc 16` (16 processes, same output; set `OMP_NUM_THREADS=1`).

The single steps (`tools/rfi_clean.py`, `rfi_periodic.py`, `rfi_impulses.py`, `rfi_commonmode.py`), the RFI
survey (`tools/rfi_survey.py`), the plotting tools and the completeness-campaign framework (`injection/`) are
described in the documentation.

Tests: `python3 -m pytest -q tests`
