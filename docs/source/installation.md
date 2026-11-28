# Installation

## Requirements

- Python ≥ 3.7 (the code is checked for 3.7 compatibility)
- `numpy`, `scipy`
- `matplotlib` for plots (`rfi_survey.py`, `plot_dynspec.py`, `plot_cand.py`, diagnostics)
- `pytest` to run the tests

No compiled extensions are required. `tools/fil_cut.py` uses only the Python standard library and can
be copied to any machine on its own.

## Getting the code

```bash
git clone https://github.com/davidepelliciari/frb-rfi-clean.git
cd frb-rfi-clean
```

The command-line tools in `tools/` and `injection/` can be run directly from the clone; they add the
repository to the Python path themselves:

```bash
python3 tools/rfi_pipeline.py --help
```

Optionally, install the `frbclean` package (the library used by the tools):

```bash
pip install -e .            # library only
pip install -e ".[plots]"   # with matplotlib
```

## Running the tests

```bash
python3 -m pytest -q tests
```

The test suite builds synthetic filterbanks (gain steps, impulsive channels, radar-like trains,
periodic interference, common-mode noise, injected FRBs) and checks, among other things, that
interference is removed, that injected bursts keep their S/N, and that clean noise passes through
unchanged. It takes a few minutes on a laptop.

## Building this documentation

```bash
pip install -r docs/requirements.txt
sphinx-build -b html docs/source docs/_build/html
```

The figures are produced from a synthetic observation by `docs/source/scripts/make_figures.py`.
