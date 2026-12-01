# Python API

The command-line tools are thin wrappers around the `rfine` package. Each step has a configuration
dataclass and a `run_*` function that reads a filterbank and writes the cleaned one, so the steps can be
called from Python:

```python
from rfine.clean import CleanConfig, run_clean
from rfine.periodic import PeriodicConfig, run_periodic
from rfine.impulses import ImpulseConfig, run_impulses
from rfine.commonmode import CommonModeConfig, run_commonmode

summary = run_clean("in.fil", "step1.fil", CleanConfig(cell_sigma=6.0))
print(summary["masked_channel_ranges"], summary["frac_cells_replaced"])
```

Every `run_*` function returns the same dictionary that is written to the JSON summary.

:::{note}
The docstrings of the package are currently written in Italian; this page gives the signatures (generated
from the code, with the default values) and an English description.
:::

## Configuration and entry points

Each configuration is a dataclass; its fields are the options of the corresponding tool (see the
pages of the steps for their meaning).

```{eval-rst}
.. autoclass:: rfine.clean.CleanConfig
   :class-doc-from: init
   :no-index:

.. autoclass:: rfine.periodic.PeriodicConfig
   :class-doc-from: init
   :no-index:

.. autoclass:: rfine.impulses.ImpulseConfig
   :class-doc-from: init
   :no-index:

.. autoclass:: rfine.commonmode.CommonModeConfig
   :class-doc-from: init
   :no-index:

.. autoclass:: rfine.survey.SurveyConfig
   :class-doc-from: init
   :no-index:
```

| Function | Description |
|---|---|
| `run_clean(path, out, cfg=None, verbose=True, report=None, tmax=None)` | step 1; returns the summary written to `out.clean.json` |
| `run_periodic(path, out, cfg=None, verbose=True, report=None, tmax=None)` | step 2; summary of `out.periodic.json` |
| `run_impulses(path, out, cfg=None, verbose=True, report=None, tmax=None)` | step 3; summary of `out.impulses.json` |
| `run_commonmode(path, out, cfg=None, verbose=True, report=None, tmax=None)` | step 4; summary of `out.commonmode.json` |
| `run_survey(path, outdir, cfg=None, plot=True, verbose=True, tmax=None)` | RFI survey into `outdir` |

`report` overrides the path of the JSON summary; `tmax` limits the processing to the first `tmax` seconds.

## SIGPROC I/O: `rfine.sigproc`

| Object | Description |
|---|---|
| `Filterbank(path)` | reader: header attributes (`nchans`, `nbits`, `tsamp`, `fch1`, `foff`, `nsamp`, `duration`, `freqs`, `items`, ...) and `read(start, n)`, which returns `n` spectra from sample `start` as a `(n, nchans)` array, unpacking 1/2/4-bit data |
| `read_header(path)` | header items and header length |
| `write_header(items)` | bytes of a SIGPROC header from a list of `(key, value)` items |
| `pack_bits(values, nbits)` / `unpack_bits(raw, nbits)` | packing of 1/2/4-bit data |

## Simplified single-pulse search: `rfine.minisearch`

`run(path, dm_min=25, dm_max=700, thresh=8.0, max_width=1024, tol=1.25, tmax=None)` returns the raw
detections and the clustered candidates (dictionaries with time `t`, `dm`, `snr`, width). It performs
incoherent dedispersion with integer shifts, a running baseline, normalisation by the measured noise and
power-of-two boxcars. It is used in the tests and for quick comparisons; it does not replace a real
search pipeline.
