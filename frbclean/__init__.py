"""Compatibility alias: the package was renamed to ``rfine``.

``import frbclean`` and ``from frbclean.clean import ...`` keep working for old scripts, but new code should
import ``rfine``. This alias will be removed in a future version.
"""
import importlib
import sys
import warnings

warnings.warn("the 'frbclean' package has been renamed to 'rfine'; please update your imports",
              DeprecationWarning, stacklevel=2)

_rfine = importlib.import_module("rfine")
for _name in ("sigproc", "clean", "periodic", "impulses", "commonmode", "survey", "survey_plots", "spectrum",
              "minisearch"):
    try:
        sys.modules[f"{__name__}.{_name}"] = importlib.import_module(f"rfine.{_name}")
    except ImportError:  # pragma: no cover
        pass
