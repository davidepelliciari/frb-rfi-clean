# Sphinx configuration for the frb-rfi-clean documentation.
import os
import sys

sys.path.insert(0, os.path.abspath("../.."))

project = "frb-rfi-clean"
author = "Davide Pelliciari"
copyright = "2026, Davide Pelliciari"
release = "0.1"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
]
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
myst_heading_anchors = 3
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
exclude_patterns = ["_build", "scripts"]

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_title = "frb-rfi-clean"
html_theme_options = {"navigation_depth": 3, "collapse_navigation": False}

autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "undoc-members": False}
