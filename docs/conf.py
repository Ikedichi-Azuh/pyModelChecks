"""Sphinx configuration for the pyModelChecks website."""

import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))

import pymodelchecks  # noqa: E402

project = "pyModelChecks"
author = "Ikedichi"
copyright = "2026, Ikedichi"
release = pymodelchecks.__version__
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
    "myst_nb",
]

# the tutorial notebook lives in examples/; copy it in so Sphinx can render it
_nb_src = HERE.parent / "examples" / "pymodelchecks_tutorial.ipynb"
_nb_dst = HERE / "examples" / "tutorial.ipynb"
_nb_dst.parent.mkdir(exist_ok=True)
if _nb_src.exists():
    shutil.copyfile(_nb_src, _nb_dst)

source_suffix = {".rst": "restructuredtext", ".md": "myst-nb", ".ipynb": "myst-nb"}
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "**.ipynb_checkpoints"]
nb_execution_mode = "off"          # the notebook is stored with its outputs
myst_enable_extensions = ["colon_fence", "deflist", "dollarmath", "attrs_inline"]
myst_heading_anchors = 3

autosummary_generate = True
autodoc_default_options = {"members": True, "show-inheritance": False}
autodoc_typehints = "description"
autodoc_member_order = "bysource"
napoleon_numpy_docstring = True
napoleon_google_docstring = False


html_theme = "pydata_sphinx_theme"
html_title = "pyModelChecks"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_show_sourcelink = False
html_theme_options = {
    "github_url": "https://github.com/Ikedichi-Azuh/pyModelChecks",
    "icon_links": [
        {"name": "PyPI", "url": "https://pypi.org/project/pymodelchecks/",
         "icon": "fa-brands fa-python"},
    ],
    "logo": {"text": "pyModelChecks"},
    "navbar_align": "left",
    "navbar_start": ["navbar-logo"],
    "navbar_center": ["navbar-nav"],
    "navbar_end": ["navbar-icon-links"],
    "navbar_persistent": ["search-button"],
    "header_links_before_dropdown": 8,
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "secondary_sidebar_items": ["page-toc"],
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version"],
    "pygments_light_style": "default",
}
html_context = {"default_mode": "light"}
html_sidebars = {"index": [], "install": [], "getting_started": [],
                 "user_guide/simulated": []}


def _fill_version(app, docname, source):
    source[0] = source[0].replace("|PMC_VERSION|", release)


def setup(app):
    app.connect("source-read", _fill_version)
