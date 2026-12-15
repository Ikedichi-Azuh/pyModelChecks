# Installation

pyModelChecks needs Python 3.10 or later. It depends on `numpy`, `scipy`,
`statsmodels`, `matplotlib` and `pandas`, which pip installs for you.

## From PyPI

```bash
pip install pymodelchecks
```

## The latest development version

```bash
pip install git+https://github.com/Ikedichi-Azuh/pyModelChecks.git
```

## Optional packages

The simulation-based residuals also work with models from these packages,
if they are installed:

| Package | For |
|---|---|
| [pyGAM](https://pygam.readthedocs.io) | generalized additive models (`LinearGAM`, `PoissonGAM`, `GammaGAM`, ...) |
| [python-gls](https://pypi.org/project/python-gls/) | GLS with correlation structures, the Python port of `nlme::gls` |

## Check the installation

```python
import pymodelchecks as mc
print(mc.__version__)
```

(using-from-r)=
## Using pyModelChecks from R

You can call pyModelChecks from R Markdown or Quarto through
[reticulate](https://rstudio.github.io/reticulate/) (version 1.41 or later).
Put this in the setup chunk, before the first `python` chunk:

```r
# Ignore any Python chosen elsewhere (RStudio's Global Options, .Renviron,
# an activated venv), which would override py_require()
Sys.unsetenv(c("RETICULATE_PYTHON", "RETICULATE_PYTHON_ENV",
               "RETICULATE_PYTHON_FALLBACK", "VIRTUAL_ENV"))
Sys.setenv(RETICULATE_USE_MANAGED_VENV = "yes")
library(reticulate)
py_require("pymodelchecks")
```

reticulate then builds a Python environment with pyModelChecks and its
dependencies; the first knit takes a minute or two. In the `python` chunks,
`import pymodelchecks as mc` works as usual, and R objects are available as
`r.name`. If knitting fails with `ModuleNotFoundError`, clear the
interpreter under RStudio's **Tools > Global Options > Python**, restart R
and knit again.
