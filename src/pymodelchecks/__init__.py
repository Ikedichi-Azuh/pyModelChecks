"""pyModelChecks: classic regression diagnostics for Python.

R-style diagnostic plots for statsmodels linear models and GLMs, a table of
flagged observations, residuals against each predictor, and residual
autocorrelation checks (ACF, PACF and variograms) and variance inflation
factors for collinearity. The functions also accept
simulation-based residuals from pyDHARMa.
"""

from .model_plot import (
    ModelDiagnostics,
    VariogramResult,
    autocorr_plot,
    flagged_points,
    model_diagnostics,
    model_plot,
    residual_variogram,
)
from .collinearity import vif
from .predictor_plot import predictor_plot

__all__ = [
    "ModelDiagnostics", "VariogramResult", "autocorr_plot", "flagged_points",
    "model_diagnostics", "model_plot", "predictor_plot", "residual_variogram", "vif",
]
__version__ = "0.1.0"
