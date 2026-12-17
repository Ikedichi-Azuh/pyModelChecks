"""pyModelChecks: regression diagnostics for Python, classic and simulation-based.

R-style diagnostic plots for statsmodels linear models and GLMs, a table of
flagged observations, residuals against each predictor, and residual
autocorrelation checks (ACF, PACF, variograms and correlograms), formal
tests of the model assumptions, influence measures, partial-residual and added-variable plots,
collinearity checks and diagnostics for binary models, plus
simulation-based (quantile) residuals following the method of the R package
DHARMa (:mod:`pymodelchecks.simulated`).
"""

from .model_plot import (
    ModelDiagnostics,
    CorrelogramResult,
    VariogramResult,
    autocorr_plot,
    flagged_points,
    model_diagnostics,
    model_plot,
    residual_correlogram,
    residual_variogram,
)
from .binary import BinaryDiagnostics, binary_diagnostics
from .collinearity import condition_indices, vif
from .influence import dfbetas_plot, influence_measures, influence_plot, influence_thresholds
from .model_tests import durbin_watson_test, model_tests, numerical_checks
from .partial_plots import added_variable_plot, partial_residual_plot
from .predictor_plot import predictor_plot
from .compare import compare_performance, model_performance, psis_loo, waic
from . import simulated
from .simulated import *  # noqa: F401,F403
from .simulated import __all__ as _simulated_all

__all__ = [
    "BinaryDiagnostics", "CorrelogramResult", "ModelDiagnostics", "VariogramResult", "added_variable_plot",
    "autocorr_plot", "binary_diagnostics", "compare_performance", "condition_indices", "durbin_watson_test",
    "dfbetas_plot", "flagged_points", "influence_measures", "influence_plot", "influence_thresholds", "model_diagnostics",
    "model_performance", "model_plot", "model_tests", "psis_loo", "numerical_checks", "partial_residual_plot",
    "predictor_plot", "residual_correlogram", "residual_variogram", "vif", "waic", "simulated",
] + list(_simulated_all)
__version__ = "0.2.1.dev0"
