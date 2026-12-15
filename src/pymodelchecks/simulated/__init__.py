"""Simulation-based (quantile) residuals for regression models.

The method follows the R package DHARMa (Hartig, F., DHARMa: Residual
Diagnostics for Hierarchical (Multi-Level / Mixed) Regression Models,
https://CRAN.R-project.org/package=DHARMa), version 0.5.1: simulate new data
from a fitted model, turn each observation into a scaled residual between 0
and 1, and check the residuals with plots and tests. This is an independent
implementation, not the DHARMa package itself, so results may differ from R.

All functions use :func:`simulate_residuals` as the backend.
"""

from ._core import SimulatedResiduals, create_simulated_residuals, recalculate_residuals
from .data import example_data
from .diagnostics import (
    SimulationTestResult,
    categorical_test,
    dispersion_test,
    generic_test,
    outlier_test,
    phylogenetic_autocorrelation_test,
    quantile_test,
    residual_tests,
    spatial_autocorrelation_test,
    temporal_autocorrelation_test,
    uniformity_test,
    zero_inflation_test,
)
from .plotting import (
    simulated_residual_hist,
    simulated_residual_plot,
    simulated_residual_vs_plot,
    spatial_residual_plot,
    temporal_residual_plot,
    uniform_qq_plot,
)
from .simulate import SimulationOutput, register_simulator, simulate_residuals

__all__ = [
    "SimulatedResiduals", "SimulationOutput", "SimulationTestResult",
    "categorical_test", "create_simulated_residuals", "dispersion_test",
    "example_data", "generic_test", "outlier_test",
    "phylogenetic_autocorrelation_test", "quantile_test",
    "recalculate_residuals", "register_simulator", "residual_tests",
    "simulate_residuals", "simulated_residual_hist", "simulated_residual_plot",
    "simulated_residual_vs_plot", "spatial_autocorrelation_test",
    "spatial_residual_plot", "temporal_autocorrelation_test",
    "temporal_residual_plot", "uniform_qq_plot", "uniformity_test",
    "zero_inflation_test",
]
