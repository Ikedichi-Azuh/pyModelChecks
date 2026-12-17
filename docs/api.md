# API reference

All functions are available from the top-level package:

```python
import pymodelchecks as mc
```

## Classical diagnostics

### Diagnostic plots

```{eval-rst}
.. currentmodule:: pymodelchecks

.. autosummary::
   :toctree: generated
   :nosignatures:

   model_plot
   model_diagnostics
   flagged_points
   predictor_plot
   ModelDiagnostics
```

### Autocorrelation

```{eval-rst}
.. currentmodule:: pymodelchecks

.. autosummary::
   :toctree: generated
   :nosignatures:

   autocorr_plot
   residual_variogram
   VariogramResult
   residual_correlogram
   CorrelogramResult
```

### Influence and the shape of each effect

```{eval-rst}
.. currentmodule:: pymodelchecks

.. autosummary::
   :toctree: generated
   :nosignatures:

   influence_measures
   influence_thresholds
   influence_plot
   dfbetas_plot
   partial_residual_plot
   added_variable_plot
```

### Comparing models

```{eval-rst}
.. currentmodule:: pymodelchecks

.. autosummary::
   :toctree: generated
   :nosignatures:

   compare_performance
   model_performance
   psis_loo
   waic
```

### Collinearity

```{eval-rst}
.. currentmodule:: pymodelchecks

.. autosummary::
   :toctree: generated
   :nosignatures:

   vif
   condition_indices
```

### Formal tests and binary models

```{eval-rst}
.. currentmodule:: pymodelchecks

.. autosummary::
   :toctree: generated
   :nosignatures:

   model_tests
   durbin_watson_test
   numerical_checks
   binary_diagnostics
   BinaryDiagnostics
```

## Simulation-based diagnostics

### Residuals

```{eval-rst}
.. currentmodule:: pymodelchecks

.. autosummary::
   :toctree: generated
   :nosignatures:

   simulate_residuals
   create_simulated_residuals
   recalculate_residuals
   register_simulator
   example_data
   SimulatedResiduals
   SimulationOutput
   SimulationTestResult
```

### Tests

```{eval-rst}
.. currentmodule:: pymodelchecks

.. autosummary::
   :toctree: generated
   :nosignatures:

   uniformity_test
   dispersion_test
   zero_inflation_test
   outlier_test
   quantile_test
   categorical_test
   temporal_autocorrelation_test
   spatial_autocorrelation_test
   phylogenetic_autocorrelation_test
   generic_test
   residual_tests
```

### Plots

```{eval-rst}
.. currentmodule:: pymodelchecks

.. autosummary::
   :toctree: generated
   :nosignatures:

   simulated_residual_plot
   uniform_qq_plot
   simulated_residual_vs_plot
   simulated_residual_hist
   temporal_residual_plot
   spatial_residual_plot
```
