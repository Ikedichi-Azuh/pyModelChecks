# Getting started

This page fits one model and checks it in five steps. Install the package
first (see [Installation](install.md)).

## 1. Fit a model

pyModelChecks works on fitted statsmodels models, fitted with formulas or
with arrays.

```python
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import pymodelchecks as mc

rng = np.random.default_rng(1)
df = pd.DataFrame({"x": rng.uniform(0, 10, 200), "z": rng.normal(size=200)})
df["y"] = 1 + 0.5 * df.x + 0.08 * df.x**2 + df.z + rng.normal(size=200)

fit = smf.ols("y ~ x + z", data=df).fit()   # misses the x² term
```

## 2. Look at the diagnostic plots

```python
fig = mc.model_plot(fit)
```

Six panels, as R's `plot(lm)`: residuals vs fitted, normal Q-Q,
scale-location, studentized residuals, leverage and Cook's distance.
Here the curved red line in "Residuals vs fitted" shows a missing term.
Influential observations are red, outliers that are not influential orange.

## 3. Find the observations behind the plots

```python
fig.flagged                 # or mc.flagged_points(fit)
```

A table indexed like your data, with large residuals, high leverage and
influential observations.

## 4. Find the cause

```python
mc.predictor_plot(fit)      # residuals against x and z: a U shape in x
mc.model_tests(fit)         # RESET flags the wrong functional form
```

Fit the model again with the missing term and check again:

```python
fit2 = smf.ols("y ~ x + I(x**2) + z", data=df).fit()
mc.model_plot(fit2)
```

## 5. For GLMs and mixed models: simulated residuals

```python
counts = smf.glm("n ~ x", data=d, family=sm.families.Poisson()).fit()
res = mc.simulate_residuals(counts, seed=1)
mc.simulated_residual_plot(res)
mc.dispersion_test(res)
```

The scaled residuals are uniform if the model is right, whatever the
response distribution. See [Simulation-based diagnostics](user_guide/simulated.md).

## Where next

* [Classical diagnostics](user_guide/classical.md): every classical check, with options.
* [Simulation-based diagnostics](user_guide/simulated.md): tests for dispersion, zero-inflation, outliers and autocorrelation.
* [Examples](examples/index.md): the full tutorial notebook.
* [API reference](api.md): every function and its arguments.
