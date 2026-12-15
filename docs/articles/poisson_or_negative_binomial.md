# Poisson or negative binomial? Reading the simulated residual plot

*15 December 2026*

Count data often vary more than a Poisson model allows. This
*overdispersion* is easy to miss with classical residuals, because the
residuals of a correct Poisson model are not normal either. Simulation-based
residuals make it visible.

## The data

250 counts, simulated from a negative binomial distribution whose mean
grows with a predictor `x`:

```python
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import pymodelchecks as mc

rng = np.random.default_rng(2)
x = rng.uniform(-1, 1, 250)
mu = np.exp(1 + 0.8 * x)
counts = pd.DataFrame({"x": x, "y": rng.poisson(rng.gamma(2, mu / 2))})
```

## A Poisson GLM

```python
pois = smf.glm("y ~ x", counts, family=sm.families.Poisson()).fit()
mc.simulated_residual_plot(mc.simulate_residuals(pois, seed=1))
```

:::{image} ../residuals_poisson.png
:alt: Simulated residuals of the Poisson GLM
:class: pmc-figure
:::

Everything points to overdispersion:

* **QQ plot (left):** the points form an S-shape around the diagonal. Too
  many residuals are near 0 and near 1, because the observed counts are more
  extreme than the Poisson model expects.
* **Tests:** the uniformity (KS), dispersion and outlier tests are all
  significant.
* **Residuals vs predicted (right):** the 0.25 and 0.75 quantile curves are
  pushed outwards, and many observations lie outside all simulations
  (red stars).

## A negative binomial model

```python
nb = smf.negativebinomial("y ~ x", counts).fit(disp=0)
mc.simulated_residual_plot(mc.simulate_residuals(nb, seed=1))
```

:::{image} ../residuals_negbin.png
:alt: Simulated residuals of the negative binomial model
:class: pmc-figure
:::

The points lie on the diagonal, no test is significant, and the quantile
curves follow the dashed lines at 0.25, 0.5 and 0.75. The negative binomial
model describes the data.

## Take-away

If a count model's simulated residuals pile up at 0 and 1 and the
dispersion test is significant, the variance is larger than the model
allows. A negative binomial model, an observation-level random effect, or
a missing predictor are the usual fixes. Check again after each change.

See [Simulation-based diagnostics](../user_guide/simulated.md) for all the
tests, and cite DHARMa when you use this method.
