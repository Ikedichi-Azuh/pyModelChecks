# Simulation-based diagnostics

For GLMs, mixed models, GAMs and models with correlated errors, classical
residuals are hard to read: even a correct Poisson or logistic model shows
patterns. Simulation-based residuals avoid this.

1. Simulate many new data sets from the fitted model (250 by default).
2. For each observation, find where the observed value falls among its
   simulated values.
3. That position, between 0 and 1, is the **scaled residual**.

If the model is correct, the scaled residuals are uniform between 0 and 1,
whatever the response distribution. Deviations from uniformity point to the
problem: residuals piling up at 0 and 1 mean overdispersion, a trend against
a predictor means a missing effect, and so on.

The method is that of the R package DHARMa; see
[Based on DHARMa](#based-on-dharma).

## Quick start

```python
import statsmodels.api as sm
import statsmodels.formula.api as smf
import pymodelchecks as mc

fit = smf.glm("count ~ x", data=df, family=sm.families.Poisson()).fit()

res = mc.simulate_residuals(fit, n_sim=250, seed=1)
mc.simulated_residual_plot(res)     # QQ plot + residuals vs predicted
mc.dispersion_test(res)
mc.zero_inflation_test(res)
mc.outlier_test(res)
```

:::{image} ../simulated_residual_plot.png
:alt: Simulated residual diagnostics of an overdispersed Poisson model
:class: pmc-figure
:::

Left: the QQ plot of the scaled residuals against the uniform distribution,
with the uniformity (Kolmogorov-Smirnov), dispersion and outlier tests.
Right: residuals against the rank-transformed predictions, with the 0.25,
0.5 and 0.75 quantile curves, red where they deviate. This Poisson model is
overdispersed: the residuals pile up at 0 and 1.

## Supported models

statsmodels GLM, GLMGam, OLS/WLS, GLS, GLSAR, BetaModel, count and binary
models (Poisson, NegativeBinomial(P), Logit, Probit), zero-inflated models,
MixedLM and Bayesian mixed GLMs; pyGAM models; python-gls `GLS`.

Mixed models are simulated conditionally on the fitted random effects by
default; `conditional=False` simulates new random effects. For models with
correlated errors (GLS, GLSAR, python-gls), the residuals are rotated with
the fitted covariance so that they are independent if the model is right.

For any other model, simulate the response yourself, for example posterior
predictive draws from PyMC, Stan or NumPyro, and pass the (n, n_sim) array
to `create_simulated_residuals()`:

```python
res = mc.create_simulated_residuals(sims, observed, fitted, integer_response=True)
```

## Tests and plots

| Function | What it checks |
|---|---|
| `uniformity_test()` | overall distribution (Kolmogorov-Smirnov) |
| `dispersion_test()` | over- or underdispersion |
| `zero_inflation_test()` | more zeros than the model expects |
| `outlier_test()` | observations outside all simulations |
| `quantile_test()` | residual quantiles against predictions |
| `categorical_test()` | residuals within the levels of a factor |
| `temporal_autocorrelation_test()` | Durbin-Watson test, residuals over time, ACF and PACF |
| `spatial_autocorrelation_test()` | Moran's I and a residual map |
| `phylogenetic_autocorrelation_test()` | Moran's I on a phylogenetic correlation matrix |
| `generic_test()` | any summary statistic you define |
| `residual_tests()` | uniformity, dispersion, outliers and zero-inflation at once |

| Plot | Shows |
|---|---|
| `simulated_residual_plot()` | QQ plot and residuals vs predicted, side by side |
| `uniform_qq_plot()` | QQ plot against the uniform distribution |
| `simulated_residual_vs_plot()` | residuals against predictions, a predictor or a factor |
| `simulated_residual_hist()` | histogram of the scaled residuals |
| `temporal_residual_plot()` | residuals over time, their ACF and PACF |
| `spatial_residual_plot()` | map of the residuals |

`recalculate_residuals(res, group=...)` aggregates residuals per group, for
example per site or per individual, before testing. `example_data()`
simulates data sets with known problems, to see what each looks like.

(autocorrelation)=
## Autocorrelation

```python
mc.temporal_autocorrelation_test(res, time=t, plot=True)
mc.spatial_autocorrelation_test(res, x=x, y=y, plot=True)
```

The temporal test is the Durbin-Watson test on the scaled residuals. The
plot shows the residuals over time, their autocorrelation function (ACF)
and their partial autocorrelation function (PACF); spikes beyond the 95%
bounds are drawn in red. The PACF helps to choose an error model: for AR(p)
errors it cuts off after lag p, so a single red spike at lag 1 points to
AR(1) errors. Use `temporal_residual_plot(res, t, pacf=False)` for the
two-panel layout of DHARMa. The test result is shown as the figure title.

:::{image} ../temporal_residual_plot.png
:alt: Residuals over time, their ACF and PACF, with significant spikes in red
:class: pmc-figure
:::

The spatial test is Moran's I with inverse-distance weights, and the plot
maps the residuals: red for residuals near 0, blue for residuals near 1.
Neighbouring points with the same colour mean spatial autocorrelation.

(based-on-dharma)=
## Based on DHARMa

These functions are an independent Python implementation of the method of
the R package [DHARMa](https://CRAN.R-project.org/package=DHARMa) by Florian
Hartig, following DHARMa version 0.5.1. They are not DHARMa itself and are
not coordinated with it: results can differ from R, and the plots follow
pyModelChecks' own choices. If you use them, please cite DHARMa:

```{raw} html
<div class="pmc-cite">
Hartig, F. DHARMa: Residual Diagnostics for Hierarchical (Multi-Level / Mixed)
Regression Models. R package, <a href="https://CRAN.R-project.org/package=DHARMa">https://CRAN.R-project.org/package=DHARMa</a>
</div>
```

and Dunn, P. K. & Smyth, G. K. (1996). Randomized quantile residuals.
*Journal of Computational and Graphical Statistics* 5, 236-244.
