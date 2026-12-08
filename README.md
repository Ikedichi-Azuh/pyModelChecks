# pyModelChecks

[![CI](https://github.com/Ikedichi-Azuh/pyModelChecks/actions/workflows/ci.yml/badge.svg)](https://github.com/Ikedichi-Azuh/pyModelChecks/actions/workflows/ci.yml)
[![License: GPL v3+](https://img.shields.io/badge/license-GPL%20(%E2%89%A5%203)-blue.svg)](LICENSE)
[![Python ≥ 3.10](https://img.shields.io/badge/python-%E2%89%A5%203.10-blue.svg)](pyproject.toml)

**Classic regression diagnostics for Python, in one call each.**

* `model_plot()`: R-style diagnostic plots for linear models and GLMs
  (residuals vs fitted, Q-Q, scale-location, studentized residuals,
  leverage, Cook's distance)
* `flagged_points()`: a table of the observations those plots point to
* `predictor_plot()`: residuals against each predictor
* `autocorr_plot()`: ACF, PACF and residual variograms for temporal and
  spatial autocorrelation
* `vif()`: variance inflation factors (generalized VIF for factors) to
  check for collinearity

They work with statsmodels OLS, WLS, GLS, GLSAR, GLMs and discrete
count/binary models, fitted with formulas or with arrays. The results agree
with R (`plot(lm)`, `rstudent()`, `acf()`, gstat variograms); see
[Checked against R](#checked-against-r).

pyModelChecks complements [pyDHARMa](https://github.com/Ikedichi-Azuh/pyDHARMa),
the Python version of the R package DHARMa for simulation-based residuals.
`predictor_plot()` and `autocorr_plot()` also accept pyDHARMa results, so
they work for mixed models, GAMs and other models too.

## Install

```bash
pip install git+https://github.com/Ikedichi-Azuh/pyModelChecks.git
# or, from a wheel file:
pip install pymodelchecks-0.1.0-py3-none-any.whl
```

For the simulation-based residuals, also install pyDHARMa.

```python
import statsmodels.formula.api as smf
import pymodelchecks as mc

fit = smf.ols("y ~ x + z", df).fit()
fig = mc.model_plot(fit)
fig.flagged                 # observations worth a closer look
mc.predictor_plot(fit)
mc.autocorr_plot(fit, time=df["date"])
```

## Classic R-style diagnostics: `model_plot()`

For linear models and GLMs, `mc.model_plot(fit)` draws classic,
non-simulated diagnostics straight from the fitted model, in the spirit of
R's `plot()` for `lm` and `glm` fits. The figure has six panels in a 2×3
grid. Autocorrelation checks live in their own function,
[`autocorr_plot()`](#autocorrelation-checks-autocorr_plot).

Top row:

1. Residuals vs fitted values: raw model residuals (deviance residuals for
   GLMs) on an automatic axis, with a lowess smoother
2. Normal Q-Q plot of the standardized residuals
3. Scale-location: √|standardized residuals| vs fitted values, with a
   lowess smoother

Bottom row:

4. Studentized residuals vs fitted values, with a dashed line at 0 and blue
   dashed lines at −2 and +2. Values outside −2 and +2 are not outliers;
   they indicate observations with unusually large residuals relative to
   their estimated standard deviation.
   * Residual > +2: the observed value is substantially higher than the
     model's predicted value.
   * Residual < −2: the observed value is substantially lower than the
     model's predicted value.
5. Standardized Pearson residuals vs leverage
6. Cook's distance vs observation index on a 0 to 0.4 axis, with a dashed
   line at the 4/n rule of thumb. Bars above 0.4 end in a red triangle
   labelled with their value.

The Q-Q, studentized and leverage panels share a −3 to 3 y-axis. Points
beyond it are drawn as red triangles on the edge, labelled with their
value, so they stay visible.

<img src="docs/model_plot.png" alt="model_plot of a linear model" width="700">

```python
fit = smf.glm("count ~ temp", data, family=sm.families.Poisson()).fit()
mc.model_plot(fit)                       # figsize=(11, 6.4) by default
mc.model_plot(fit, qq_line="45", linetype="solid", id_n=5)
```

| Option | Values |
|---|---|
| `qq_line` | `"quartiles"` (default): line through the first and third quartiles, like R's `qqline()`. `"45"`: the identity line y = x |
| `linetype` | `"dashed"` (default) or `"solid"`: style of the Q-Q reference line |
| `ylim` | y-axis range of the Q-Q, studentized and leverage panels (default 3). The Q-Q and leverage plots show −3 to 3 with the ±3 labels; the studentized plot shows −2 to 2 inside a −3 to 3 range. `None` widens the axes to show every point |
| `cook_ylim` | upper y-axis limit of the Cook's distance panel (default 0.4); `None` fits the largest value |
| `id_n` | number of extreme points to label in each panel (default 3) |
| `figsize` | (width, height) in inches |

Studentized residuals are externally studentized (leave-one-out), like R's
`rstudent()`. For GLMs they are likelihood residuals; for Poisson and
binomial models the dispersion is fixed at 1.

As in R, GLM panels use the linear predictor and deviance residuals. The
`id_n` most extreme points are labelled with their DataFrame index, or
with row numbers starting at 0 when the model was fitted from NumPy
arrays.
`model_plot()` works for OLS, WLS, GLS, GLSAR, GLM, Poisson, NegativeBinomial(P), Logit
and Probit fits, whether you fit them with formulas (`smf.glm("y ~ x", df)`)
or with arrays (`sm.GLM(y, X)`, `sm.Logit(y, X)`). Leverage uses the IRLS
working weights, as R's `hatvalues()` does. `mc.model_diagnostics(fit)` returns the underlying numbers. For
mixed models, GAMs and other model types, use simulation-based residuals
from [pyDHARMa](https://github.com/Ikedichi-Azuh/pyDHARMa). They are also
the better check for count and binary data, where these classic residual
plots are hard to read.

### Flagged observations

`model_plot()` also returns the observations the panels point to, so you
can look them up in the data: `fig.flagged`, or `mc.flagged_points(fit)`
directly.

```python
fig = mc.model_plot(fit)
fig.flagged            # DataFrame indexed like your data, sorted by Cook's distance
mc.flagged_points(fit, all_rows=True)   # every observation
```

| Column | Rule |
|---|---|
| `large_residual` | \|studentized residual\| > 2: an unusually large residual relative to its estimated standard deviation (not an outlier). `direction` says whether the observed value is above or below the prediction |
| `high_leverage` | leverage > 2p/n |
| `influential` | Cook's distance > 4/n |

## Residuals vs each predictor: `predictor_plot()`

`mc.predictor_plot(fit)` plots the residuals against every predictor in
the model, one panel each, with a lowess smoother. A curve in one panel is
the quickest sign of a missing quadratic term or a wrong functional form.
Predictors with at most five distinct values (factors, dummies) get box
plots per level.

<img src="docs/predictor_plot.png" alt="predictor_plot showing a U shape in x" width="600">

```python
fit = smf.ols("y ~ x + z + C(g)", df).fit()
mc.predictor_plot(fit)                  # standardized residuals vs x, z and g
mc.predictor_plot(dh.simulate_residuals(fit))   # pyDHARMa residuals, any model
mc.predictor_plot(res, X=df[["x", "z"]])        # pyGAM or external simulations
```

The predictors come from the formula, or from the non-constant columns of
the design matrix for array fits. With a pyDHARMa result the y-axis is the
scaled residual (0 to 1) with dashed lines at 0.25, 0.5 and 0.75, which
works for mixed models, GAMs and count data too.

## Autocorrelation checks: `autocorr_plot()`

`mc.autocorr_plot(fit)` checks the residuals of the same models for
temporal and spatial autocorrelation, without simulation. Keep it for data
with a time or space structure.

1. ACF and 2. PACF of the residuals, side by side (the default). The
   residuals are taken in data order, or sorted by `time=`. Blue dashed
   lines mark ±1.96/√n, and bars outside them are red. A linear model
   fitted to a time series, where neither a GAM (mean structure) nor a GLS
   (covariance structure) takes care of the dependence, shows large
   low-lag spikes. For AR(p) errors the PACF cuts off after lag p.
3. With `variogram=True`: the empirical semivariogram of the residuals
   against distance, for spatial autocorrelation, with a fitted
   `method="spherical"` or `"exponential"` model and its nugget, sill and
   range. If `method` is omitted, both are drawn side by side (a 2×2 figure). Without
   spatial autocorrelation the points scatter around the dashed
   residual-variance line; a curve that rises and then levels off at the
   sill shows autocorrelation up to the range.

`autocorr_plot()` also takes a DHARMa result from pyDHARMa (`import pydharma as dh`), e.g.
`mc.autocorr_plot(dh.simulate_residuals(fit), time=..., variogram=True, coords=...)`.
That makes the ACF and variogram usable for mixed models, GAMs and other
models where classic residuals don't make sense. The scaled residuals are
mapped to the normal scale first.

The variogram has a grey permutation envelope by default
(`envelope=True`, `n_perm=99`): the residuals are shuffled over the
locations, and the band holds the central 95% of the shuffled
semivariances. Without spatial autocorrelation the points stay inside the
band. Points below it at short distances mean nearby residuals are more
alike than chance, which is positive spatial autocorrelation.

For GLS and GLSAR fits, `normalise=True` (the default) uses the normalized
residuals, like R's `resid(fit, type = "normalized")`, so the plot shows
whether the fitted correlation structure removed the autocorrelation.

<img src="docs/autocorr_plot.png" alt="autocorr_plot with ACF, PACF and both variograms" width="600">

```python
# time series: lm vs GLSAR (AR(1) errors)
mc.autocorr_plot(smf.ols("y ~ x", ts).fit(), time=ts.date)  # ACF/PACF show the AR(1)
gfit = sm.GLSAR(y, X, rho=1).iterative_fit(10)
mc.autocorr_plot(gfit)                    # normalized residuals: clean
mc.autocorr_plot(gfit, normalise=False)   # raw residuals still show the AR(1)

# spatial data: add variograms (both models side by side, or pick one)
mc.autocorr_plot(fit, variogram=True, coords=(df["lon"], df["lat"]))
mc.autocorr_plot(fit, variogram=True, method="spherical", coords=df[["lon", "lat"]])
```

| Option | Values |
|---|---|
| `time` | time stamp of each observation; residuals are sorted by it |
| `nlags` | number of lags (default `10·log10(n)`, as in R) |
| `normalise` | GLS/GLSAR only. `True` (default): normalized residuals. `False`: raw residuals / σ, which still carry the modelled correlation |
| `variogram` | `False` (default). `True` adds the residual variogram; needs `coords` |
| `method` | `"spherical"` or `"exponential"`; omitted, both are drawn. Only valid with `variogram=True` |
| `coords` | spatial coordinates: an (n, 2) array or a tuple `(x, y)` |
| `envelope`, `n_perm` | permutation envelope on the variogram (default `True`, 99 permutations) |
| `figsize`, `title` | figure size and title. ACF and PACF sit on the top row; with both variogram models the figure is 2×2, with one model its panel is centred below |

`mc.residual_variogram(residuals, coords, method)` returns the binned
semivariances and the fitted nugget, sill and range; the figure also keeps
them in `fig.variogram`. The exponential model's range is the practical
range (95% of the sill).

## Collinearity: `vif()`

```python
mc.vif(fit)               # table: GVIF, Df, GVIF^(1/(2*Df)), one row per term
mc.vif(fit, plot=True)    # plus a bar chart with the thresholds 5 and 10
```

Strongly correlated predictors inflate the variance of their coefficients.
`vif()` gives one variance inflation factor per model term, computed from the
correlations of the coefficient estimates as R's `car::vif` does, so it
works for linear models and GLMs. A factor (or any term with several
coefficients) gets one generalized VIF (Fox & Monette 1992); square its
`GVIF^(1/(2*Df))` to compare it with ordinary VIFs. Rules of thumb: below 5
low, 5 to 10 moderate, above 10 high collinearity.

## Checked against R

`tests/test_r_reference.py` compares pyModelChecks with R 4.3 on the same data
(`tests/fixtures/r_data.csv`):

* `lm`, Poisson `glm` and Gamma (log link) `glm`: `hatvalues()`,
  `rstandard()`, `rstudent()` and `cooks.distance()`, the numbers behind
  R's `plot(lm)`. They agree to 1e-6 (1e-4 for the Gamma GLM, where the
  two IRLS fits stop at slightly different points).
* `acf()` and `pacf()` of the residuals, to 1e-10.
* `car::vif()` for `lm` and Poisson `glm`, with and without a factor, to
  1e-6 (`tests/fixtures/make_vif_reference.R`).
* gstat 2.1 `variogram()`: identical pair counts, distances and
  semivariances; `fit.variogram(fit.method = 1)` spherical and exponential
  fits give the same curves within 2%. gstat's exponential range is the
  scale *a*; pyModelChecks reports the practical range 3*a*.

`tests/fixtures/make_r_reference.R` regenerates the reference numbers.

## Tutorial

[`examples/pymodelchecks_tutorial.ipynb`](https://github.com/Ikedichi-Azuh/pyModelChecks/blob/main/examples/pymodelchecks_tutorial.ipynb)
walks through every function with worked examples, short interpretations
and a cheat sheet. Regenerate it with `python examples/build_tutorial.py`.

## Development

```bash
pip install -e ".[test]"
pytest
python examples/make_figures.py    # regenerate the README figures
```

CI runs the tests on Linux, macOS and Windows for every push and pull request.

## Credits and license

pyModelChecks is maintained by Ikedichi.

pyModelChecks was written alongside pyDHARMa. The classic diagnostics follow
the conventions of R's `plot.lm()`, `rstandard()`, `rstudent()` and
`cooks.distance()`, and the variograms those of gstat. Where pyModelChecks
works with simulation-based residuals, the method is that of the R package
DHARMa (Hartig, F. *DHARMa: Residual Diagnostics for Hierarchical
(Multi-Level / Mixed) Regression Models*); please cite DHARMa when you use
it. pyModelChecks is released under the GNU General Public License v3 or
later; see `LICENSE`.
