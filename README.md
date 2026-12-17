# pyModelChecks

[![CI](https://github.com/Ikedichi-Azuh/pyModelChecks/actions/workflows/ci.yml/badge.svg)](https://github.com/Ikedichi-Azuh/pyModelChecks/actions/workflows/ci.yml)
[![License: GPL v3+](https://img.shields.io/badge/license-GPL%20(%E2%89%A5%203)-blue.svg)](https://github.com/Ikedichi-Azuh/pyModelChecks/blob/main/LICENSE)
[![Python ≥ 3.10](https://img.shields.io/badge/python-%E2%89%A5%203.10-blue.svg)](https://github.com/Ikedichi-Azuh/pyModelChecks/blob/main/pyproject.toml)

**A Python toolkit for regression diagnostics: classical R-style checks and simulation-based residuals, in one call each.**

**Website and documentation:** [ikedichi-azuh.github.io/pyModelChecks](https://ikedichi-azuh.github.io/pyModelChecks/)

* `model_plot()`: R-style diagnostic plots for linear models and GLMs
  (residuals vs fitted, Q-Q, scale-location, studentized residuals,
  leverage, Cook's distance)
* `flagged_points()`: a table of the observations those plots point to
* `predictor_plot()`: residuals against each predictor
* `autocorr_plot()`: ACF, PACF, residual variograms and the spatial
  correlogram (Moran's I by distance) for temporal and spatial
  autocorrelation
* `influence_measures()`, `influence_plot()`, `dfbetas_plot()`: DFBETAS,
  DFFITS and COVRATIO per observation
* `partial_residual_plot()`, `added_variable_plot()`: is each effect linear,
  and which observations drive a coefficient
* `vif()`, `condition_indices()`: collinearity
* `model_tests()`: Breusch-Pagan, White, Goldfeld-Quandt, RESET,
  Shapiro-Wilk, Durbin-Watson, Breusch-Godfrey and Ljung-Box in one table;
  `numerical_checks()` for convergence, rank deficiency and conditioning
* `binary_diagnostics()`: calibration plot, Hosmer-Lemeshow test, Brier
  score and separation for logistic and probit models
* `compare_performance()`: several models side by side (of the same kind or
  not), with AIC/BIC weights, R², RMSE, dispersion, accuracy and AUC, and an
  optional ranking, like R's `performance::compare_performance()`
* `simulate_residuals()` and its tests and plots: simulation-based
  (quantile) residuals for GLMs, mixed models and GAMs, following the
  method of the R package DHARMa

They work with statsmodels OLS, WLS, GLS, GLSAR, GLMs and discrete
count/binary models, fitted with formulas or with arrays. The results agree
with R (`plot(lm)`, `rstudent()`, `influence.measures()`, `acf()`, gstat
variograms, `lmtest`, `car`); see
[Checked against R](https://github.com/Ikedichi-Azuh/pyModelChecks#checked-against-r).

## Install

```bash
pip install pymodelchecks
# or the latest development version:
pip install git+https://github.com/Ikedichi-Azuh/pyModelChecks.git
```

```python
import statsmodels.api as sm
import statsmodels.formula.api as smf
import pymodelchecks as mc

fit = smf.ols("y ~ x + z", df).fit()
fig = mc.model_plot(fit)
fig.flagged                 # observations worth a closer look
mc.predictor_plot(fit)
mc.autocorr_plot(fit, time=df["date"])
```

### Using pyModelChecks from R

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
`r.name`. If knitting fails with `ModuleNotFoundError`, clear the interpreter
under RStudio's **Tools > Global Options > Python**, restart R and knit again.

## Classic R-style diagnostics: `model_plot()`

For linear models and GLMs, `mc.model_plot(fit)` draws classic
diagnostics straight from the fitted model, in the spirit of
R's `plot()` for `lm` and `glm` fits. The figure has six panels in a 2×3
grid. Autocorrelation checks live in their own function,
[`autocorr_plot()`](https://github.com/Ikedichi-Azuh/pyModelChecks#autocorrelation-checks-autocorr_plot).

GAMs work too: statsmodels `GLMGam` directly, and pyGAM models with the
data they were fitted to, since pyGAM does not keep it:

```python
gamfit = LinearGAM(s(0) + s(1)).fit(X, y)
mc.model_plot(gamfit, X=X, y=y)          # also model_diagnostics() and flagged_points()
```

For GAMs, leverage comes from the penalized hat matrix and Cook's distance
uses the effective degrees of freedom instead of the number of columns, as
mgcv's `influence.gam()` and `cooks.distance.gam()` do; the values match
mgcv.

Top row:

1. Residuals vs fitted values: raw model residuals (deviance residuals for
   GLMs) on an automatic axis, with a LOWESS smoother
2. Normal Q-Q plot of the standardized residuals
3. Scale-Location: √|standardized residuals| vs fitted values, with a
   LOWESS smoother

Bottom row:

4. Studentized residuals vs fitted values, with a dashed line at 0 and blue
   dashed lines at −2 and +2. Values outside −2 and +2 are not outliers;
   they indicate observations with unusually large residuals relative to
   their estimated standard deviation.
   * Residual > +2: the observed value is substantially higher than the
     model's predicted value.
   * Residual < −2: the observed value is substantially lower than the
     model's predicted value.
5. Standardized residuals vs leverage
6. Cook's distance vs observation index, with a dashed line at the 4/n
   rule of thumb. The axis stops 0.05 above the largest Cook's distance
   among the non-influential observations; bars of influential
   observations above it end in a red triangle labelled with their value.

The Q-Q, studentized and leverage panels share a −3 to 3 y-axis. Points
beyond it are drawn as triangles on the edge, labelled with their value, so
they stay visible.

**Colours.** Red marks influential observations: Cook's distance above R's
rule F(0.5; p, n − p). Orange marks outliers that are not influential: the
Bonferroni outlier test on the studentized residuals is significant at
0.05, as in R's `car::outlierTest()` (t with n − p − 1 df for linear models,
normal for GLMs). An outlier is badly predicted; it is influential only if
it also changes the fit, usually because it combines a large residual with
high leverage. Everything else is blue. The legend under the title appears
only when there is something to explain; `fig.influential` and
`fig.outliers` list the observations.

<img src="https://raw.githubusercontent.com/Ikedichi-Azuh/pyModelChecks/main/docs/model_plot.png" alt="model_plot of a linear model" width="700">

```python
fit = smf.glm("count ~ temp", data, family=sm.families.Poisson()).fit()
mc.model_plot(fit)                       # figsize=(10.5, 7.8) by default
mc.model_plot(fit, qq_line="45", linetype="solid", id_n=5)
```

| Option | Values |
|---|---|
| `qq_line` | `"quartiles"` (default): line through the first and third quartiles, like R's `qqline()`. `"45"`: the identity line y = x |
| `linetype` | `"dashed"` (default) or `"solid"`: style of the Q-Q reference line |
| `ylim` | y-axis range of the Q-Q, studentized and leverage panels (default 3). The Q-Q and leverage plots show −3 to 3 with the ±3 labels; the studentized plot shows −2 to 2 inside a −3 to 3 range. `None` widens the axes to show every point |
| `cook_ylim` | upper y-axis limit of the Cook's distance panel: `"auto"` (default) is the largest non-influential value + 0.05; a number sets it; `None` fits the largest value |
| `smooth` | `"robust"` (default), `"lowess"` or `None`: the red smoother, see below |
| `id_n` | number of extreme points to label in each panel (default 3) |
| `figsize` | (width, height) in inches |

For linear models the studentized residuals are externally studentized
(leave-one-out), like R's `rstudent()`. For GLMs this panel shows
likelihood residuals (Williams), as R's `rstudent()` does for a `glm`, not
the externally studentized residuals of a linear model; for Poisson and
binomial models the dispersion parameter is fixed at 1.

For GLMs the Q-Q plot is exploratory: normality of the residuals is not a
general GLM assumption. Interpret departures in light of the response
distribution and the residual type.

**The red smoother.** The Residuals vs Fitted, Scale-Location and Residuals
vs Leverage panels have a red LOWESS line (span 2/3, three robustness
iterations, as R's `lowess()`). It should show the general pattern of the
residuals, not follow a single observation. Robustness iterations
downweight large residuals, but they do not protect the line from a
high-leverage point: such a point dominates its own neighbourhood, so its
residual from the local fit stays small. With the default
`smooth="robust"`, observations whose Cook's distance exceeds R's rule
F(0.5; p, n − p) are therefore left out of the line. They stay in every
panel, drawn in red and labelled, and `fig.smooth_excluded` lists them.
The Residuals vs Fitted, Scale-Location, Studentized and Leverage panels
then zoom to the other observations, so their pattern is readable; an
influential point outside the zoomed axes is drawn as a red marker on the
edge, labelled with its values. `ylim=None` keeps every point inside the
axes instead.
`smooth="lowess"` fits the line to every observation, as R's `plot.lm`;
`smooth=None` draws no line.

As in R, GLM panels use the linear predictor and deviance residuals. Every
panel calls them standardized residuals; for GLMs these are standardized
deviance residuals in the Q-Q and Scale-Location panels and standardized
Pearson residuals in the leverage panel, as in R's `plot.glm`. The
`id_n` most extreme points are labelled with their DataFrame index, or
with row numbers starting at 0 when the model was fitted from NumPy
arrays.
`model_plot()` works for OLS, WLS, GLS, GLSAR, GLM, Poisson, NegativeBinomial(P), Logit
and Probit fits, whether you fit them with formulas (`smf.glm("y ~ x", df)`)
or with arrays (`sm.GLM(y, X)`, `sm.Logit(y, X)`). Leverage uses the IRLS
working weights, as R's `hatvalues()` does. `mc.model_diagnostics(fit)` returns the underlying numbers. For
count and binary data these classic residual plots are harder to read,
because the spread of the residuals is uneven by nature.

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
the model, one panel each, with a LOWESS smoother. A curve in one panel is
the quickest sign of a missing quadratic term or a wrong functional form.
Predictors with at most five distinct values (factors, dummies) get box
plots per level.
The smoother works as in `model_plot()`: by default (`smooth="robust"`)
influential observations are left out of the red line and drawn in red.

<img src="https://raw.githubusercontent.com/Ikedichi-Azuh/pyModelChecks/main/docs/predictor_plot.png" alt="predictor_plot showing a U shape in x" width="720">

```python
fit = smf.ols("y ~ x + z + C(group)", df).fit()
mc.predictor_plot(fit)                  # standardized residuals vs x, z and group
mc.predictor_plot(fit, X=df[["x"]])     # only the predictors you pass
```

The predictors come from the formula, or from the non-constant columns of
the design matrix for array fits, or from `X=`.

## Autocorrelation checks: `autocorr_plot()`

`mc.autocorr_plot(fit)` checks the residuals of the same models for
temporal and spatial autocorrelation. Keep it for data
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
4. With `correlogram=True`: the spatial correlogram, Moran's I of the
   residuals per distance class, the same measure as R's
   `ncf::correlog()`. Moran's I near the dashed line E[I] = −1/(n−1) means
   no autocorrelation at that distance; positive values mean residuals
   that far apart are alike. Each class is tested by permutation, and
   classes with p < 0.05 are red. Where the variogram shows dissimilarity,
   the correlogram shows correlation directly, with a test per distance.

The variogram and the correlogram have a grey permutation envelope by default
(`envelope=True`, `n_perm=99`): the residuals are shuffled over the
locations, and the band holds the central 95% of the shuffled
semivariances. Without spatial autocorrelation the points stay inside the
band. On the variogram, points below it at short distances mean nearby
residuals are more alike than chance, which is positive spatial
autocorrelation; on the correlogram, the same shows as points above it.

For GLS and GLSAR fits, `normalise=True` (the default) uses the normalized
residuals, like R's `resid(fit, type = "normalized")`, so the plot shows
whether the fitted correlation structure removed the autocorrelation.

<img src="https://raw.githubusercontent.com/Ikedichi-Azuh/pyModelChecks/main/docs/autocorr_plot.png" alt="autocorr_plot with ACF, PACF, both variograms and the correlogram" width="600">

```python
# time series: lm vs GLSAR (AR(1) errors)
mc.autocorr_plot(smf.ols("y ~ x", ts).fit(), time=ts.date)  # ACF/PACF show the AR(1)
gfit = sm.GLSAR(y, X, rho=1).iterative_fit(10)
mc.autocorr_plot(gfit)                    # normalized residuals: clean
mc.autocorr_plot(gfit, normalise=False)   # raw residuals still show the AR(1)

# spatial data: add variograms (both models side by side, or pick one)
mc.autocorr_plot(fit, variogram=True, coords=(df["x_m"], df["y_m"]))
mc.autocorr_plot(fit, variogram=True, method="spherical", coords=df[["x_m", "y_m"]])
mc.autocorr_plot(fit, correlogram=True, coords=df[["x_m", "y_m"]])   # Moran's I by distance
mc.autocorr_plot(fit, variogram=True, correlogram=True, coords=df[["x_m", "y_m"]])  # all
```

| Option | Values |
|---|---|
| `time` | time stamp of each observation; residuals are sorted by it |
| `nlags` | number of lags (default `10·log10(n)`, as in R) |
| `normalise` | GLS/GLSAR only. `True` (default): normalized residuals. `False`: raw residuals / σ, which still carry the modelled correlation |
| `variogram` | `False` (default). `True` adds the residual variogram; needs `coords` |
| `method` | `"spherical"` or `"exponential"`; omitted, both are drawn. Only valid with `variogram=True` |
| `correlogram` | `False` (default). `True` adds the spatial correlogram (Moran's I per distance class); needs `coords` |
| `coords` | projected spatial coordinates: an (n, 2) array or a tuple `(x, y)` |
| `envelope`, `n_perm` | permutation envelope on the variogram and correlogram, and the correlogram's p-values (default `True`, 99 permutations) |
| `figsize`, `title` | figure size and title. ACF and PACF sit on the top row; variograms and correlogram on the bottom row (one panel is centred, two or three fill the row) |

`mc.residual_variogram(residuals, coords, method)` returns the binned
semivariances and the fitted nugget, sill and range; the figure also keeps
them in `fig.variogram`. The exponential model's range is the practical
range (95% of the sill). `mc.residual_correlogram(residuals, coords)`
returns Moran's I, the pair counts, the permutation p-values and the
envelope per distance class; the figure keeps them in `fig.correlogram`.

Distances are Euclidean. Use projected coordinates with linear distance
units (for example metres). Do not pass longitude and latitude in degrees:
a degree is not a fixed distance, and east-west distances shrink towards
the poles. Project them first, for example with `pyproj` or
`geopandas.GeoDataFrame.to_crs()`.

## Influence: `influence_measures()`, `influence_plot()` and `dfbetas_plot()`

```python
mc.influence_measures(fit)                      # values: DFBETAS, DFFITS, COVRATIO, Cook's D, hat
mc.influence_thresholds(fit)                    # the cut-offs: screening guidelines and R's rules
mc.influence_measures(fit, flags="screening")   # which observation is beyond which guideline
mc.influence_plot(fit)                          # index plots with the screening guidelines
mc.dfbetas_plot(fit)                            # DFBETAS, one panel per coefficient
mc.dfbetas_plot(fit, terms="wt")                # one coefficient, large and fully labelled
mc.dfbetas_plot(fit, interactive=True)          # tooltips (needs an interactive backend)
```

The same numbers and rules as R's `influence.measures()`, for linear models
and GLMs: DFBETAS (change in each coefficient when the observation is left
out, in standard errors), DFFITS (change in its own fitted value) and
COVRATIO (change in the precision of the estimates).

Values and thresholds are kept separate. `influence_thresholds()` gives the
common screening guidelines (|DFBETAS| > 2/√n, |DFFITS| > 2√(p/n),
|COVRATIO − 1| > 3p/n, Cook's distance > 4/n, leverage > 2p/n) and the
stricter rules R's `influence.measures()` marks with `*`. Both are
heuristic guidelines for where to look, not significance tests, and the
cut-offs depend on the sample size and the number of parameters.

The plots are needle (index) plots with dashed lines at the screening
guidelines. Needles beyond a line are orange, or red for observations that
are influential by Cook's distance (F(0.5; p, n − p)); the rest are blue,
and the most extreme are labelled with their DataFrame index. By default
(`zoom=True`) each panel's axis is fitted to the non-influential
observations, so the others stay readable; an influential value beyond it
ends in a red triangle labelled with its value. `zoom=False` shows every
needle in full. `dfbetas_plot(fit, terms="wt")` draws one coefficient on
its own, with every observation beyond the guideline labelled.
`interactive=True` adds a tooltip with the observation and its value when
the mouse is over a needle; it needs an interactive Matplotlib backend (a
plot window, or `%matplotlib widget` in Jupyter with `ipympl`), not inline
images.

## Shape of each effect: `partial_residual_plot()` and `added_variable_plot()`

```python
mc.partial_residual_plot(fit)    # component + residual plots, as car::crPlots()
mc.added_variable_plot(fit)      # partial regression plots, as car::avPlots()
```

A partial-residual plot adds a predictor's fitted contribution back to the
residuals: the dashed line is the straight-line effect the model assumes,
the red LOWESS curve what the data show. If they part, the effect is not
linear. An added-variable plot shows each coefficient as the slope of a
scatter plot after the other predictors are removed from both axes, so the
observations that drive it stand out. The axis labels read
`y | others` and `x | others`, as in `car::avPlots()`: the residuals of the
response and of that predictor after regressing each on all the other
predictors in the model.

## Collinearity: `vif()` and `condition_indices()`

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

`mc.condition_indices(fit)` gives the condition indices and
variance-decomposition proportions of Belsley, Kuh & Welsch: an index above
30 with two or more proportions above 0.5 shows which coefficients are
entangled, including collinearity with the intercept, which VIFs miss.

## Formal tests: `model_tests()` and `numerical_checks()`

```python
mc.model_tests(fit, time=df["date"], order_by=df["x"])
mc.numerical_checks(fit)
```

`model_tests()` returns one row per test, with statistic, df, p-value and
whether it is significant, using R's `lmtest` defaults:

| Test | Checks | R |
|---|---|---|
| Breusch-Pagan | non-constant variance | `bptest(fit)` |
| White | non-constant variance (squares, cross products) | `bptest(fit, ~ x * z + I(x^2) + I(z^2))` |
| Goldfeld-Quandt | variance increasing along `order_by` | `gqtest(fit)` |
| RESET | wrong functional form | `resettest(fit)` |
| Shapiro-Wilk | normal residuals | `shapiro.test(resid(fit))` |
| Durbin-Watson | lag-1 autocorrelation | `dwtest(fit)` |
| Breusch-Godfrey | autocorrelation up to `lags` | `bgtest(fit)` |
| Ljung-Box | autocorrelation up to `lags` | `Box.test(type = "Ljung-Box")` |
| Runs | non-random order of the residual signs | `tseries::runs.test()` |

| Test | OLS | WLS | GLS, GLSAR | GLM and discrete models |
|---|---|---|---|---|
| Breusch-Pagan, White, Goldfeld-Quandt | yes | transformed model | whitened model | not run |
| RESET | yes | transformed model | whitened model | not run |
| Shapiro-Wilk | yes | weighted residuals | whitened residuals | not run |
| Durbin-Watson, Breusch-Godfrey | yes | weighted residuals | whitened residuals | not run |
| Ljung-Box, runs test | yes | yes | yes | yes, on deviance residuals |

For WLS, diagnostics use the transformed model, with residuals weighted by
the square root of the model weights. For GLS and GLSAR, diagnostics use the
whitened model and residuals obtained from the fitted covariance structure.
The validity and interpretation of individual tests remain conditional on
their respective assumptions. For GLMs and discrete models, Ljung-Box and
runs tests are applied to deviance residuals.

The sequence-based tests (Durbin-Watson, Breusch-Godfrey, Ljung-Box and the
runs test) require a meaningful observation order. Supply `time=` when the
data are not already arranged in the intended order, for example after a
DataFrame has been sorted, filtered or merged. All four use the `time` order.

The tests check the assumptions of the model that was fitted. A linear
model assumes normal errors with constant variance, so all of them apply. A
GLM does not: its variance is meant to change with the mean and its
residuals are not meant to be normal, so the variance and normality tests
would flag a correctly specified GLM, and RESET, Durbin-Watson and
Breusch-Godfrey are derived for least squares. For GLMs only Ljung-Box and
the runs test are run, on the deviance residuals.

The Durbin-Watson p-value depends on the design matrix. For n < 100 it is
computed for the actual design, by numerical integration of the
distribution of DW (Imhof's method; lmtest uses Farebrother's algorithm for
the same quantity). From n = 100 a normal approximation with the exact mean
and variance for the design is used, as in R. The runs test uses only the
signs of the residuals in `time` order and a normal approximation to the
null distribution of the number of runs. It is less sensitive to the
magnitude of individual residuals than tests based on residual
autocorrelation.
`numerical_checks()` reports convergence, rank deficiency (aliased
coefficients), the condition number of the scaled design matrix and, for
binary models, separation; `model_tests()` warns about any of them.

## Binary models: `binary_diagnostics()`

```python
res = mc.binary_diagnostics(logit_fit)   # Brier score, calibration intercept/slope, Hosmer-Lemeshow, separation
res.calibration                          # the binned table behind the plot
```

A calibration plot (observed share of 1s against the mean fitted
probability in 10 bins, with 95% intervals and the diagonal of perfect
calibration), the calibration intercept and slope (logistic regression of y
on the logit of the fitted probabilities), the Brier score next to the score
of always predicting the mean, the Hosmer-Lemeshow test on the bins (as
`ResourceSelection::hoslem.test`) and a check for separation. Hosmer-Lemeshow
depends on the number and placement of the bins, has little power in small
samples and flags trivial differences in large ones: use it alongside the
plot and the other measures, not on its own.

## Comparing models: `compare_performance()`

```python
lm1 = smf.ols("Sepal_Length ~ Species", data=iris).fit()
lm2 = smf.ols("Sepal_Length ~ Species + Petal_Length", data=iris).fit()
lm3 = smf.ols("Sepal_Length ~ Species * Sepal_Width", data=iris).fit()

mc.compare_performance(lm1, lm2, lm3)
mc.compare_performance(lm1, lm2, lm3, rank=True)
```

```
  Name Model     AIC   AIC_wt    AICc  AICc_wt     BIC   BIC_wt     R2  R2_adjusted   RMSE  Sigma
0  lm1   OLS  231.45  6.4e-28  231.73  6.9e-28  243.49  2.9e-27  0.619        0.614  0.510  0.515
1  lm2   OLS  106.23  1.0e+00  106.65  1.0e+00  121.29  1.0e+00  0.837        0.833  0.333  0.338
2  lm3   OLS  187.09  2.8e-18  187.88  2.3e-18  208.17  1.4e-19  0.727        0.718  0.431  0.440
```

One row per model, the same numbers as R's `performance::compare_performance()`.
The `_wt` columns are Akaike weights: the probability that each model is
the best of the set. `rank=True` adds a `Performance_Score` (each measure
rescaled to 0-1 and averaged) and sorts the models, best first. Models can
be of different kinds (OLS, GLM, discrete, MixedLM, or Bayesian models
through their pointwise log-likelihood for ELPD, LOOIC and WAIC); a measure a
model doesn't have is empty. Each kind gets its own R² (R², Tjur,
Nagelkerke, or Nakagawa's conditional and marginal R² with the ICC); count
models add the **Dispersion** ratio, and binary and multinomial
(`MNLogit`) classification models **Accuracy** and **AUC**.

## Simulation-based residuals: `simulate_residuals()`

For GLMs, mixed models, GAMs and models with correlated errors, classic
residuals are hard to read. `simulate_residuals()` simulates new data from
the fitted model and turns each observation into a scaled (quantile)
residual between 0 and 1, which is uniform if the model is correct, whatever
the response distribution. The method is that of the R package DHARMa
(see [Based on DHARMa](#based-on-dharma)).

```python
import pymodelchecks as pmc

res = pmc.simulate_residuals(model, n_sim=250, seed=1)
pmc.simulated_residual_plot(res)          # QQ plot + residuals vs predicted
pmc.dispersion_test(res)
pmc.zero_inflation_test(res)
pmc.outlier_test(res)
pmc.temporal_autocorrelation_test(res, time=t)
pmc.spatial_autocorrelation_test(res, x=x, y=y)
```

![Simulated residual diagnostics](https://raw.githubusercontent.com/Ikedichi-Azuh/pyModelChecks/main/docs/simulated_residual_plot.png)

Supported models: statsmodels GLM, GLMGam, OLS/WLS, GLS, GLSAR, BetaModel,
count and binary models, zero-inflated models, MixedLM and Bayesian mixed
GLMs, pyGAM, and python-gls `GLS`. For any other model, pass your own
simulations (for example posterior predictive draws) to
`create_simulated_residuals()`.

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
| `phylogenetic_autocorrelation_test()` | Moran's I on a phylogenetic distance matrix |
| `generic_test()` | any summary statistic you define |
| `residual_tests()` | uniformity, dispersion, outliers and zero-inflation at once |

In the autocorrelation plot, ACF and PACF spikes beyond the 95% bounds are
drawn in red:

![Temporal autocorrelation](https://raw.githubusercontent.com/Ikedichi-Azuh/pyModelChecks/main/docs/temporal_residual_plot.png)

### Based on DHARMa

These functions are an independent Python implementation of the method of
the R package [DHARMa](https://CRAN.R-project.org/package=DHARMa) by Florian
Hartig, following DHARMa version 0.5.1. They are not DHARMa itself and are
not coordinated with it: results can differ from R, and the plots follow
pyModelChecks' own choices. If you use them, please cite DHARMa:

> Hartig, F. DHARMa: Residual Diagnostics for Hierarchical (Multi-Level /
> Mixed) Regression Models. R package, https://CRAN.R-project.org/package=DHARMa

and Dunn, P. K. & Smyth, G. K. (1996). Randomized quantile residuals.
*Journal of Computational and Graphical Statistics* 5, 236-244.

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
* `lmtest` (`bptest`, `gqtest`, `resettest`, `dwtest`, `bgtest`),
  `shapiro.test()`, `Box.test()` and `tseries::runs.test()`: identical
  statistics; p-values to 1e-6 (for n < 100 the Durbin-Watson p-value is
  computed with Imhof's method, lmtest uses Farebrother's).
* `influence.measures()` for `lm` and Poisson `glm` (values and the
  influential flags), `residuals(type = "partial")`, `car::avPlots()`,
  condition indices from the SVD, the Hosmer-Lemeshow statistic and the
  calibration intercept and slope
  (`tests/fixtures/make_extra_reference.R`).
* gstat 2.1 `variogram()`: identical pair counts, distances and
  semivariances; `fit.variogram(fit.method = 1)` spherical and exponential
  fits give the same curves within 2%. gstat's exponential range is the
  scale *a*; pyModelChecks reports the practical range 3*a*.
* performance 0.10.8 `compare_performance()` for `lm`, `glm` (Gaussian,
  Gamma, Poisson, logistic, probit), `glm.nb` and `lmer`, and `loo` 2.6
  for PSIS-LOO, WAIC and stacking weights
  (`tests/fixtures/compare/make_compare_reference.R`).
* mgcv 1.9 `influence.gam()` and `cooks.distance.gam()` for pyGAM and
  statsmodels `GLMGam` fits (`tests/fixtures/gam/make_gam_reference.R`).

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

The classic diagnostics follow the conventions of R's `plot.lm()`,
`rstandard()`, `rstudent()` and `cooks.distance()`, the variograms those of
gstat, and the variance inflation factors those of `car::vif()`. The
simulation-based residuals follow the method of the R package DHARMa by
Florian Hartig; see [Based on DHARMa](#based-on-dharma). `compare_performance()`
follows the R package performance (Lüdecke et al., 2021, *JOSS* 6(60), 3139)
and its PSIS-LOO the R package loo (Vehtari, Gelman & Gabry, 2017).
pyModelChecks is released under the GNU General Public License v3 or later;
see [LICENSE](https://github.com/Ikedichi-Azuh/pyModelChecks/blob/main/LICENSE).
