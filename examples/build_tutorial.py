# Regenerates examples/pymodelchecks_tutorial.ipynb. Run from the repository root:
#   python examples/build_tutorial.py
#   jupyter nbconvert --to notebook --execute --inplace examples/pymodelchecks_tutorial.ipynb
import re

import nbformat
import nbformat as nbf

nb = nbformat.v4.new_notebook()
C = []


def md(s):
    C.append(nbformat.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    C.append(nbformat.v4.new_code_cell(s.strip("\n")))


md(r"""
# pyModelChecks tutorial: regression diagnostics in Python

This notebook walks through everything pyModelChecks does, with worked examples:

* `model_plot()`: R-style diagnostic plots for linear models and GLMs
* `flagged_points()`: the observations those plots point to
* `predictor_plot()`: residuals against each predictor
* `autocorr_plot()`: ACF, PACF, variograms and correlograms for temporal and spatial autocorrelation
* `compare_performance()`: several models side by side, with AIC weights, R², RMSE and a ranking
* `simulate_residuals()` and its tests and plots: simulation-based residuals for GLMs, mixed models and GAMs

Most sections are classic diagnostics: they use the usual residuals of the fitted model, and nothing is simulated. They work for OLS, WLS, GLS, GLSAR, GLMs and the discrete count/binary models, fitted with formulas or with arrays. The last section adds simulation-based (quantile) residuals, following the method of the R package DHARMa.

At the end there is a cheat sheet.
""")
md(r"""
## 0. Setup

```python
%pip install pymodelchecks
```
""")
code(r"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist

import pymodelchecks as mc

print("pyModelChecks", mc.__version__)
# Reproducibility: every cell that draws random numbers starts with its own
# seeded generator, and every call that permutes gets seed=.
""")

md(r"""
## 13. `model_plot()`: six classic panels

We fit a straight line to data with two planted problems: observation 7 has an unusually large residual, and observation 119 sits far out in x (high leverage) and below the line.
""")
code(r"""
rng = np.random.default_rng(112)
dl = pd.DataFrame({"x": rng.uniform(0, 10, 120)})
dl["y"] = 1 + 0.5 * dl.x + rng.normal(size=120)
dl.loc[7, "y"] += 6                    # unusually large residual
dl.loc[119, ["x", "y"]] = [22, 2]      # high leverage, pulls the line down

lm = smf.ols("y ~ x", dl).fit()

fig = mc.model_plot(lm)
""")
md(r"""
**The six panels**

Top row:

1. **Residuals vs Fitted.** Raw residuals on their own scale, with a red LOWESS line. A curve means a wrong functional form.
2. **Q-Q Residuals.** Standardized residuals against the normal distribution. Points should follow the line.
3. **Scale-Location.** √|standardized residuals| against fitted values. A rising line means the variance grows with the mean.

Bottom row:

4. **Studentized Residuals vs Fitted Values,** with blue dashed lines at −2 and +2. Values outside −2 and +2 are not outliers; they indicate observations with unusually large residuals relative to their estimated standard deviation.
   * Residual > +2: the observed value is substantially higher than the model's predicted value.
   * Residual < −2: the observed value is substantially lower than the model's predicted value.
5. **Residuals vs Leverage.** Leverage measures how unusual an observation's predictor values are. Points far right have the most pull on the fit.
6. **Cook's Distance** for each observation, with a dashed line at the 4/n rule of thumb. It combines residual size and leverage: how much the fit changes if the observation is left out.

The Q-Q, studentized and leverage panels share a −3 to 3 axis. Points beyond it are drawn as red triangles at the edge, labelled with their value, so they stay visible. The `id_n` most extreme points in each panel are labelled with their DataFrame index.

Here observation 7 is above +2 in panel 4, and observation 119 has by far the largest leverage and Cook's distance.
""")
md(r"""
### Options

| Option | What it does |
|---|---|
| `qq_line` | `"quartiles"` (default, like R's `qqline()`) or `"45"` (the line y = x) |
| `linetype` | `"dashed"` (default) or `"solid"` Q-Q line |
| `ylim` | range of the Q-Q, studentized and leverage panels (default 3); `None` fits all points |
| `cook_ylim` | top of the Cook's distance axis: `"auto"` (default) is the largest non-influential value + 0.05; a number sets it; `None` fits the largest value |
| `smooth` | `"robust"` (default): red LOWESS line without influential observations; `"lowess"`: all observations, as R's `plot.lm`; `None`: no line |
| `id_n` | number of labelled points per panel (default 3) |
| `figsize`, `title` | figure size and title |
""")
code(r"""
mc.model_plot(lm, qq_line="45", linetype="solid", ylim=None, cook_ylim=None, id_n=5,
              title="Same model: 45° Q-Q line, axes fitted to all points");
""")
md(r"""
**Why observation 119 is red.** Its Cook's distance is about 7, far above R's rule F(0.5; p, n − p) ≈ 0.7. With the default `smooth="robust"` it is left out of the red LOWESS lines, so they show the pattern of the other 119 residuals instead of bending towards it. The robustness iterations of LOWESS alone would not help here: a point that far out in x dominates its own neighbourhood, so its residual from the local fit stays small and it is never downweighted. The panels also zoom to the other observations, so their pattern is readable; 119 stays visible as a red marker on the edge, labelled with its values (fitted value and residual, or leverage and residual). `ylim=None` shows every point inside the axes instead. **Why observation 7 is orange.** It is an outlier: its studentized residual is 4.9, and the Bonferroni outlier test (as R's `car::outlierTest()`) is significant. But it is not influential: it sits in the middle of the x range with low leverage, so its Cook's distance (0.15) stays far below 0.7 and it barely moves the fit. Orange means badly predicted, red means it changes the fit. The Cook's distance axis stops 0.05 above the largest non-influential value (here 7's), so the other bars stay readable and 119 ends in a red triangle with its value.

`smooth="lowess"` gives R's line through all points, for comparison:
""")
code(r"""
fig = mc.model_plot(lm, smooth="lowess", ylim=None, cook_ylim=None,
                    title='smooth="lowess": the line follows observation 119')
""")
md(r"""
For a GLM the x-axis is the linear predictor and the residuals are deviance residuals, as in R. The panels still say *standardized residuals*: standardized deviance residuals in the Q-Q and Scale-Location panels, standardized Pearson residuals in the leverage panel. The studentized panel shows likelihood residuals, as R's `rstudent()` does for a `glm`, with the dispersion fixed at 1 for Poisson and binomial models. The Q-Q plot is exploratory here: normality of the residuals is not a GLM assumption, so read departures in light of the response distribution.
""")
code(r"""
rng = np.random.default_rng(102)
d_od = pd.DataFrame({"x": rng.uniform(-1, 1, 300)})
mu_od = np.exp(1 + d_od.x)
d_od["count"] = rng.negative_binomial(1.5, 1.5 / (1.5 + mu_od))   # overdispersed counts

fit_od = smf.glm("count ~ x", data=d_od, family=sm.families.Poisson()).fit()

mc.model_plot(fit_od, title="Poisson GLM on overdispersed data");
""")
md(r"""
The same model fitted with the array interface (`sm.GLM(y, X)`) gives identical diagnostics; only the point labels differ (0 to n−1 instead of the DataFrame index). This cell draws no plot, it only compares the numbers behind the six panels:
""")
code(r"""
X_od = sm.add_constant(d_od.x.to_numpy())
fit_od_arr = sm.GLM(d_od["count"].to_numpy(), X_od, family=sm.families.Poisson()).fit()

# the numbers behind all six panels agree between the two fits
d_formula, d_array = mc.model_diagnostics(fit_od), mc.model_diagnostics(fit_od_arr)
{k: np.allclose(getattr(d_formula, k), getattr(d_array, k))
 for k in ["fitted", "residuals", "std_residuals", "studentized", "leverage", "cooks_distance"]}
""")
md(r"""
For count and binary data these classic residuals are harder to read, because their spread is uneven by nature.

## 14. Flagged observations: `flagged_points()`

`model_plot()` also returns the observations the panels point to, so you can look them up in your data. It is in `fig.flagged`, or call `mc.flagged_points(fit)` directly.

| Column | Rule |
|---|---|
| `large_residual` | \|studentized residual\| > 2 (unusually large residual; `direction` says above or below the prediction) |
| `high_leverage` | leverage > 2p/n |
| `influential` | Cook's distance > 4/n |
""")
code(r"""
fig.flagged
""")
code(r"""
dl.loc[fig.flagged.index[:3]]          # the raw data behind the top three
""")
md(r"""
`mc.flagged_points(fit, all_rows=True)` returns every observation, and `mc.model_diagnostics(fit)` gives the underlying arrays (leverage, standardized and studentized residuals, Cook's distance).

## 15. Influence: `influence_measures()`, `influence_plot()` and `dfbetas_plot()`

Cook's distance sums up an observation's influence on the whole fit. R's `influence.measures()` breaks it down further, and `mc.influence_measures(fit)` gives the same numbers:

* **DFBETAS** (`dfb_<coefficient>`): how much each coefficient changes, in standard errors, when the observation is left out.
* **DFFITS** (`dffit`): how much the observation's own fitted value changes when it is left out.
* **COVRATIO** (`cov_r`): whether the observation makes the estimates more (above 1) or less (below 1) precise.

The values and the thresholds are kept apart. `mc.influence_thresholds(fit)` lists two sets of cut-offs: the common **screening** guidelines (|DFBETAS| > 2/√n, |DFFITS| > 2√(p/n), |COVRATIO − 1| > 3p/n, Cook's distance > 4/n, leverage > 2p/n) and the stricter rules R's `influence.measures()` marks with `*`. Both are guidelines for where to look, not tests: an observation beyond them is not wrong, and one inside them is not necessarily harmless.
""")
code(r"""
infl = mc.influence_measures(lm)

mc.influence_thresholds(lm).round(3)
""")
code(r"""
flags = mc.influence_measures(lm, flags="r_rules")      # or flags="screening"

infl[flags.any(axis=1)].round(3)
""")
code(r"""
mc.influence_plot(lm);
""")
md(r"""
Observation 119 alone moves the slope by more than four standard errors (DFBETAS for x) and breaks every rule; observation 7, with its large residual, mainly shifts its own fitted value and makes the estimates less precise (COVRATIO below 1). The dashed lines in the plot are the screening guidelines from `influence_thresholds()` (±2/√n for DFBETAS, ±2√(p/n) for DFFITS, 1 ± 3p/n for COVRATIO, 4/n for Cook's distance): they show where to look, not which observations are wrong.

Needles beyond a line are orange, or red when the observation is influential by Cook's distance. Each panel is zoomed to the non-influential observations (`zoom=True`, the default), so 119 ends in a red triangle labelled with its value instead of squashing the other needles; `zoom=False` shows it in full.

`dfbetas_plot()` gives the DFBETAS alone, one panel per coefficient. Here is a model with three predictors and named rows:
""")
code(r"""
rng = np.random.default_rng(115)
sites = pd.DataFrame({"temp": rng.normal(15, 3, 60), "rain": rng.gamma(4, 20, 60),
                      "slope": rng.uniform(0, 30, 60)},
                     index=[f"site_{i:02d}" for i in range(60)])
sites["growth"] = 2 + 0.3 * sites.temp + 0.01 * sites.rain - 0.05 * sites.slope + rng.normal(size=60)
sites.loc["site_17", ["rain", "growth"]] = [260, 3]      # very wet site that grew little

fit_sites = smf.ols("growth ~ temp + rain + slope", sites).fit()

mc.dfbetas_plot(fit_sites);
""")
md(r"""
Pass `terms=` to look at one coefficient in detail: a larger plot with every site beyond the guideline labelled.
""")
code(r"""
mc.dfbetas_plot(fit_sites, terms="rain");
""")
md(r"""
With `interactive=True`, hovering over a needle shows the observation and its DFBETAS. That needs an interactive Matplotlib backend: run `%matplotlib widget` first (package `ipympl`), or use a plot window outside Jupyter. Inline images like the ones in this notebook cannot react to the mouse.

## 15. Residuals vs each predictor: `predictor_plot()`

One panel per predictor, with a LOWESS line. A curve in one panel is the quickest sign of a missing term. Factors and other predictors with at most five distinct values get box plots per level.
""")
code(r"""
rng = np.random.default_rng(113)
dq = pd.DataFrame({"x": rng.uniform(-2, 2, 200), "z": rng.normal(size=200),
                   "habitat": rng.choice(["forest", "grass", "wetland"], 200)})
dq["y"] = 1 + dq.x + 0.8 * dq.x**2 + 0.5 * dq.z + rng.normal(size=200)

mc.predictor_plot(smf.ols("y ~ x + z + habitat", dq).fit(), title="x² term missing");
""")
code(r"""
mc.predictor_plot(smf.ols("y ~ x + I(x**2) + z + habitat", dq).fit(), title="x² term included");
""")
md(r"""
The U shape in the x panel disappears once the x² term is in the model. Predictors come from the formula, or from the non-constant columns of the design matrix for array fits. Use `X=` to plot against only some predictors, or ones that are not in the model: `mc.predictor_plot(fit, X=df[["x", "z"]])`.
""")
md(r"""
## 16. Shape of each effect: `partial_residual_plot()` and `added_variable_plot()`

`predictor_plot()` shows the residuals, which already have the fitted effect removed. A **partial-residual (component + residual) plot**, as R's `car::crPlots()`, adds the predictor's own fitted contribution back: the blue dashed line is the straight-line effect the model assumes, the red LOWESS curve is what the data say. Where they part, the effect is not linear.
""")
code(r"""
fit_dq = smf.ols("y ~ x + z + habitat", dq).fit()

mc.partial_residual_plot(fit_dq);
""")
md(r"""
The red curve bends away from the straight line for x (the missing x² term), while z and habitat look fine. An **added-variable plot**, as R's `car::avPlots()`, shows each coefficient as the slope of a scatter plot after removing the other predictors from both the response and that predictor, which makes the observations driving a coefficient easy to spot. The axes read `y | others` and `x | others`: what is left of the response and of that predictor after regressing each on all the *other* predictors in the model:
""")
code(r"""
mc.added_variable_plot(lm);
""")
md(r"""
In the straight-line model from above, observation 119 sits far right on its own and pulls the slope of x down.

## 16. Collinearity: `vif()`

When predictors are strongly correlated, their coefficients get large standard errors and can swing between samples. The variance inflation factor (VIF) says how much each coefficient's variance is inflated by its correlation with the other predictors. A factor or other term with several coefficients gets one generalized VIF (GVIF); the column `GVIF^(1/(2*Df))`, squared, puts it on the VIF scale. Rules of thumb: below 5 is fine, 5 to 10 moderate, above 10 high. The numbers match R's `car::vif`.

Here temperature is largely determined by elevation:
""")
code(r"""
rng = np.random.default_rng(115)
dv = pd.DataFrame({"elevation": rng.uniform(0, 2, 300),
                   "rain": rng.normal(size=300),
                   "habitat": rng.choice(["forest", "grass", "wetland"], 300)})
dv["temperature"] = 15 - 6 * dv.elevation + rng.normal(0, 0.8, 300)
dv["y"] = 2 + 0.5 * dv.temperature + 0.3 * dv.rain + rng.normal(size=300)

fit_v = smf.ols("y ~ elevation + temperature + rain + habitat", dv).fit()

mc.vif(fit_v, plot=True)
""")
md(r"""
Elevation and temperature carry largely the same information, so both have a VIF above 10; rain and habitat are unaffected. Dropping one of the pair (or combining them) fixes it:
""")
code(r"""
fit_v2 = smf.ols("y ~ temperature + rain + habitat", dv).fit()

mc.vif(fit_v2)
""")
md(r"""
`vif()` works for linear models and GLMs, fitted with formulas or arrays. It uses the correlations of the coefficient estimates, so GLM weights are taken into account.

**Condition indices** (Belsley, Kuh & Welsch) look at the whole design matrix, intercept included. Each row is one dimension of the data; a condition index above 30 (10 to 30 moderate) with two or more variance proportions above 0.5 shows which coefficients are entangled:
""")
code(r"""
mc.condition_indices(fit_v).round(3)
""")
md(r"""
The last dimension has a condition index of about 47 and holds almost all the variance of the intercept, elevation and temperature: the three move together, because temperature is nearly a straight-line function of elevation.

## 17. Autocorrelation: `autocorr_plot()`

### Time series: lm vs GLSAR

A linear model fitted to a time series ignores the dependence between neighbouring time points. Neither a GAM (which handles the mean structure) nor a GLS (which handles the covariance structure) is used, so the residuals stay autocorrelated. `autocorr_plot()` shows the **ACF** and **PACF** of the residuals side by side. The blue dashed lines are ±1.96/√n, and bars outside them are red. `time=` sorts the observations by time first.
""")
code(r"""
rng = np.random.default_rng(109)
T = 300
x_t = rng.uniform(-1, 1, T)
e_t = np.zeros(T)
for t in range(1, T):
    e_t[t] = 0.7 * e_t[t - 1] + rng.normal()      # AR(1) errors
y_t = 1 + 2 * x_t + e_t
ts = pd.DataFrame({"time": np.arange(T), "x": x_t, "y": y_t})
mc.autocorr_plot(smf.ols("y ~ x", ts).fit(), time=ts.time, title="lm on AR(1) data");
""")
md(r"""
The ACF decays slowly and the PACF has one large spike at lag 1: the signature of AR(1) errors. A GLSAR(1) model fits that correlation. For GLS and GLSAR, `normalise=True` (the default) uses the **normalized residuals**, like R's `resid(fit, type = "normalized")`, so the plot shows whether the fitted correlation structure removed the autocorrelation:
""")
code(r"""
glsar_t = sm.GLSAR(y_t, sm.add_constant(x_t), rho=1).iterative_fit(maxiter=10)
mc.autocorr_plot(glsar_t, title="GLSAR(1), normalise=True");
""")
code(r"""
mc.autocorr_plot(glsar_t, normalise=False, title="GLSAR(1), normalise=False: raw residuals");
""")
md(r"""
With `normalise=False` the raw GLSAR residuals still show the AR(1) pattern: the model describes the correlation, it does not remove it from the raw residuals.

### Spatial data: variograms

`variogram=True` adds the empirical semivariogram of the residuals against distance. It needs projected coordinates in `coords=`: distances are Euclidean, so use linear units such as metres or kilometres, not longitude and latitude in degrees (project those first, for example with `pyproj` or `geopandas`). Without `method=` both the spherical and exponential models are fitted and drawn (a 2 × 2 figure). The grey band is a **permutation envelope**: the residuals are shuffled over the locations 99 times, which destroys any spatial pattern. Points inside the band are compatible with no spatial autocorrelation. Points below it at short distances mean nearby residuals are more alike than chance.
""")
code(r"""
rng = np.random.default_rng(3)
m = 250
xy = rng.uniform(0, 10, size=(m, 2))
z_sp = np.linalg.cholesky(np.exp(-cdist(xy, xy) / 1.5) + 1e-8 * np.eye(m)) @ rng.normal(size=m)
sp = pd.DataFrame({"x_km": xy[:, 0], "y_km": xy[:, 1], "x": rng.normal(size=m)})
sp["y"] = 1 + sp.x + z_sp + 0.3 * rng.normal(size=m)

fig = mc.autocorr_plot(smf.ols("y ~ x", sp).fit(), variogram=True,
                       coords=sp[["x_km", "y_km"]], seed=1,
                       title="lm on spatially autocorrelated data")
""")
md(r"""
**Reading a variogram.** The *nugget* is the semivariance at distance 0 (measurement noise and very short-range variation). The *sill* is the level where the curve flattens, close to the residual variance. The *range* is the distance at which it flattens: residuals further apart than this are effectively independent. For the exponential model the reported range is the practical range (95% of the sill). The fitted numbers are in `fig.variogram`:
""")
code(r"""
pd.DataFrame(fig.variogram.fits).round(3)
""")
md(r"""
Pick one model with `method="spherical"` or `method="exponential"`; `envelope=False` turns the band off. Passing `method` without `variogram=True` is an error, because `variogram` is `False` by default.
""")
code(r"""
mc.autocorr_plot(smf.ols("y ~ x", sp).fit(), variogram=True, method="spherical",
                 coords=(sp["x_km"], sp["y_km"]), seed=1, title="Spherical model only");
""")
md(r"""
`mc.residual_variogram(residuals, coords, method, n_perm=99)` returns the binned semivariances, the fitted models and the envelope without plotting.

### Spatial data: the correlogram

`correlogram=True` adds the spatial correlogram: Moran's I of the residuals in each distance class, the same measure as R's `ncf::correlog()`. Moran's I is a correlation: near the dashed line E[I] = −1/(n−1) means no autocorrelation at that distance, positive means residuals that far apart are alike. Each class is tested by permutation, and the red points have p < 0.05. Here the residuals are significantly positively autocorrelated up to about 2 km, and Moran's I falls towards zero beyond that:
""")
code(r"""
fig = mc.autocorr_plot(smf.ols("y ~ x", sp).fit(), correlogram=True,
                       coords=sp[["x_km", "y_km"]], seed=1, title="Correlogram")
pd.DataFrame({"distance": fig.correlogram.distance, "Moran's I": fig.correlogram.moran_i,
              "p": fig.correlogram.p_value}).round(3).head(6)
""")
md(r"""
`variogram=True, correlogram=True` draws both models and the correlogram in one figure. `mc.residual_correlogram(residuals, coords, n_perm=99)` returns the numbers without plotting.

## 19. Formal tests: `model_tests()` and `numerical_checks()`

The plots show *how* an assumption fails; the tests give a p-value for *whether* it does. `mc.model_tests(fit)` runs the standard tests for a linear model in one table, with R's `lmtest` defaults (and the same numbers):

| Test | Checks |
|---|---|
| Breusch-Pagan, White | non-constant variance |
| Goldfeld-Quandt | variance increasing along `order_by=` |
| RESET | wrong functional form |
| Shapiro-Wilk | normal residuals |
| Durbin-Watson, Breusch-Godfrey, Ljung-Box | autocorrelation, in the order of `time=` |
| Runs | non-random order of the residual signs |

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
DataFrame has been sorted, filtered or merged.

**Which tests for which model.** The tests check the assumptions *of the model you fitted*. A linear model assumes normal errors with constant variance, so all of them apply. A GLM does not: its variance is meant to change with the mean and its residuals are not meant to be normal, so Breusch-Pagan, White, Goldfeld-Quandt and Shapiro-Wilk would flag a correctly specified GLM, and RESET, Durbin-Watson and Breusch-Godfrey are derived for least squares. For GLMs only the tests without distributional assumptions on the residuals are run (Ljung-Box and the runs test, on the deviance residuals). That is not a gap: those assumptions are simply not part of a GLM.

**Durbin-Watson p-value.** The null distribution of DW depends on the design matrix, not only on n and the number of predictors (which is why printed tables give only bounds). For n < 100 the p-value is computed for the actual design: DW is a ratio of quadratic forms, and its distribution function is evaluated by numerical integration (Imhof's method; R's lmtest uses Farebrother's algorithm for the same quantity, and the two agree to about 1e-6). From n = 100 a normal approximation with the exact mean and variance for this design is used, as in R. The `checks` column says which was used.

**Runs test.** Counts the runs of positive and negative residuals in `time` order. Too few runs (long stretches of one sign) point to autocorrelation or a missed trend, too many to alternation. It only assumes that the signs are in random order under the null hypothesis, uses a normal approximation to the null distribution of the number of runs (as `tseries::runs.test`, fine with about 10 or more residuals of each sign). Because it uses only the signs, it is less sensitive to the magnitude of individual residuals than tests based on residual autocorrelation.

Here the time-series model from section 18 and the model with the missing x² term:
""")
code(r"""
mc.model_tests(smf.ols("y ~ x", ts).fit(), time=ts.time).round(4)
""")
code(r"""
mc.model_tests(fit_dq, order_by=dq.x).round(4)
""")
md(r"""
The AR(1) errors show up in Durbin-Watson, Breusch-Godfrey, Ljung-Box and the runs test; the missing x² term in RESET (and White, whose squared terms pick up the curvature). With very large samples every test becomes significant for tiny departures, so read them together with the plots.

`mc.numerical_checks(fit)` reports whether the fit converged, whether the design matrix has full rank (otherwise some coefficients are not identified, `NA` in R) and its condition number; `model_tests()` warns about any problem it finds.
""")
code(r"""
mc.numerical_checks(fit_v)
""")
md(r"""
## 20. Binary models: `binary_diagnostics()`

Classic residual plots are hard to read for 0/1 data. `mc.binary_diagnostics(fit)` checks a logistic or probit model another way:

* **Calibration plot**: observations are binned by fitted probability; in a well calibrated model the observed share of 1s in each bin lies on the dashed diagonal, the line of perfect calibration.
* **Calibration intercept and slope**: a logistic regression of y on the logit of the fitted probabilities. Intercept 0 means the probabilities are right on average; slope below 1 means they are too extreme (typical of overfitting), above 1 too timid. For a logistic model checked on its own data they are 0 and 1 by construction, so they matter most on new data.
* **Brier score**: mean squared error of the probabilities, compared with always predicting the overall share of 1s. It mixes calibration and discrimination.
* **Hosmer-Lemeshow test** of the same bins (as `ResourceSelection::hoslem.test`, 10 groups). Use it with care and never as the only measure of calibration: the result depends on the number of bins and where their edges fall, it has little power in small samples and flags trivial differences in large ones.
* **Separation**: fitted probabilities at 0 or 1, where the coefficients run off to infinity.

Here the true effect of x is curved, but the model is a straight line on the logit scale:
""")
code(r"""
rng = np.random.default_rng(116)
db = pd.DataFrame({"x": rng.normal(size=400)})
db["y"] = rng.binomial(1, 1 / (1 + np.exp(-(-0.5 + 1.2 * db.x + 0.8 * db.x**2))))

logit_lin = smf.logit("y ~ x", db).fit(disp=0)

mc.binary_diagnostics(logit_lin)
""")
code(r"""
logit_quad = smf.logit("y ~ x + I(x**2)", db).fit(disp=0)

mc.binary_diagnostics(logit_quad)
""")
md(r"""
The straight-line model misses the curve: the lowest bin sits above the diagonal, the middle bins below it, and Hosmer-Lemeshow is clearly significant; with the x² term the points follow the diagonal and the Brier score drops.

""")
md(r"""
## 21. Comparing models: `compare_performance()`

`mc.compare_performance(m1, m2, ...)` puts several fitted models side by side, like `performance::compare_performance()` in R: AIC, AICc and BIC with their weights (the probability that each model is the best of the set), R², RMSE and Sigma, plus family-specific measures. The models can be of the same kind or not; a measure a model doesn't have is left empty. Model names are taken from the variable names.
""")
code(r"""
rng = np.random.default_rng(221)
dc = pd.DataFrame({"x": rng.normal(size=200), "z": rng.normal(size=200),
                   "g": rng.choice(["a", "b", "c"], size=200)})
dc["y"] = 1 + 0.8 * dc.x + 0.4 * dc.x**2 + 0.3 * (dc.g == "b") + rng.normal(scale=0.7, size=200)

lm_a = smf.ols("y ~ x", dc).fit()
lm_b = smf.ols("y ~ x + I(x**2)", dc).fit()
lm_c = smf.ols("y ~ x + I(x**2) + g + z", dc).fit()

mc.compare_performance(lm_a, lm_b, lm_c)
""")
md(r"""
`rank=True` rescales each measure to 0-1 (best = 1), averages them into a `Performance_Score` and sorts the models, best first. The raw AIC and BIC are replaced by their weights:
""")
code(r"""
mc.compare_performance(lm_a, lm_b, lm_c, rank=True)
""")
md(r"""
For count models the table adds the **Dispersion** ratio (Pearson χ² / residual df, about 1 when the variance matches the model) and proper scoring rules; for binary models it adds **Accuracy**, **AUC**, Tjur's R², log loss and the percentage correctly predicted. Here a Poisson and a negative binomial model of overdispersed counts:
""")
code(r"""
rng = np.random.default_rng(222)
cnt = pd.DataFrame({"x": rng.normal(size=300)})
cnt["y"] = rng.negative_binomial(2, 2 / (2 + np.exp(1 + 0.5 * cnt.x)))

poisson_fit = smf.poisson("y ~ x", cnt).fit(disp=0)
negbin_fit = smf.negativebinomial("y ~ x", cnt).fit(disp=0)

mc.compare_performance(poisson_fit, negbin_fit, rank=True)
""")
md(r"""
The warning only notes that the two model classes differ, which is the point here. The Poisson model's dispersion is far above 1 and all the AIC weight goes to the negative binomial model.

Bayesian models are compared through their pointwise log-likelihood (an ArviZ `InferenceData` with a `log_likelihood` group, or a draws × observations array): the table then shows ELPD, LOOIC (PSIS-LOO, as R's `loo`) and WAIC, with stacking weights for LOOIC.
""")
md(r"""
## 21. Simulation-based residuals: `simulate_residuals()`

For count, binary and mixed models, classic residuals have patterns even when the model is right, which makes them hard to read. Simulation-based residuals avoid this:

1. simulate many new data sets from the fitted model (250 by default);
2. for each observation, find where the observed value falls among its simulated values;
3. that position, between 0 and 1, is the **scaled residual**.

If the model is correct, the scaled residuals are uniform between 0 and 1, whatever the response distribution. The method is that of the R package [DHARMa](https://CRAN.R-project.org/package=DHARMa) by Florian Hartig (pyModelChecks follows version 0.5.1; it is an independent implementation, so results can differ from R). Please cite DHARMa when you use these functions.

### Overdispersion: Poisson vs negative binomial

`mc.example_data()` simulates data with known problems. Here the counts are overdispersed, so a Poisson GLM is wrong:
""")
code(r"""
d = mc.example_data(sample_size=250, overdispersion=1.5, family="poisson", seed=123)

pois = smf.glm("observedResponse ~ Environment1", data=d,
               family=sm.families.Poisson()).fit()
res_pois = mc.simulate_residuals(pois, seed=1)
mc.simulated_residual_plot(res_pois)
plt.show()
""")
md(r"""
Left: the QQ plot of the scaled residuals against the uniform distribution, with the uniformity (KS), dispersion and outlier tests. Right: residuals against the rank-transformed predictions, with the 0.25, 0.5 and 0.75 quantile curves, red where they deviate. Here everything is red: the residuals pile up at 0 and 1, the typical sign of overdispersion. The dispersion test confirms it:
""")
code(r"""
mc.dispersion_test(res_pois)
""")
md(r"""
A negative binomial model allows extra variance:
""")
code(r"""
nb = smf.negativebinomial("observedResponse ~ Environment1", data=d).fit(disp=0)
res_nb = mc.simulate_residuals(nb, seed=1)
mc.simulated_residual_plot(res_nb)
plt.show()
""")
md(r"""
The QQ plot and the quantile curves are fine now. The dispersion test is still mildly significant: `example_data()` creates the overdispersion with log-normal noise, which a negative binomial distribution only approximates. A small, significant deviation like this is common; judge it by its size (here a dispersion ratio of about 2.6 instead of about 60 for the Poisson model) and by the plots.
""")
md(r"""
### All standard tests at once

`mc.residual_tests(res)` runs the uniformity, dispersion, outlier and zero-inflation tests and draws the plot. Each test is also available on its own, for example `mc.zero_inflation_test(res)` or `mc.outlier_test(res)`.
""")
code(r"""
_ = mc.residual_tests(res_nb, plot=False)
""")
md(r"""
### Zero-inflation

Data with extra zeros, fitted with a plain Poisson model. The zero-inflation test compares the observed number of zeros with the simulated ones:
""")
code(r"""
dz = mc.example_data(sample_size=300, zero_inflation=0.4, family="poisson", seed=7)
pois_z = smf.glm("observedResponse ~ Environment1", data=dz,
                 family=sm.families.Poisson()).fit()
zi = mc.zero_inflation_test(mc.simulate_residuals(pois_z, seed=1), plot=True)
plt.show()
zi
""")
md(r"""
### Mixed models

Grouped data with a random intercept. A GLM that ignores the groups is overdispersed; residuals against the group show which groups are off. `MixedLM` and `BinomialBayesMixedGLM` / `PoissonBayesMixedGLM` are simulated conditionally on the fitted random effects by default, as in DHARMa; `conditional=False` simulates new random effects.
""")
code(r"""
dg = mc.example_data(sample_size=300, family="gaussian", num_groups=10,
                     random_effect_variance=2, seed=3)
lm_g = smf.ols("observedResponse ~ Environment1", data=dg).fit()
res_lm = mc.simulate_residuals(lm_g, seed=1)
mc.simulated_residual_vs_plot(res_lm, form=dg["group"])
plt.show()
""")
code(r"""
mm = smf.mixedlm("observedResponse ~ Environment1", data=dg, groups=dg["group"]).fit()
res_mm = mc.simulate_residuals(mm, seed=1)
mc.simulated_residual_plot(res_mm)
plt.show()
""")
md(r"""
### Temporal autocorrelation

The Nile flow, fitted with a straight line over time: the Durbin-Watson test on the scaled residuals finds autocorrelation. The ACF and PACF panels show the spikes beyond the 95% bounds in red. The PACF has a single red spike at lag 1, the signature of AR(1) errors.
""")
code(r"""
from statsmodels.datasets import nile

nile_df = nile.load_pandas().data.rename(columns={"volume": "flow"})
nile_df["time"] = np.arange(len(nile_df))

lm_nile = smf.ols("flow ~ time", data=nile_df).fit()
mc.temporal_autocorrelation_test(mc.simulate_residuals(lm_nile, seed=1),
                                 time=nile_df["time"], plot=True)
plt.show()
""")
md(r"""
A model with AR(1) errors (`GLSAR`) accounts for it. For models with correlated errors, the residuals are **rotated** with the fitted covariance before the test, so that they are independent if the model is right:
""")
code(r"""
X = sm.add_constant(nile_df["time"].to_numpy(float))
ar1 = sm.GLSAR(nile_df["flow"].to_numpy(float), X, rho=1).iterative_fit(maxiter=100)
mc.temporal_autocorrelation_test(mc.simulate_residuals(ar1, seed=1),
                                 time=nile_df["time"], plot=True)
plt.show()
""")
md(r"""
### Spatial autocorrelation

Moran's I on the scaled residuals, with a map of the scaled residuals (red for residuals near 0, blue for residuals near 1). Neighbouring points with the same colour mean spatial autocorrelation:
""")
code(r"""
rng = np.random.default_rng(21)
n = 150
xy = rng.uniform(0, 10, size=(n, 2))
field = np.linalg.cholesky(np.exp(-cdist(xy, xy) / 2) + 1e-8 * np.eye(n)) @ rng.normal(size=n)
ds = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "z": rng.normal(size=n)})
ds["resp"] = 1 + 0.5 * ds.z + field + rng.normal(scale=0.3, size=n)

lm_s = smf.ols("resp ~ z", data=ds).fit()
mc.spatial_autocorrelation_test(mc.simulate_residuals(lm_s, seed=1),
                                x=ds.x, y=ds.y, plot=True)
plt.show()
""")
md(r"""
### Your own simulations

For models pyModelChecks cannot simulate from, such as Bayesian models, pass the simulations yourself: an (n, n_sim) array, for example posterior predictive draws.
""")
code(r"""
mu = pois.predict()
rng = np.random.default_rng(5)
sims = rng.poisson(mu[:, None], size=(len(mu), 250))
res_own = mc.create_simulated_residuals(sims, d["observedResponse"], mu,
                                        integer_response=True)
mc.dispersion_test(res_own)
""")
md(r"""
# Cheat sheet

| Question | Function |
|---|---|
| Classic R-style plots for lm / glm | `mc.model_plot(fit)` |
| Which rows are unusual? | `fig.flagged` or `mc.flagged_points(fit)` |
| The numbers behind the plots | `mc.model_diagnostics(fit)` |
| Residuals vs each predictor | `mc.predictor_plot(fit)` |
| Are predictors too correlated? | `mc.vif(fit, plot=True)` |
| Which coefficients are entangled? | `mc.condition_indices(fit)` |
| Which observations change the estimates? | `mc.influence_measures(fit)`, `mc.influence_plot(fit)`, `mc.dfbetas_plot(fit)` |
| Is an effect linear? | `mc.partial_residual_plot(fit)`, `mc.added_variable_plot(fit)` |
| Formal tests of the assumptions | `mc.model_tests(fit, time=..., order_by=...)` |
| Did the fit converge, is it well conditioned? | `mc.numerical_checks(fit)` |
| Logistic / probit models | `mc.binary_diagnostics(fit)` |
| Which of several models fits best? | `mc.compare_performance(m1, m2, m3, rank=True)` |
| Temporal autocorrelation | `mc.autocorr_plot(fit, time=...)` |
| Spatial autocorrelation | `mc.autocorr_plot(fit, variogram=True, coords=...)` |
| Variogram numbers without a plot | `mc.residual_variogram(residuals, coords, method)` |
| Spatial correlogram (Moran's I by distance) | `mc.autocorr_plot(fit, correlogram=True, coords=...)` |

**Simulation-based residuals** (method of the R package DHARMa)

| Question | Function |
|---|---|
| Is my GLM / mixed model / GAM OK overall? | `res = mc.simulate_residuals(fit)` then `mc.simulated_residual_plot(res)` |
| Uniform residuals? | `mc.uniformity_test(res)`, `mc.uniform_qq_plot(res)` |
| More (or less) variance than the model allows? | `mc.dispersion_test(res)` |
| Too many zeros? | `mc.zero_inflation_test(res)` |
| Observations outside all simulations? | `mc.outlier_test(res)` |
| Wrong functional form or changing spread? | `mc.quantile_test(res, predictor=x)`, `mc.simulated_residual_vs_plot(res, form=x)` |
| Problems within groups or factor levels? | `mc.categorical_test(res, group)`, `mc.recalculate_residuals(res, group=group)` |
| All standard tests at once | `mc.residual_tests(res)` |
| Temporal autocorrelation | `mc.temporal_autocorrelation_test(res, time=t, plot=True)` |
| Spatial autocorrelation | `mc.spatial_autocorrelation_test(res, x=x, y=y, plot=True)` |
| Phylogenetic autocorrelation | `mc.phylogenetic_autocorrelation_test(res, correlation_matrix)` |
| My own statistic | `mc.generic_test(res, function)` |
| My own simulations or a Bayesian model | `mc.create_simulated_residuals(sims, observed, fitted)` |
| Test data with known problems | `mc.example_data(...)` |

A significant test says the model and the data disagree; whether that matters depends on your question and the size of the effect. With large data sets tiny deviations become significant, so always look at the plots too.
""")

# number the "## N." headings in order
k = -1
for c in C:
    if c.cell_type == "markdown":
        def renum(mt):
            global k
            k += 1
            return f"## {k}."
        c.source = re.sub(r"^## \d+[a-z]?\.", renum, c.source, flags=re.M)
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "examples/pymodelchecks_tutorial.ipynb")
print(f"wrote examples/pymodelchecks_tutorial.ipynb ({len(C)} cells, {k} numbered sections)")
