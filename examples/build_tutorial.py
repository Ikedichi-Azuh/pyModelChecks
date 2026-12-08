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
# pyModelChecks tutorial: classic regression diagnostics in Python

This notebook walks through everything pyModelChecks does, with worked examples:

* `model_plot()`: R-style diagnostic plots for linear models and GLMs
* `flagged_points()`: the observations those plots point to
* `predictor_plot()`: residuals against each predictor
* `autocorr_plot()`: ACF, PACF and variograms for temporal and spatial autocorrelation

These are classic diagnostics: they use the usual residuals of the fitted model, and nothing is simulated. They work for OLS, WLS, GLS, GLSAR, GLMs and the discrete count/binary models, fitted with formulas or with arrays. For simulation-based (DHARMa) residuals, see the pyDHARMa tutorial; `predictor_plot()` and `autocorr_plot()` also accept those, and a few cells below use them.

At the end there is a cheat sheet.
""")
md(r"""
## 0. Setup

```python
%pip install pymodelchecks-0.1.0-py3-none-any.whl
%pip install pydharma-0.1.0-py3-none-any.whl     # for the cells that use DHARMa residuals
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
import pydharma as dh          # only needed for the DHARMa-residual examples

print("pyModelChecks", mc.__version__, "| pyDHARMa", dh.__version__)
# Reproducibility: every cell that draws random numbers starts with its own
# seeded generator, and every call that simulates or permutes gets seed=.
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

1. **Residuals vs Fitted.** Raw residuals on their own scale, with a red lowess line. A curve means a wrong functional form.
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
| `cook_ylim` | top of the Cook's distance axis (default 0.4); `None` fits the largest value |
| `id_n` | number of labelled points per panel (default 3) |
| `figsize`, `title` | figure size and title |
""")
code(r"""
mc.model_plot(lm, qq_line="45", linetype="solid", ylim=None, cook_ylim=None, id_n=5,
              title="Same model: 45° Q-Q line, axes fitted to all points");
""")
md(r"""
For a GLM the x-axis is the linear predictor and the residuals are deviance residuals, as in R. The array interface (`sm.GLM(y, X)`) gives the same numbers, with observations labelled 0 to n−1:
""")
code(r"""
rng = np.random.default_rng(102)
d_od = pd.DataFrame({"Environment1": rng.uniform(-1, 1, 300)})
mu_od = np.exp(1 + d_od.Environment1)
d_od["observedResponse"] = rng.negative_binomial(1.5, 1.5 / (1.5 + mu_od))   # overdispersed counts
fit_od = smf.glm("observedResponse ~ Environment1", data=d_od, family=sm.families.Poisson()).fit()
mc.model_plot(fit_od, title="Poisson GLM on overdispersed data (formula)")
X_od = sm.add_constant(d_od.Environment1.to_numpy())
fit_od_arr = sm.GLM(d_od.observedResponse.to_numpy(), X_od, family=sm.families.Poisson()).fit()
np.allclose(mc.model_diagnostics(fit_od).cooks_distance,
            mc.model_diagnostics(fit_od_arr).cooks_distance)
""")
md(r"""
For count and binary data the simulation-based residuals of pyDHARMa are usually easier to read: these classic residuals have uneven spread by nature.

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

## 15. Residuals vs each predictor: `predictor_plot()`

One panel per predictor, with a lowess line. A curve in one panel is the quickest sign of a missing term. Factors and other predictors with at most five distinct values get box plots per level.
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
The U shape in the x panel disappears once the x² term is in the model. Predictors come from the formula, or from the non-constant columns of the design matrix for array fits. `predictor_plot()` also takes a DHARMa result from pyDHARMa, which works for any model; then the y-axis is the scaled residual with dashed lines at 0.25, 0.5 and 0.75. Here a Poisson GLM misses a quadratic effect:
""")
code(r"""
rng = np.random.default_rng(114)
dp = pd.DataFrame({"x": rng.uniform(-1, 1, 400)})
dp["count"] = rng.poisson(np.exp(0.5 + 0.5 * dp.x + dp.x**2))
res_q = dh.simulate_residuals(smf.glm("count ~ x", dp, family=sm.families.Poisson()).fit(), seed=1)
mc.predictor_plot(res_q, title="Poisson GLM with a missing quadratic term, DHARMa residuals");
""")
md(r"""
Use `X=` to pass the predictors yourself, for pyGAM or external simulations: `mc.predictor_plot(res, X=df[["x", "z"]])`.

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

`variogram=True` adds the empirical semivariogram of the residuals against distance. It needs the coordinates in `coords=`. Without `method=` both the spherical and exponential models are fitted and drawn (a 2 × 2 figure). The grey band is a **permutation envelope**: the residuals are shuffled over the locations 99 times, which destroys any spatial pattern. Points inside the band are compatible with no spatial autocorrelation. Points below it at short distances mean nearby residuals are more alike than chance.
""")
code(r"""
rng = np.random.default_rng(3)
m = 250
xy = rng.uniform(0, 10, size=(m, 2))
z_sp = np.linalg.cholesky(np.exp(-cdist(xy, xy) / 1.5) + 1e-8 * np.eye(m)) @ rng.normal(size=m)
sp = pd.DataFrame({"lon": xy[:, 0], "lat": xy[:, 1], "x": rng.normal(size=m)})
sp["y"] = 1 + sp.x + z_sp + 0.3 * rng.normal(size=m)

fig = mc.autocorr_plot(smf.ols("y ~ x", sp).fit(), variogram=True,
                       coords=sp[["lon", "lat"]], seed=1,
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
                 coords=(sp["lon"], sp["lat"]), seed=1, title="Spherical model only");
""")
md(r"""
### DHARMa residuals in `autocorr_plot()`

Pass a DHARMa result from pyDHARMa to check autocorrelation for any model, here a Poisson GLM with a spatially correlated effect. The scaled residuals are mapped to the normal scale first.
""")
code(r"""
rng = np.random.default_rng(121)
z_c = np.linalg.cholesky(np.exp(-cdist(xy, xy) / 1.5) + 1e-8 * np.eye(m)) @ rng.normal(size=m)
sp["count"] = rng.poisson(np.exp(0.5 + 0.5 * sp.x + 0.6 * z_c))
res_sp = dh.simulate_residuals(smf.glm("count ~ x", sp, family=sm.families.Poisson()).fit(), seed=1)
mc.autocorr_plot(res_sp, variogram=True, method="exponential",
                 coords=sp[["lon", "lat"]], seed=1);
""")
md(r"""
`mc.residual_variogram(residuals, coords, method, n_perm=99)` returns the binned semivariances, the fitted models and the envelope without plotting.

# Cheat sheet

| Question | Function |
|---|---|
| Classic R-style plots for lm / glm | `mc.model_plot(fit)` |
| Which rows are unusual? | `fig.flagged` or `mc.flagged_points(fit)` |
| The numbers behind the plots | `mc.model_diagnostics(fit)` |
| Residuals vs each predictor | `mc.predictor_plot(fit)` (or a pyDHARMa result) |
| Are predictors too correlated? | `mc.vif(fit, plot=True)` |
| Temporal autocorrelation | `mc.autocorr_plot(fit, time=...)` |
| Spatial autocorrelation | `mc.autocorr_plot(fit, variogram=True, coords=...)` |
| Variogram numbers without a plot | `mc.residual_variogram(residuals, coords, method)` |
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
