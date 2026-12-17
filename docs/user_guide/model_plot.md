# Diagnostic plots: `model_plot()`

For linear models and GLMs, `mc.model_plot(fit)` draws classic
diagnostics straight from the fitted model, in the spirit of
R's `plot()` for `lm` and `glm` fits. The figure has six panels in a 2×3
grid. Autocorrelation checks live in their own function,
[`autocorr_plot()`](autocorrelation.md).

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

:::{image} ../model_plot.png
:alt: model_plot of a linear model
:class: pmc-figure
:::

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


## Flagged observations: `flagged_points()`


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
