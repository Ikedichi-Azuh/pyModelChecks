# Residuals vs each predictor: `predictor_plot()`

`mc.predictor_plot(fit)` plots the residuals against every predictor in
the model, one panel each, with a LOWESS smoother. A curve in one panel is
the quickest sign of a missing quadratic term or a wrong functional form.
Predictors with at most five distinct values (factors, dummies) get box
plots per level.
The smoother works as in `model_plot()`: by default (`smooth="robust"`)
influential observations are left out of the red line and drawn in red.

:::{image} ../predictor_plot.png
:alt: predictor_plot showing a U shape in x
:class: pmc-figure
:::

```python
fit = smf.ols("y ~ x + z + C(group)", df).fit()
mc.predictor_plot(fit)                  # standardized residuals vs x, z and group
mc.predictor_plot(fit, X=df[["x"]])     # only the predictors you pass
```

The predictors come from the formula, or from the non-constant columns of
the design matrix for array fits, or from `X=`.
