# Shape of each effect: `partial_residual_plot()` and `added_variable_plot()`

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
