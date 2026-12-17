# Classical diagnostics

Classical diagnostics use the usual residuals of the fitted model; nothing
is simulated. They follow the conventions of R: `plot()` for `lm` and `glm`,
`rstandard()`, `rstudent()`, `cooks.distance()`, `influence.measures()`,
`car` and `lmtest`. They work for statsmodels OLS, WLS, GLS, GLSAR, GLMs and
the discrete count and binary models, fitted with formulas or with arrays.

| Question | Function | Page |
|---|---|---|
| Do the residuals look right? | `mc.model_plot(fit)` | [Diagnostic plots](model_plot.md) |
| Which observations are unusual? | `mc.flagged_points(fit)` | [Diagnostic plots](model_plot.md#flagged-observations-flagged_points) |
| Is a predictor's effect curved? | `mc.predictor_plot(fit)` | [Residuals vs each predictor](predictor_plot.md) |
| Are the residuals autocorrelated in time or space? | `mc.autocorr_plot(fit)` | [Autocorrelation](autocorrelation.md) |
| Which observations change the estimates? | `mc.influence_measures(fit)`, `mc.dfbetas_plot(fit)` | [Influence](influence.md) |
| Is each effect linear? | `mc.partial_residual_plot(fit)`, `mc.added_variable_plot(fit)` | [Shape of each effect](effects.md) |
| Are the predictors too correlated? | `mc.vif(fit)`, `mc.condition_indices(fit)` | [Collinearity](collinearity.md) |
| Formal tests of the assumptions | `mc.model_tests(fit)`, `mc.numerical_checks(fit)` | [Formal tests](tests.md) |
| Logistic and probit models | `mc.binary_diagnostics(fit)` | [Binary models](binary.md) |
| Which of several models fits best? | `mc.compare_performance(m1, m2, rank=True)` | [Comparing models](compare.md) |

For count, binary and mixed models, classical residuals have patterns even
when the model is right. There, [simulation-based residuals](simulated.md)
are easier to read.

```{toctree}
:maxdepth: 1

model_plot
predictor_plot
autocorrelation
influence
effects
collinearity
tests
binary
compare
r_comparison
```
