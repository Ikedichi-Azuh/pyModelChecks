# Formal tests: `model_tests()` and `numerical_checks()`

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
