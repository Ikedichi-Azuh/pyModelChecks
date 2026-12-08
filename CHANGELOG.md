# Changelog

## 0.1.0 (unreleased)

First release.

- `model_plot()` draws classic 2×3 diagnostics: residuals vs fitted, Q-Q (with `qq_line` and `linetype` options), scale-location, studentized residuals vs fitted with ±2 guide lines, residuals vs leverage, and Cook's distance by observation for OLS, WLS, GLS, GLSAR, GLM and discrete models. `model_diagnostics()` returns the underlying numbers.
- `autocorr_plot()` checks residual autocorrelation: ACF and PACF side by side (`time=`, `nlags=`), normalized residuals for GLS/GLSAR (`normalise=True` by default, like R's `resid(type = "normalized")`), and residual variograms with `variogram=True`, `method="spherical"`/`"exponential"` (both by default) and `coords=`. `residual_variogram()` returns the fitted nugget, sill and range.
- `predictor_plot()` plots standardized residuals against each predictor, from the formula or the design matrix.
- `flagged_points()` (also `fig.flagged` from `model_plot()`) lists observations with |studentized residual| > 2, leverage > 2p/n or Cook's distance > 4/n.
- `model_tests()` runs Breusch-Pagan, White, Goldfeld-Quandt, RESET, Shapiro-Wilk, Durbin-Watson (exact p-value for n < 100), Breusch-Godfrey and Ljung-Box with R's `lmtest` defaults; `numerical_checks()` reports convergence, rank deficiency, the condition number and separation.
- `influence_measures()` and `influence_plot()`: DFBETAS, DFFITS, COVRATIO and R's influence rules, as `influence.measures()`.
- `partial_residual_plot()` and `added_variable_plot()`, as `car::crPlots()` and `car::avPlots()`.
- `condition_indices()`: Belsley-Kuh-Welsch condition indices and variance-decomposition proportions.
- `binary_diagnostics()`: calibration plot, Hosmer-Lemeshow test, Brier score and separation check for logistic and probit models.
- `vif()` gives variance inflation factors per model term, with the generalized VIF for factors, as R's `car::vif` (checked against it); `plot=True` adds a bar chart.
- The variogram has a permutation envelope (`envelope=True`, `n_perm=99`).
- Checked against R 4.3 and gstat 2.1 (`tests/test_r_reference.py`). This found and fixed the leave-one-out dispersion of GLM studentized residuals for Gamma/Gaussian-type families, which now uses deviance residuals like R's `rstudent()`.
- Tutorial notebook `examples/pymodelchecks_tutorial.ipynb`.
- Licensed GPL-3.0-or-later.
