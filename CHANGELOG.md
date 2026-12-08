# Changelog

## 0.1.0 (unreleased)

First release. These functions were developed as part of pyDHARMa and moved
here, so that pyDHARMa can stay the Python version of R DHARMa.

- `model_plot()` draws classic 2×3 diagnostics without simulation: residuals vs fitted, Q-Q (with `qq_line` and `linetype` options), scale-location, studentized residuals vs fitted with ±2 guide lines, residuals vs leverage, and Cook's distance by observation for OLS, WLS, GLS, GLSAR, GLM and discrete models. `model_diagnostics()` returns the underlying numbers.
- `autocorr_plot()` checks residual autocorrelation: ACF and PACF side by side (`time=`, `nlags=`), normalized residuals for GLS/GLSAR (`normalise=True` by default, like R's `resid(type = "normalized")`), and residual variograms with `variogram=True`, `method="spherical"`/`"exponential"` (both by default) and `coords=`. `residual_variogram()` returns the fitted nugget, sill and range.
- `predictor_plot()` plots residuals (classic or DHARMa) against each predictor, from the formula or the design matrix.
- `flagged_points()` (also `fig.flagged` from `model_plot()`) lists observations with |studentized residual| > 2, leverage > 2p/n or Cook's distance > 4/n.
- `vif()` gives variance inflation factors per model term, with the generalized VIF for factors, as R's `car::vif` (checked against it); `plot=True` adds a bar chart.
- `autocorr_plot()` accepts DHARMa results, and the variogram has a permutation envelope (`envelope=True`, `n_perm=99`).
- Checked against R 4.3 and gstat 2.1 (`tests/test_r_reference.py`). This found and fixed the leave-one-out dispersion of GLM studentized residuals for Gamma/Gaussian-type families, which now uses deviance residuals like R's `rstudent()`.
- Accepts pyDHARMa results (or any object with `scaled_residuals` and `simulated_response`) in `predictor_plot()` and `autocorr_plot()`; pyDHARMa itself is optional.
- Tutorial notebook `examples/pymodelchecks_tutorial.ipynb`.
- Licensed GPL-3.0-or-later.
