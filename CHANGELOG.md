# Changelog

## 0.2.2 (2026-12-22)

- `compare_performance()`: pyGAM models fitted to different data can be compared by passing `X` (and `y`, `weights`) as a dict keyed by model name.
- `compare_performance()` and `model_performance()` support GAMs: statsmodels `GLMGam` (before: treated as a GLM with every spline column counted as a parameter) and pyGAM models (pass `X=` and `y=`). Degrees of freedom are the effective degrees of freedom (+1 for an estimated scale) and `R2` is mgcv's adjusted R², as R's performance reports for `mgcv::gam`; values match R.
- `model_plot()`, `model_diagnostics()` and `flagged_points()` support GAMs. statsmodels `GLMGam` was accepted before but treated as an unpenalized GLM, which overstated leverage and Cook's distance; leverage now comes from the penalized hat matrix and Cook's distance uses the effective degrees of freedom, as mgcv does. pyGAM models (`LinearGAM`, `PoissonGAM`, `LogisticGAM`, `GammaGAM`, ...) are new: pass the fitting data, `model_plot(gam, X=X, y=y)`. Checked against mgcv's `influence.gam()` and `cooks.distance.gam()`.

## 0.2.1 (2026-12-17)

- New: `compare_performance()` compares several fitted models in one table, like R's `performance::compare_performance()`: AIC, AICc and BIC with their weights, R² (R²/adjusted for linear models, Tjur for logistic, Nagelkerke for other GLMs, Nakagawa's conditional and marginal R² and the ICC for MixedLM), RMSE, Sigma, log loss, PCP and scoring rules. Models can be of the same kind or not; missing measures are `NaN`. `rank=True` adds a `Performance_Score`. Additions to R: `Dispersion` (Pearson χ²/df) for count models, `Accuracy` and `AUC` for binary models. Bayesian models are compared through their pointwise log-likelihood (ArviZ `InferenceData`/`DataTree` or arrays) with ELPD, LOOIC (PSIS-LOO) and WAIC, also available as `psis_loo()` and `waic()`. `model_performance()` gives the measures for one model. Checked against performance 0.10.8 and loo 2.6.
- `compare_performance()` supports multinomial classification models (`MNLogit`, 3+ classes): AIC/BIC, McFadden's R² and adjusted R², RMSE, Sigma, log loss, accuracy and the Hand & Till multi-class AUC (matches R's `nnet::multinom` with performance and `pROC::multiclass.roc`).
- Fix: with few observations (for example n = 32) the quantile curves in the residual-vs-predicted plot could wiggle through the points, because the smoothness criterion preferred a near-interpolating curve. The smoother now allows at most one degree of freedom per 12 observations (at least a straight line), so small data sets give straight or gently curved lines, as qgam does in DHARMa. Larger data sets are unaffected.
- Scatter-type panels are square: `model_plot()`, `predictor_plot()`, `partial_residual_plot()`, `added_variable_plot()`, the calibration plot of `binary_diagnostics()`, and the variograms and correlogram of `autocorr_plot()` (as the simulated-residual plots already were). Default heights of the grid plots grow to match. In `model_plot()` the 4/n legend of the Cook's distance panel moved to the middle, clear of the labels at the top.
- New: spatial correlogram. `autocorr_plot(fit, correlogram=True, coords=...)` adds Moran's I of the residuals per distance class, with a permutation envelope and red points where the permutation p < 0.05; `residual_correlogram()` returns the numbers (`CorrelogramResult`). Moran's I matches R's spdep for every distance class.
- The temporal residual plot (`temporal_residual_plot()`, and `temporal_autocorrelation_test(..., plot=True)`) has a third panel with the partial autocorrelation function (PACF), with spikes beyond the 95% bounds in red, as in `autocorr_plot()`. The PACF matches R's `pacf()`. `pacf=False` gives the two-panel layout.
- PACF panels (here and in `autocorr_plot()`) now show lag 0, which is always 1 and never red, so the lag-1 spike can't be mistaken for lag 0. The 95% bounds apply from lag 1.
- In that plot, the Durbin-Watson test result is now centred below the panels, as it concerns the whole residual series, not only the ACF panel.

## 0.2.0 (2026-12-15)

- New: simulation-based (quantile) residuals in `pymodelchecks.simulated`, also available at the top level. `simulate_residuals()` simulates from a fitted model (statsmodels GLM, GLMGam, OLS/WLS, GLS, GLSAR, BetaModel, count, binary and zero-inflated models, MixedLM, Bayesian mixed GLMs, pyGAM, python-gls); `create_simulated_residuals()` takes your own simulations. Tests: `uniformity_test()`, `dispersion_test()`, `zero_inflation_test()`, `outlier_test()`, `quantile_test()`, `categorical_test()`, `temporal_autocorrelation_test()`, `spatial_autocorrelation_test()`, `phylogenetic_autocorrelation_test()`, `generic_test()` and `residual_tests()`. Plots: `simulated_residual_plot()`, `uniform_qq_plot()`, `simulated_residual_vs_plot()`, `simulated_residual_hist()`, `temporal_residual_plot()`, `spatial_residual_plot()`. The method follows the R package DHARMa (version 0.5.1); this is an independent implementation, see "Based on DHARMa" in the README.
- In the temporal residual plot, ACF spikes beyond the 95% bounds are red.
- Website with documentation and articles at https://ikedichi-azuh.github.io/pyModelChecks/ (Sphinx, built and published by the new Docs workflow): landing page, installation, getting started, classical and simulation-based diagnostics, the tutorial and an API reference.
- Tutorial: new section on simulation-based residuals, and their functions in the cheat sheet.
- README: new section "Using pyModelChecks from R" (reticulate setup for R Markdown and Quarto); the licence link now also works on PyPI.

## 0.1.2 (2026-12-09)

Found by comparing a Poisson and a negative binomial model with offset against R (`glm`, `glm.nb`, `car`, `tseries`):

- Discrete negative binomial models (`smf.negativebinomial`) now work in `influence_measures()`, `influence_plot()`, `dfbetas_plot()`, `partial_residual_plot()`, `added_variable_plot()` and `condition_indices()`, and give the same values as R's `glm.nb()`.
- Their studentized residuals are divided by the leave-one-out sigma, as R's `rstudent()` for `glm.nb`, and the outlier test uses the t distribution, as `car::outlierTest()` does for `glm.nb`.
- `model_tests()` uses deviance residuals for discrete negative binomial models (it used Pearson residuals).
- When the leave-one-out dispersion of an extreme GLM observation is negative, DFBETAS, DFFITS and COVRATIO are `NaN` for that observation, as in R (they were huge finite numbers).

## 0.1.1 (2026-12-09)

- README: images and links use full GitHub URLs, so the figures show on PyPI. No code changes.

## 0.1.0 (2026-12-09)

First release.

- `model_plot()` draws classic 2×3 diagnostics: residuals vs fitted, Q-Q (with `qq_line` and `linetype` options), scale-location, studentized residuals vs fitted with ±2 guide lines, residuals vs leverage, and Cook's distance by observation for OLS, WLS, GLS, GLSAR, GLM and discrete models. `model_diagnostics()` returns the underlying numbers.
- `autocorr_plot()` checks residual autocorrelation: ACF and PACF side by side (`time=`, `nlags=`), normalized residuals for GLS/GLSAR (`normalise=True` by default, like R's `resid(type = "normalized")`), and residual variograms with `variogram=True`, `method="spherical"`/`"exponential"` (both by default) and `coords=`. `residual_variogram()` returns the fitted nugget, sill and range.
- `predictor_plot()` plots standardized residuals against each predictor, from the formula or the design matrix.
- `flagged_points()` (also `fig.flagged` from `model_plot()`) lists observations with |studentized residual| > 2, leverage > 2p/n or Cook's distance > 4/n.
- `model_tests()` runs Breusch-Pagan, White, Goldfeld-Quandt, RESET, Shapiro-Wilk, Durbin-Watson (p-value for the actual design by Imhof's method for n < 100, normal approximation above), Breusch-Godfrey, Ljung-Box and a runs test, with R's defaults; WLS is tested on the transformed model and GLS and GLSAR on the whitened model; GLMs get only the tests that make no distributional assumption about the residuals; `numerical_checks()` reports convergence, rank deficiency, the condition number and separation.
- `influence_measures()` and `influence_plot()`: DFBETAS, DFFITS and COVRATIO, as `influence.measures()`; `influence_thresholds()` gives the screening guidelines and R's rules separately from the values.
- `dfbetas_plot()`: DFBETAS needle plots per coefficient, zoomed to the non-influential observations, with `terms=` for a single detailed plot and `interactive=True` tooltips; `influence_plot()` uses the same zoomed panels and colours.
- `partial_residual_plot()` and `added_variable_plot()`, as `car::crPlots()` and `car::avPlots()`.
- `condition_indices()`: Belsley-Kuh-Welsch condition indices and variance-decomposition proportions.
- `binary_diagnostics()`: calibration plot with the line of perfect calibration, calibration intercept and slope, Brier score, Hosmer-Lemeshow test and separation check for logistic and probit models.
- `vif()` gives variance inflation factors per model term, with the generalized VIF for factors, as R's `car::vif` (checked against it); `plot=True` adds a bar chart.
- `model_plot(smooth="robust")` (default) leaves observations with Cook's distance above F(0.5; p, n − p) out of the red LOWESS lines and draws them in red; `smooth="lowess"` uses every observation, as R's `plot.lm`; `smooth=None` draws no line.
- `model_plot()` colours influential observations red (Cook's distance > F(0.5; p, n − p)) and non-influential outliers orange (Bonferroni outlier test, as `car::outlierTest()`); with `smooth="robust"` the panels zoom to the other observations and show influential points as labelled edge markers; `cook_ylim="auto"` (default) ends the Cook's axis 0.05 above the largest non-influential value.
- The variogram has a permutation envelope (`envelope=True`, `n_perm=99`).
- Checked against R 4.3 and gstat 2.1 (`tests/test_r_reference.py`). This found and fixed the leave-one-out dispersion of GLM studentized residuals for Gamma/Gaussian-type families, which now uses deviance residuals like R's `rstudent()`.
- Tutorial notebook `examples/pymodelchecks_tutorial.ipynb`.
- Licensed GPL-3.0-or-later.
