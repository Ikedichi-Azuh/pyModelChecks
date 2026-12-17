# Checked against R

`tests/test_r_reference.py` compares pyModelChecks with R 4.3 on the same data
(`tests/fixtures/r_data.csv`):

* `lm`, Poisson `glm` and Gamma (log link) `glm`: `hatvalues()`,
  `rstandard()`, `rstudent()` and `cooks.distance()`, the numbers behind
  R's `plot(lm)`. They agree to 1e-6 (1e-4 for the Gamma GLM, where the
  two IRLS fits stop at slightly different points).
* `acf()` and `pacf()` of the residuals, to 1e-10.
* `car::vif()` for `lm` and Poisson `glm`, with and without a factor, to
  1e-6 (`tests/fixtures/make_vif_reference.R`).
* `lmtest` (`bptest`, `gqtest`, `resettest`, `dwtest`, `bgtest`),
  `shapiro.test()`, `Box.test()` and `tseries::runs.test()`: identical
  statistics; p-values to 1e-6 (for n < 100 the Durbin-Watson p-value is
  computed with Imhof's method, lmtest uses Farebrother's).
* `influence.measures()` for `lm` and Poisson `glm` (values and the
  influential flags), `residuals(type = "partial")`, `car::avPlots()`,
  condition indices from the SVD, the Hosmer-Lemeshow statistic and the
  calibration intercept and slope
  (`tests/fixtures/make_extra_reference.R`).
* gstat 2.1 `variogram()`: identical pair counts, distances and
  semivariances; `fit.variogram(fit.method = 1)` spherical and exponential
  fits give the same curves within 2%. gstat's exponential range is the
  scale *a*; pyModelChecks reports the practical range 3*a*.
* spdep 1.3 `moran()` with `dnearneigh()` distance bands and binary
  weights: identical Moran's I and pair counts for every distance class of
  the correlogram (`tests/fixtures/make_correlogram_reference.R`).
* performance 0.10.8 `compare_performance()` and `model_performance()`
  for `lm` (also weighted), Gaussian, Gamma, Poisson, logistic and probit
  `glm`, `glm.nb` and `lmer` (random intercept and random slope): AIC,
  AICc, BIC and their weights, all R² measures, ICC, RMSE, Sigma, log loss,
  PCP and the ranking score, to 1e-5. Binary and negative binomial scoring
  rules differ on purpose (see [Comparing models](compare.md#differences-from-r)).
  `loo::loo()`, `loo::waic()` and `loo::stacking_weights()` on the same
  log-likelihood matrices: ELPD, LOOIC, WAIC and the Pareto k values to
  1e-8 (`tests/fixtures/compare/make_compare_reference.R`).
* mgcv 1.9 `influence.gam()` and `cooks.distance.gam()` for pyGAM
  (`LinearGAM`, `PoissonGAM`) and statsmodels `GLMGam` fits, with the same
  penalized problem given to mgcv through `paraPen`: leverage, Cook's
  distance and standardized residuals to 1e-5, and `model_performance()`
  (AIC, AICc, BIC, R², RMSE, Sigma, scores) to 1e-6
  (`tests/fixtures/gam/make_gam_reference.R`).

`tests/fixtures/make_r_reference.R` regenerates the reference numbers.
