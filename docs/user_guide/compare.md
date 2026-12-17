# Comparing models: `compare_performance()`

```python
mc.compare_performance(lm1, lm2, lm3)              # one row per model
mc.compare_performance(lm1, lm2, lm3, rank=True)   # adds Performance_Score, best first
mc.model_performance(fit)                          # the same measures for one model
```

The Python counterpart of `performance::compare_performance()` in R. The
models can be of the same kind (several OLS fits with different predictors)
or of different kinds (an OLS, a logistic GLM and a mixed model). A measure
that a model does not have is left empty (`NaN`). Names come from the
variable names; pass `names=[...]`, keywords (`compare_performance(a=fit1,
b=fit2)`) or a dict to choose others.

## Columns

| Column | Models | Meaning |
|---|---|---|
| `AIC`, `AICc`, `BIC` | all likelihood-based models | information criteria; lower is better |
| `AIC_wt`, `AICc_wt`, `BIC_wt` | | `exp(-Δ/2)` normalized to sum to 1: the probability that the model is the best of the set |
| `R2`, `R2_adjusted` | OLS, WLS, GLS; `R2` for Gaussian GLMs; `R2` (mgcv's adjusted R²) for GAMs | |
| `R2_Tjur` | logistic (Logit, binomial GLM with logit link) | difference in mean fitted probability between 1s and 0s |
| `R2_Nagelkerke` | other GLMs, Probit, Poisson, negative binomial | deviance-based, as R computes it |
| `R2_conditional`, `R2_marginal`, `ICC` | MixedLM | Nakagawa's R² (fixed + random, fixed only) and the adjusted ICC |
| `RMSE` | all | root mean squared response residual |
| `Sigma` | all | residual standard deviation (1 for binomial and count models) |
| `Log_loss`, `PCP` | binary | log loss; percentage correctly predicted (Herron) |
| `Accuracy`, `AUC` | binary | share classified correctly at a cut-off of 0.5; area under the ROC curve |
| `R2`, `R2_adjusted`, `Log_loss`, `Accuracy`, `AUC` | multinomial (MNLogit, 3+ classes) | McFadden's R² and its adjusted form; share assigned to the right (most probable) class; Hand & Till multi-class AUC |
| `Score_log`, `Score_spherical` | binary and count | proper scoring rules; higher is better |
| `Dispersion` | count (Poisson, negative binomial) | Pearson χ² / residual df; about 1 when the variance matches the model, well above 1 means overdispersion |
| `ELPD`, `LOOIC`, `WAIC` (+ `_SE`, `_wt`) | Bayesian | PSIS-LOO and WAIC from the pointwise log-likelihood; `LOOIC_wt` are stacking weights |

`metrics=` picks a subset, e.g. `metrics=["AIC", "BIC", "R2", "RMSE"]`, or
`"common"`.

AIC and BIC compare models fitted to the **same response**; if the
responses differ, a warning says so (as in R). For mixed models the
information criteria use the ML log-likelihood by default
(`estimator="ML"`, as in R), evaluated at the REML estimates when the model
was fitted by REML. `estimator="REML"` uses the REML criterion, which is
only comparable between models with the same fixed effects.

## GAMs

statsmodels `GLMGam` and pyGAM models are compared like R's `mgcv::gam`
fits: the degrees of freedom in AIC, AICc and BIC are the effective degrees
of freedom (+1 when the scale is estimated), `R2` is mgcv's adjusted R²
(`summary(gam)$r.sq`), and Sigma comes from the Pearson residuals with
n − edf. pyGAM models don't keep their data, so pass it:

```python
gamfit = LinearGAM(s(0) + s(1)).fit(X, y)
lm_fit = smf.ols("Index ~ Salinity + Silt", data=df).fit()
mc.compare_performance(lm_fit, gamfit, X=X, y=y)
```

When the GAMs use different predictors, give each its data by name:

```python
gam1 = LinearGAM(s(0) + s(1)).fit(X1, y)
gam2 = LinearGAM(s(0) + s(1) + te(2, 3)).fit(X2, y)
mc.compare_performance(gam1, gam2, X={"gam1": X1, "gam2": X2}, y=y)
```

## Classification with more than two classes

```python
iris["species_code"] = pd.Categorical(iris["species"]).codes   # MNLogit needs a numeric response
a = smf.mnlogit("species_code ~ sepal_length", data=iris).fit()
b = smf.mnlogit("species_code ~ sepal_length + sepal_width", data=iris).fit(method="bfgs", maxiter=5000)
c = smf.mnlogit("species_code ~ petal_length + sepal_width", data=iris).fit(method="bfgs", maxiter=5000)
mc.compare_performance(a, b, c, rank=True)
```

statsmodels' formula interface needs the classes coded as integers
(0, 1, 2), not strings. When predictors nearly separate the classes (as
petal length does for setosa), the default Newton optimizer can overflow to
`nan`; BFGS with a few thousand iterations converges. Check
`fit.mle_retvals["converged"]`.

## Ranking

`rank=True` drops the raw AIC, AICc, BIC, WAIC and LOOIC (their weights stay),
rescales each remaining column to 0-1 (best = 1; RMSE, Sigma and log loss
count lower as better, Dispersion counts closest to 1 as best), and averages
them into `Performance_Score`. Columns with missing values, or where all
models are equal, are left out with a warning. The score is a convenient
summary, not a test: read the individual columns too, and compare models of
the same type.

## Bayesian models

Pass the pointwise log-likelihood: an ArviZ `InferenceData` or `DataTree`
with a `log_likelihood` group (e.g. from PyMC with
`idata_kwargs={"log_likelihood": True}`, or Bambi), an xarray object, or an
array of shape (draws, observations) or (chains, draws, observations).
`mc.psis_loo()` and `mc.waic()` give the numbers on their own. PSIS-LOO and
WAIC match R's `loo` package; observations with a Pareto k above 0.7 are
reported because their LOO estimate is unreliable.

## Differences from R

The values match R's performance 0.10.8 (see [Checked against R](r_comparison.md)),
with these deliberate differences:

* `Score_log` and `Score_spherical` for binary models use the Bernoulli
  probability of each observation. R's performance 0.10.8 passes
  `size = sum(y)` to `dbinom()`, so its scores depend on the number of
  events (for the `mtcars` example R gives −14.9, we give −0.395, which is
  minus the log loss, as it should be).
* For negative binomial models the scores use the fitted θ; R 0.10.8 uses
  `exp()` of the Pearson dispersion ratio as the size.
* `Accuracy`, `AUC` and `Dispersion` are additions, as is `Log_loss` for
  multinomial models.
* McFadden's adjusted R² for multinomial models subtracts the number of
  coefficients; R's performance 0.10.8 subtracts 1 (the number of parameter
  groups), so its adjusted value is too close to the unadjusted one.
* A statsmodels GLM with the `NegativeBinomial` family has a fixed α, so its
  AIC counts only the mean parameters, like R's `glm(family =
  negative.binomial(theta))`. `smf.negativebinomial()` estimates α, which is
  counted, like `MASS::glm.nb()`.
* Mixed models: statsmodels' default optimizer sometimes stops slightly
  short of lme4's optimum on flat likelihoods (few groups); `fit(method="powell")`
  or `fit(method=["powell", "lbfgs"])` gets closer.
