---
html_theme.sidebar_secondary.remove: true
---

# pyModelChecks

```{raw} html
<div class="pmc-hero">
  <h1><span class="pmc-py">py</span>ModelChecks</h1>
  <p class="pmc-tagline">A Python toolkit for regression diagnostics: classical R-style
  checks and simulation-based residuals, in one call each.</p>
  <div class="pmc-install"><span class="pmc-prompt">$</span>pip install pymodelchecks</div>
  <div class="pmc-buttons">
    <a class="pmc-btn pmc-btn-primary" href="getting_started.html">Documentation</a>
    <a class="pmc-btn pmc-btn-secondary" href="https://github.com/Ikedichi-Azuh/pyModelChecks">GitHub</a>
  </div>
</div>
```

```{raw} html
<p class="pmc-section-title">Why pyModelChecks?</p>
```

Fitting a model in Python takes one line. Checking it usually takes many:
residual plots, influence measures, assumption tests and autocorrelation
checks are spread over several packages, or you write them yourself.
pyModelChecks gives you the checks a statistician runs in R, for
statsmodels models, each in a single call, with results checked against R.

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Classical diagnostics
:link: user_guide/classical
:link-type: doc
R-style `plot(lm)` panels, flagged observations, residuals against each
predictor, influence, partial-residual plots and collinearity.
:::

:::{grid-item-card} Simulation-based residuals
:link: user_guide/simulated
:link-type: doc
Quantile residuals for GLMs, mixed models and GAMs, with tests for
dispersion, zero-inflation, outliers and autocorrelation.
:::

:::{grid-item-card} Autocorrelation
:link: user_guide/autocorrelation
:link-type: doc
ACF and PACF with significant spikes in red, residual variograms with
permutation envelopes, Durbin-Watson and Moran's I.
:::

:::{grid-item-card} Formal tests
:link: user_guide/tests
:link-type: doc
Breusch-Pagan, White, RESET, Shapiro-Wilk, Durbin-Watson, Breusch-Godfrey,
Ljung-Box and runs tests in one table, with numerical checks.
:::

:::{grid-item-card} Binary models
:link: user_guide/binary
:link-type: doc
Calibration plot, calibration intercept and slope, Brier score,
Hosmer-Lemeshow test and separation for logistic and probit models.
:::

:::{grid-item-card} Checked against R
:link: user_guide/r_comparison
:link-type: doc
`hatvalues()`, `rstudent()`, `cooks.distance()`, `car::vif()`, `lmtest`,
`influence.measures()` and gstat variograms, compared number by number.
:::
::::

```{raw} html
<p class="pmc-section-title">In one call</p>
```

```python
import statsmodels.formula.api as smf
import pymodelchecks as mc

fit = smf.ols("y ~ x + z", data=df).fit()
mc.model_plot(fit)              # six R-style diagnostic panels
mc.flagged_points(fit)          # the observations worth a closer look

res = mc.simulate_residuals(fit)
mc.simulated_residual_plot(res) # QQ plot and residuals vs predicted, with tests
```

:::{image} model_plot.png
:alt: Six R-style diagnostic panels of a linear model
:class: pmc-figure
:::

```{raw} html
<p class="pmc-section-title">Works with</p>
```

statsmodels OLS, WLS, GLS, GLSAR, GLMs and discrete count and binary models,
fitted with formulas or arrays. The simulation-based residuals also cover
GLMGam, MixedLM, Bayesian mixed GLMs, zero-inflated and beta models, pyGAM
and python-gls, and any model for which you can simulate new data.

```{toctree}
:hidden:
:maxdepth: 2

install
getting_started
user_guide/classical
user_guide/simulated
examples/index
api
```
