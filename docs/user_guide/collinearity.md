# Collinearity: `vif()` and `condition_indices()`

```python
mc.vif(fit)               # table: GVIF, Df, GVIF^(1/(2*Df)), one row per term
mc.vif(fit, plot=True)    # plus a bar chart with the thresholds 5 and 10
```

Strongly correlated predictors inflate the variance of their coefficients.
`vif()` gives one variance inflation factor per model term, computed from the
correlations of the coefficient estimates as R's `car::vif` does, so it
works for linear models and GLMs. A factor (or any term with several
coefficients) gets one generalized VIF (Fox & Monette 1992); square its
`GVIF^(1/(2*Df))` to compare it with ordinary VIFs. Rules of thumb: below 5
low, 5 to 10 moderate, above 10 high collinearity.

`mc.condition_indices(fit)` gives the condition indices and
variance-decomposition proportions of Belsley, Kuh & Welsch: an index above
30 with two or more proportions above 0.5 shows which coefficients are
entangled, including collinearity with the intercept, which VIFs miss.
