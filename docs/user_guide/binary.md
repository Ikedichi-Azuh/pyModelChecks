# Binary models: `binary_diagnostics()`

```python
res = mc.binary_diagnostics(logit_fit)   # Brier score, calibration intercept/slope, Hosmer-Lemeshow, separation
res.calibration                          # the binned table behind the plot
```

A calibration plot (observed share of 1s against the mean fitted
probability in 10 bins, with 95% intervals and the diagonal of perfect
calibration), the calibration intercept and slope (logistic regression of y
on the logit of the fitted probabilities), the Brier score next to the score
of always predicting the mean, the Hosmer-Lemeshow test on the bins (as
`ResourceSelection::hoslem.test`) and a check for separation. Hosmer-Lemeshow
depends on the number and placement of the bins, has little power in small
samples and flags trivial differences in large ones: use it alongside the
plot and the other measures, not on its own.
