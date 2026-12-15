# Influence: `influence_measures()`, `influence_plot()` and `dfbetas_plot()`

```python
mc.influence_measures(fit)                      # values: DFBETAS, DFFITS, COVRATIO, Cook's D, hat
mc.influence_thresholds(fit)                    # the cut-offs: screening guidelines and R's rules
mc.influence_measures(fit, flags="screening")   # which observation is beyond which guideline
mc.influence_plot(fit)                          # index plots with the screening guidelines
mc.dfbetas_plot(fit)                            # DFBETAS, one panel per coefficient
mc.dfbetas_plot(fit, terms="wt")                # one coefficient, large and fully labelled
mc.dfbetas_plot(fit, interactive=True)          # tooltips (needs an interactive backend)
```

The same numbers and rules as R's `influence.measures()`, for linear models
and GLMs: DFBETAS (change in each coefficient when the observation is left
out, in standard errors), DFFITS (change in its own fitted value) and
COVRATIO (change in the precision of the estimates).

Values and thresholds are kept separate. `influence_thresholds()` gives the
common screening guidelines (|DFBETAS| > 2/√n, |DFFITS| > 2√(p/n),
|COVRATIO − 1| > 3p/n, Cook's distance > 4/n, leverage > 2p/n) and the
stricter rules R's `influence.measures()` marks with `*`. Both are
heuristic guidelines for where to look, not significance tests, and the
cut-offs depend on the sample size and the number of parameters.

The plots are needle (index) plots with dashed lines at the screening
guidelines. Needles beyond a line are orange, or red for observations that
are influential by Cook's distance (F(0.5; p, n − p)); the rest are blue,
and the most extreme are labelled with their DataFrame index. By default
(`zoom=True`) each panel's axis is fitted to the non-influential
observations, so the others stay readable; an influential value beyond it
ends in a red triangle labelled with its value. `zoom=False` shows every
needle in full. `dfbetas_plot(fit, terms="wt")` draws one coefficient on
its own, with every observation beyond the guideline labelled.
`interactive=True` adds a tooltip with the observation and its value when
the mouse is over a needle; it needs an interactive Matplotlib backend (a
plot window, or `%matplotlib widget` in Jupyter with `ipympl`), not inline
images.
