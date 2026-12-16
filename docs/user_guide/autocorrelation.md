# Autocorrelation: `autocorr_plot()`

`mc.autocorr_plot(fit)` checks the residuals of the same models for
temporal and spatial autocorrelation. Keep it for data
with a time or space structure.

1. ACF and 2. PACF of the residuals, side by side (the default). The
   residuals are taken in data order, or sorted by `time=`. Blue dashed
   lines mark ±1.96/√n, and bars outside them are red. A linear model
   fitted to a time series, where neither a GAM (mean structure) nor a GLS
   (covariance structure) takes care of the dependence, shows large
   low-lag spikes. For AR(p) errors the PACF cuts off after lag p.
3. With `variogram=True`: the empirical semivariogram of the residuals
   against distance, for spatial autocorrelation, with a fitted
   `method="spherical"` or `"exponential"` model and its nugget, sill and
   range. If `method` is omitted, both are drawn side by side (a 2×2 figure). Without
   spatial autocorrelation the points scatter around the dashed
   residual-variance line; a curve that rises and then levels off at the
   sill shows autocorrelation up to the range.
4. With `correlogram=True`: the spatial correlogram, Moran's I of the
   residuals per distance class, the same measure as R's
   `ncf::correlog()`. Moran's I near the dashed line E[I] = −1/(n−1) means
   no autocorrelation at that distance; positive values mean residuals
   that far apart are alike. Each class is tested by permutation, and
   classes with p < 0.05 are red. Where the variogram shows dissimilarity,
   the correlogram shows correlation directly, with a test per distance.

The variogram and the correlogram have a grey permutation envelope by default
(`envelope=True`, `n_perm=99`): the residuals are shuffled over the
locations, and the band holds the central 95% of the shuffled
semivariances. Without spatial autocorrelation the points stay inside the
band. On the variogram, points below it at short distances mean nearby
residuals are more alike than chance, which is positive spatial
autocorrelation; on the correlogram, the same shows as points above it.

For GLS and GLSAR fits, `normalise=True` (the default) uses the normalized
residuals, like R's `resid(fit, type = "normalized")`, so the plot shows
whether the fitted correlation structure removed the autocorrelation.

:::{image} ../autocorr_plot.png
:alt: autocorr_plot with ACF, PACF, both variograms and the correlogram
:class: pmc-figure
:::

```python
# time series: lm vs GLSAR (AR(1) errors)
mc.autocorr_plot(smf.ols("y ~ x", ts).fit(), time=ts.date)  # ACF/PACF show the AR(1)
gfit = sm.GLSAR(y, X, rho=1).iterative_fit(10)
mc.autocorr_plot(gfit)                    # normalized residuals: clean
mc.autocorr_plot(gfit, normalise=False)   # raw residuals still show the AR(1)

# spatial data: add variograms (both models side by side, or pick one)
mc.autocorr_plot(fit, variogram=True, coords=(df["x_m"], df["y_m"]))
mc.autocorr_plot(fit, variogram=True, method="spherical", coords=df[["x_m", "y_m"]])
mc.autocorr_plot(fit, correlogram=True, coords=df[["x_m", "y_m"]])   # Moran's I by distance
mc.autocorr_plot(fit, variogram=True, correlogram=True, coords=df[["x_m", "y_m"]])  # all
```

| Option | Values |
|---|---|
| `time` | time stamp of each observation; residuals are sorted by it |
| `nlags` | number of lags (default `10·log10(n)`, as in R) |
| `normalise` | GLS/GLSAR only. `True` (default): normalized residuals. `False`: raw residuals / σ, which still carry the modelled correlation |
| `variogram` | `False` (default). `True` adds the residual variogram; needs `coords` |
| `method` | `"spherical"` or `"exponential"`; omitted, both are drawn. Only valid with `variogram=True` |
| `correlogram` | `False` (default). `True` adds the spatial correlogram (Moran's I per distance class); needs `coords` |
| `coords` | projected spatial coordinates: an (n, 2) array or a tuple `(x, y)` |
| `envelope`, `n_perm` | permutation envelope on the variogram and correlogram, and the correlogram's p-values (default `True`, 99 permutations) |
| `figsize`, `title` | figure size and title. ACF and PACF sit on the top row; variograms and correlogram on the bottom row (one panel is centred, two or three fill the row) |

`mc.residual_variogram(residuals, coords, method)` returns the binned
semivariances and the fitted nugget, sill and range; the figure also keeps
them in `fig.variogram`. The exponential model's range is the practical
range (95% of the sill). `mc.residual_correlogram(residuals, coords)`
returns Moran's I, the pair counts, the permutation p-values and the
envelope per distance class; the figure keeps them in `fig.correlogram`.

Distances are Euclidean. Use projected coordinates with linear distance
units (for example metres). Do not pass longitude and latitude in degrees:
a degree is not a fixed distance, and east-west distances shrink towards
the poles. Project them first, for example with `pyproj` or
`geopandas.GeoDataFrame.to_crs()`.

For simulation-based residuals, see the
[temporal and spatial autocorrelation tests](simulated.md#autocorrelation).
