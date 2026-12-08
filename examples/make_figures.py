# Regenerates the README figures in docs/. Run from the repository root.
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.spatial.distance import cdist

import pymodelchecks as mc

# model_plot: a straight line with one large residual and one high-leverage point
rng = np.random.default_rng(3)
dl = pd.DataFrame({"x": rng.uniform(0, 10, 120)})
dl["y"] = 1 + 0.5 * dl.x + rng.normal(size=120)
dl.loc[7, "y"] += 6
dl.loc[119, ["x", "y"]] = [22, 2]
mc.model_plot(smf.ols("y ~ x", dl).fit(), title="Linear model with two unusual observations").savefig(
    "docs/model_plot.png", dpi=90, bbox_inches="tight")

# predictor_plot: a model that leaves out an x^2 term
rng = np.random.default_rng(4)
dq = pd.DataFrame({"x": rng.uniform(-2, 2, 200), "z": rng.normal(size=200),
                   "g": rng.choice(list("abc"), 200)})
dq["y"] = 1 + dq.x + 0.8 * dq.x**2 + 0.5 * dq.z + rng.normal(size=200)
mc.predictor_plot(smf.ols("y ~ x + z + C(g)", dq).fit(),
                  title="Linear model with the x² term missing").savefig(
    "docs/predictor_plot.png", dpi=100, bbox_inches="tight")

# autocorr_plot: lm on spatially autocorrelated data, both variograms (2x2)
rng = np.random.default_rng(3)
m = 250
xy = rng.uniform(0, 10, size=(m, 2))
z = np.linalg.cholesky(np.exp(-cdist(xy, xy) / 1.5) + 1e-8 * np.eye(m)) @ rng.normal(size=m)
sp = pd.DataFrame({"lon": xy[:, 0], "lat": xy[:, 1], "x": rng.normal(size=m)})
sp["y"] = 1 + sp.x + z + 0.3 * rng.normal(size=m)
mc.autocorr_plot(smf.ols("y ~ x", sp).fit(), variogram=True,
                 coords=sp[["lon", "lat"]], seed=1,
                 title="Linear model on spatially autocorrelated data").savefig(
    "docs/autocorr_plot.png", dpi=100, bbox_inches="tight")
