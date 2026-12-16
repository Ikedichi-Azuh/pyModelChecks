"""Spatial correlogram (Moran's I per distance class), checked against R spdep."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

import pymodelchecks as mc

FIX = Path(__file__).parent / "fixtures"


def test_moran_i_matches_spdep():
    d = pd.read_csv(FIX / "correlogram_input.csv")
    ref = json.loads((FIX / "correlogram_reference.json").read_text())
    cg = mc.residual_correlogram(d.r, d[["x", "y"]], n_bins=ref["n_bins"], n_perm=0)
    np.testing.assert_allclose(cg.moran_i, ref["moran_i"], atol=1e-6)
    np.testing.assert_array_equal(cg.n_pairs, ref["n_pairs"])
    assert cg.expected == pytest.approx(-1 / (len(d) - 1))
    assert cg.p_value is None and cg.envelope is None


def test_permutation_pvalues():
    d = pd.read_csv(FIX / "correlogram_input.csv")
    cg = mc.residual_correlogram(d.r, d[["x", "y"]], n_bins=10, n_perm=199, seed=1)
    # strong positive autocorrelation at short distances
    assert cg.p_value[0] <= 0.01 and cg.moran_i[0] > cg.envelope[1, 0]
    # no structure: shuffled residuals rarely give small p-values
    rng = np.random.default_rng(2)
    null = mc.residual_correlogram(rng.permutation(d.r.to_numpy()), d[["x", "y"]],
                                   n_bins=10, n_perm=199, seed=1)
    assert np.all((null.p_value > 0) & (null.p_value <= 1))
    assert np.mean(null.p_value < 0.05) <= 0.3


def test_autocorr_plot_correlogram_panel():
    import matplotlib.pyplot as plt

    d = pd.read_csv(FIX / "correlogram_input.csv")
    d["x1"] = np.random.default_rng(0).normal(size=len(d))
    d["y_resp"] = 1 + d.x1 + d.r
    fit = smf.ols("y_resp ~ x1", d).fit()
    fig = mc.autocorr_plot(fit, correlogram=True, coords=d[["x", "y"]])
    assert len(fig.axes) == 3 and fig.variogram is None
    assert fig.axes[2].get_ylabel() == "Moran's I"
    assert fig.correlogram.moran_i.shape == fig.correlogram.distance.shape
    fig = mc.autocorr_plot(fit, variogram=True, correlogram=True, coords=d[["x", "y"]])
    assert len(fig.axes) == 5 and fig.variogram is not None
    with pytest.raises(ValueError, match="correlogram=True needs coords"):
        mc.autocorr_plot(fit, correlogram=True)
    plt.close("all")
