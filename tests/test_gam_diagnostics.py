"""Classic diagnostics for GAMs (statsmodels GLMGam, pyGAM) against mgcv.

The reference (fixtures/gam/make_gam_reference.R) fits the same penalized
problem in mgcv through ``paraPen``: same model matrix, same penalty. mgcv's
``influence.gam()`` and ``cooks.distance.gam()`` define leverage (penalized
hat matrix) and Cook's distance (with the effective degrees of freedom).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

import pymodelchecks as mc

FIX = Path(__file__).parent / "fixtures" / "gam"
REF = json.loads((FIX / "gam_reference.json").read_text())
DATA = pd.read_csv(FIX / "gam_data.csv")


@pytest.mark.parametrize("kind", ["gauss", "pois"])
def test_pygam_matches_mgcv(kind):
    pygam = pytest.importorskip("pygam")
    G = pygam.LinearGAM if kind == "gauss" else pygam.PoissonGAM
    X = DATA[["x", "z"]]
    y = DATA[f"y_{kind}"].to_numpy()
    gam = G(pygam.s(0, n_splines=10) + pygam.s(1, n_splines=10)).fit(X, y)
    B = gam._modelmat(X).toarray()
    if not np.allclose(B, np.loadtxt(FIX / f"B_{kind}.csv", delimiter=","), atol=1e-10):
        pytest.skip("this pyGAM version builds a different basis than the reference")
    ref = REF[kind]
    np.testing.assert_allclose(gam.coef_, ref["coef"], atol=1e-5)
    d = mc.model_diagnostics(gam, X=X, y=y)
    np.testing.assert_allclose(d.leverage, ref["hat"], rtol=1e-5)
    np.testing.assert_allclose(d.cooks_distance, ref["cooks"], rtol=1e-5)
    np.testing.assert_allclose(d.std_residuals, ref["std_dev"], rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(d.std_pearson, ref["std_pearson"], rtol=1e-5, atol=1e-8)
    assert d.n_params == pytest.approx(ref["edf"], rel=1e-6)
    assert d.n_params == pytest.approx(gam.statistics_["edof"], rel=1e-6)
    assert d.scale == pytest.approx(ref["scale"], rel=1e-6)


def _glmgam():
    from statsmodels.gam.api import BSplines, GLMGam

    bs = BSplines(DATA[["x"]], df=[8], degree=[3])
    return GLMGam.from_formula("y_pois ~ z", data=DATA, smoother=bs,
                               family=sm.families.Poisson(), alpha=[20.0]).fit()


def test_glmgam_matches_mgcv():
    g = _glmgam()
    np.testing.assert_allclose(g.model.exog, np.loadtxt(FIX / "X_glmgam.csv", delimiter=","), atol=1e-10)
    ref = REF["glmgam"]
    np.testing.assert_allclose(g.params, ref["coef"], atol=1e-6)
    d = mc.model_diagnostics(g)
    np.testing.assert_allclose(d.leverage, ref["hat"], rtol=1e-6)
    np.testing.assert_allclose(d.cooks_distance, ref["cooks"], rtol=1e-6)
    np.testing.assert_allclose(d.std_residuals, ref["std_dev"], rtol=1e-6, atol=1e-9)
    assert d.n_params == pytest.approx(ref["edf"], rel=1e-6)
    # an unpenalized GLM would count all 9 columns
    assert d.n_params < g.model.exog.shape[1] - 1


def test_model_plot_and_flagged_points_for_gams():
    import matplotlib.pyplot as plt

    fig = mc.model_plot(_glmgam())
    assert fig.axes[4].get_title() == "Residuals vs Leverage"
    plt.close(fig)

    pygam = pytest.importorskip("pygam")
    X = DATA[["x", "z"]]
    y = DATA["y_gauss"].to_numpy()
    gam = pygam.LinearGAM(pygam.s(0) + pygam.s(1)).fit(X, y)
    fig = mc.model_plot(gam, X=X, y=y)
    assert fig._suptitle.get_text() == "LinearGAM"
    assert 5 in fig.flagged.index  # observation 5 was shifted by +3
    plt.close(fig)
    tab = mc.flagged_points(gam, X=X, y=y)
    assert 5 in tab.index
    with pytest.raises(ValueError, match="do not keep their data"):
        mc.model_plot(gam)


def _check_perf(row, ref):
    for key, val in ref.items():
        assert row[key] == pytest.approx(val, rel=1e-6), key


@pytest.mark.parametrize("kind", ["gauss", "pois"])
def test_pygam_compare_performance_matches_r(kind):
    pygam = pytest.importorskip("pygam")
    G = pygam.LinearGAM if kind == "gauss" else pygam.PoissonGAM
    X = DATA[["x", "z"]]
    y = DATA[f"y_{kind}"].to_numpy()
    gam = G(pygam.s(0, n_splines=10) + pygam.s(1, n_splines=10)).fit(X, y)
    if not np.allclose(gam._modelmat(X).toarray(),
                       np.loadtxt(FIX / f"B_{kind}.csv", delimiter=","), atol=1e-10):
        pytest.skip("this pyGAM version builds a different basis than the reference")
    row = mc.model_performance(gam, X=X, y=y).iloc[0]
    _check_perf(row, REF[kind]["performance"])


def test_glmgam_compare_performance_matches_r():
    row = mc.model_performance(_glmgam()).iloc[0]
    _check_perf(row, REF["glmgam"]["performance"])
    assert "Dispersion" in row.index


def test_compare_glm_with_pygam():
    pygam = pytest.importorskip("pygam")
    X = DATA[["x", "z"]]
    y = DATA["y_gauss"]
    gam = pygam.LinearGAM(pygam.s(0) + pygam.s(1)).fit(X, y.to_numpy())
    lin = sm.OLS(y, sm.add_constant(X)).fit()
    out = mc.compare_performance(lin, gam, X=X, y=y)
    assert list(out["Model"]) == ["OLS", "LinearGAM"]
    assert out["AIC"].notna().all() and out["R2"].notna().all()
    with pytest.raises(ValueError, match="do not keep their data"):
        mc.compare_performance(lin, gam)


def test_compare_pygam_models_with_different_data():
    pygam = pytest.importorskip("pygam")
    rng = np.random.default_rng(2)
    df = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("abcd"))
    y = np.sin(df.a) + df.b + 0.8 * df.c * df.d + rng.normal(scale=0.5, size=200)
    X1, X2 = df[["a", "b"]], df[["a", "b", "c", "d"]]
    gam1 = pygam.LinearGAM(pygam.s(0) + pygam.s(1)).fit(X1, y)
    gam2 = pygam.LinearGAM(pygam.s(0) + pygam.s(1) + pygam.te(2, 3)).fit(X2, y)
    out = mc.compare_performance(gam1, gam2, X={"gam1": X1, "gam2": X2}, y=y)
    assert list(out["Name"]) == ["gam1", "gam2"]
    one = mc.model_performance(gam2, X=X2, y=y).iloc[0]
    assert out.loc[1, "AIC"] == pytest.approx(one["AIC"])
    assert out.loc[1, "AIC"] < out.loc[0, "AIC"]  # the interaction is real
