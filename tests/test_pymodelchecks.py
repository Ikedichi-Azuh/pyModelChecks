import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

import pymodelchecks as mc

N = 400


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def _x(rng, n=N):
    x = rng.uniform(-1, 1, n)
    return x, sm.add_constant(x)


# ---------------------------------------------------------------------------
# model_plot (R-style diagnostics)
# ---------------------------------------------------------------------------


def test_model_diagnostics_ols_matches_formulas(rng):
    x, X = _x(rng, 120)
    y = 1 + x + rng.normal(size=120)
    fit = sm.OLS(y, X).fit()
    d = mc.model_diagnostics(fit)
    h = np.diag(X @ np.linalg.inv(X.T @ X) @ X.T)
    np.testing.assert_allclose(d.leverage, h)
    s = np.sqrt(fit.scale)
    np.testing.assert_allclose(d.std_residuals, fit.resid / (s * np.sqrt(1 - h)))
    cooks = d.std_residuals**2 * h / (2 * (1 - h))
    np.testing.assert_allclose(d.cooks_distance, cooks)


def test_model_diagnostics_glm(rng):
    x, X = _x(rng, 150)
    y = rng.poisson(np.exp(0.5 + x))
    fit = sm.GLM(y, X, family=sm.families.Poisson()).fit()
    d = mc.model_diagnostics(fit)
    h = d.leverage
    np.testing.assert_allclose(d.std_residuals, fit.resid_deviance / np.sqrt(1 - h))
    np.testing.assert_allclose(d.fitted, np.log(fit.mu))
    assert d.resid_label == "Deviance residuals"


def test_model_plot_runs(rng):
    import matplotlib.pyplot as plt

    df = pd.DataFrame({"x": rng.uniform(0, 10, 100)}, index=[f"s{i}" for i in range(100)])
    df["y"] = 1 + 0.5 * df.x + rng.normal(size=100)
    df["c"] = rng.poisson(np.exp(0.1 * df.x))
    df["b"] = (df.c > 1).astype(float)
    fits = [
        smf.ols("y ~ x", df).fit(),
        smf.wls("y ~ x", df, weights=np.full(100, 2.0)).fit(),
        smf.glm("c ~ x", df, family=sm.families.Poisson()).fit(),
        smf.glm("b ~ x", df, family=sm.families.Binomial()).fit(),
        smf.poisson("c ~ x", df).fit(disp=0),
        smf.logit("b ~ x", df).fit(disp=0),
    ]
    for f in fits:
        fig = mc.model_plot(f)
        assert len(fig.axes) >= 6
        plt.close(fig)
    assert mc.model_diagnostics(fits[0]).labels[0] == "s0"
    g = np.repeat(np.arange(20), 5)
    d = pd.DataFrame({"g": g, "x": rng.normal(size=100)})
    d["y"] = d.x + rng.normal(size=20)[g] + rng.normal(size=100)
    with pytest.raises(NotImplementedError, match="supports"):
        mc.model_plot(smf.mixedlm("y ~ x", d, groups="g").fit())


def test_studentized_residuals(rng):
    x, X = _x(rng, 120)
    y = 1 + x + rng.normal(size=120)
    y[4] += 5
    ols = sm.OLS(y, X).fit()
    ext = ols.get_influence().resid_studentized_external
    np.testing.assert_allclose(mc.model_diagnostics(ols).studentized, ext)
    # Gaussian GLM gives the same studentized residuals as OLS
    glm = sm.GLM(y, X).fit()
    np.testing.assert_allclose(mc.model_diagnostics(glm).studentized, ext, rtol=1e-6)
    # Poisson: Williams' likelihood residuals, dispersion fixed at 1
    yc = rng.poisson(np.exp(0.5 + x))
    pf = sm.GLM(yc, X, family=sm.families.Poisson()).fit()
    d = mc.model_diagnostics(pf)
    h, dv, pr = d.leverage, pf.resid_deviance, pf.resid_pearson
    np.testing.assert_allclose(
        d.studentized, np.sign(dv) * np.sqrt(dv**2 + h * pr**2 / (1 - h)))


def test_model_plot_options(rng):
    import matplotlib.pyplot as plt

    x, X = _x(rng, 80)
    fit = sm.OLS(1 + x + rng.normal(size=80), X).fit()
    for q in ("quartiles", "45"):
        for lt in ("dashed", "solid"):
            fig = mc.model_plot(fit, qq_line=q, linetype=lt)
            qq_line = fig.axes[1].lines[0]
            assert qq_line.get_linestyle() == ("--" if lt == "dashed" else "-")
            if q == "45":
                xs, ys = qq_line.get_data()
                np.testing.assert_allclose(xs, ys)
            assert "Studentized" in fig.axes[3].get_title()
            plt.close(fig)
    with pytest.raises(ValueError):
        mc.model_plot(fit, qq_line="30")
    with pytest.raises(ValueError):
        mc.model_plot(fit, linetype="dotted")


def test_model_plot_studentized_panel_limits(rng):
    import matplotlib.pyplot as plt

    x, X = _x(rng, 100)
    y = 1 + x + rng.normal(size=100)
    y[0] += 8  # far outside +-3
    fit = sm.OLS(y, X).fit()
    fig = mc.model_plot(fit)
    ax3 = fig.axes[3]
    assert ax3.get_ylim() == (-3.0, 3.0)
    assert list(ax3.get_yticks()) == [-2, -1, 0, 1, 2]
    for ax in (fig.axes[1], fig.axes[4]):  # Q-Q and leverage: -3..3 labels shown
        assert list(ax.get_yticks()) == [-3, -2, -1, 0, 1, 2, 3]
        lo, hi = ax.get_ylim()
        assert lo < -3 and hi > 3 and hi < 3.5
    plt.close(fig)
    fig = mc.model_plot(fit, ylim=None)
    assert fig.axes[3].get_ylim()[1] >= mc.model_diagnostics(fit).studentized.max()
    plt.close(fig)


def test_model_plot_six_panels(rng):
    import matplotlib.pyplot as plt

    x, X = _x(rng, 100)
    y = 100 + 50 * x + rng.normal(scale=20, size=100)
    ols = sm.OLS(y, X).fit()
    fig = mc.model_plot(ols)
    axes = fig.axes
    titles = [ax.get_title() for ax in axes[:6]]
    assert titles == ["Residuals vs Fitted", "Q-Q Residuals", "Scale-Location",
                      "Studentized Residuals vs Fitted Values",
                      "Residuals vs Leverage", "Cook's Distance"]
    # plot 1 shows raw residuals on an automatic axis
    assert axes[0].get_ylim()[1] >= np.abs(ols.resid).max()
    # Cook's distance bars match the model
    d = mc.model_diagnostics(ols)
    segs = axes[5].collections[0].get_segments()
    np.testing.assert_allclose([s[1][1] for s in segs], d.cooks_distance)
    plt.close(fig)



def test_model_plot_cook_panel_limit(rng):
    import matplotlib.pyplot as plt

    x, X = _x(rng, 60)
    y = 1 + x + rng.normal(size=60)
    X[0, 1], y[0] = 8.0, -20.0  # huge Cook's distance
    fit = sm.OLS(y, X).fit()
    assert mc.model_diagnostics(fit).cooks_distance.max() > 1
    ck = mc.model_diagnostics(fit).cooks_distance
    fig = mc.model_plot(fit)                 # "auto": largest non-influential + 0.05
    assert fig.influential == [0]
    np.testing.assert_allclose(fig.axes[5].get_ylim()[1], np.sort(ck)[-2] + 0.05)
    plt.close(fig)
    fig = mc.model_plot(fit, cook_ylim=0.4)
    assert fig.axes[5].get_ylim() == (0.0, 0.4)
    plt.close(fig)
    fig = mc.model_plot(fit, cook_ylim=None)
    assert fig.axes[5].get_ylim()[1] > 1
    plt.close(fig)


def test_model_plot_matrix_api_and_equivalences(rng):
    """Array (non-formula) API works, and equivalent models agree."""
    import matplotlib.pyplot as plt

    n = 200
    x = rng.uniform(-1, 1, n)
    X = sm.add_constant(x)
    mu = np.exp(1 + x)
    c = rng.negative_binomial(2, 2 / (2 + mu)).astype(float)
    b = rng.binomial(1, 1 / (1 + np.exp(-x))).astype(float)

    pois_glm = sm.GLM(c, X, family=sm.families.Poisson()).fit()
    pois_d = sm.Poisson(c, X).fit(disp=0)
    nb_d = sm.NegativeBinomial(c, X).fit(disp=0)
    nb_glm = sm.GLM(c, X, family=sm.families.NegativeBinomial(alpha=nb_d.params[-1])).fit()
    logit_d = sm.Logit(b, X).fit(disp=0)
    logit_glm = sm.GLM(b, X, family=sm.families.Binomial()).fit()
    probit_d = sm.Probit(b, X).fit(disp=0)
    links = sm.families.links
    probit_link = getattr(links, "Probit", None) or links.probit  # name before statsmodels 0.14
    probit_glm = sm.GLM(b, X, family=sm.families.Binomial(probit_link())).fit()

    # canonical link: matches statsmodels' own influence measures
    inf = pois_glm.get_influence()
    dp = mc.model_diagnostics(pois_glm)
    np.testing.assert_allclose(dp.leverage, inf.hat_matrix_diag, rtol=1e-6)
    np.testing.assert_allclose(dp.cooks_distance, inf.cooks_distance[0], rtol=1e-6)

    for a, g in [(pois_d, pois_glm), (nb_d, nb_glm), (logit_d, logit_glm),
                 (probit_d, probit_glm)]:
        da, dg = mc.model_diagnostics(a), mc.model_diagnostics(g)
        for k in ("leverage", "std_pearson", "cooks_distance", "fitted"):
            np.testing.assert_allclose(getattr(da, k), getattr(dg, k),
                                       rtol=2e-3, atol=1e-5, err_msg=k)
        fig = mc.model_plot(a)
        plt.close(fig)
    # leverage sums to the number of mean parameters
    assert mc.model_diagnostics(nb_d).leverage.sum() == pytest.approx(2.0)
    # numpy inputs: labels are 0..n-1
    assert list(mc.model_diagnostics(pois_glm).labels[:3]) == [0, 1, 2]


def _ar1_series(n=200, phi=0.8, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = phi * e[i - 1] + rng.normal()
    return x, 1 + 0.5 * x + e


def test_model_plot_acf_temporal():
    import matplotlib.pyplot as plt
    from statsmodels.tsa.stattools import acf

    x, y = _ar1_series()
    X = sm.add_constant(x)
    ols = sm.OLS(y, X).fit()
    glsar = sm.GLSAR(y, X, 1).iterative_fit(10)
    r_ols = mc.model_diagnostics(ols).std_residuals
    r_gls = mc.model_diagnostics(glsar).acf_residuals
    band = 1.96 / np.sqrt(len(y))
    assert acf(r_ols, nlags=1)[1] > 0.5          # lm misses the AR(1) error
    assert abs(acf(r_gls, nlags=1)[1]) < 0.2     # GLSAR whitens it
    # model_plot stays the classic 2x3 figure
    fig = mc.model_plot(ols)
    assert len(fig.axes) == 6
    plt.close(fig)
    # autocorr_plot: ACF + PACF side by side
    fig = mc.autocorr_plot(ols)
    assert len(fig.axes) == 2 and fig.variogram is None
    assert fig.axes[0].get_title().startswith("ACF")
    assert fig.axes[1].get_title().startswith("Partial ACF")
    plt.close(fig)
    fig = mc.autocorr_plot(glsar)
    assert "normalized" in fig.axes[0].get_title()
    plt.close(fig)
    fig = mc.autocorr_plot(glsar, normalise=False)   # raw residuals keep the AR(1)
    assert "raw" in fig.axes[0].get_title()
    plt.close(fig)
    raw = mc.model_diagnostics(glsar).residuals
    assert acf(raw, nlags=1)[1] > 0.5
    fig = mc.autocorr_plot(ols, time=np.arange(len(y))[::-1], nlags=5)
    plt.close(fig)
    with pytest.raises(ValueError):
        mc.autocorr_plot(ols, time=np.arange(3))
    assert band > 0


def test_gls_identity_matches_ols():
    x, y = _ar1_series(n=80, phi=0.0, seed=3)
    X = sm.add_constant(x)
    a = mc.model_diagnostics(sm.OLS(y, X).fit())
    b = mc.model_diagnostics(sm.GLS(y, X).fit())
    for k in ("leverage", "std_residuals", "cooks_distance", "studentized"):
        np.testing.assert_allclose(getattr(a, k), getattr(b, k), rtol=1e-8)


def test_model_plot_variogram():
    import matplotlib.pyplot as plt
    from scipy.spatial.distance import cdist

    rng = np.random.default_rng(2)
    m = 250
    xy = rng.uniform(0, 10, size=(m, 2))
    C = np.exp(-cdist(xy, xy) / 2)
    z = np.linalg.cholesky(C + 1e-8 * np.eye(m)) @ rng.normal(size=m)
    x = rng.normal(size=m)
    y = 1 + x + z + 0.3 * rng.normal(size=m)
    fit = sm.OLS(y, sm.add_constant(x)).fit()

    vg = mc.residual_variogram(fit.resid, xy)
    assert set(vg.fits) == {"spherical", "exponential"}
    # spatially structured: semivariance rises with distance
    assert vg.semivariance[0] < 0.6 * vg.semivariance[-1]
    assert 2 < vg.fits["exponential"]["range"] < 15
    # independent residuals: flat variogram near the variance
    flat = mc.residual_variogram(rng.normal(size=m), xy, "spherical")
    assert np.all(np.abs(flat.semivariance / flat.variance - 1) < 0.35)

    fig = mc.autocorr_plot(fit, variogram=True, coords=(xy[:, 0], xy[:, 1]))
    assert len(fig.axes) == 4                   # ACF, PACF + both models
    assert set(fig.variogram.fits) == {"spherical", "exponential"}
    plt.close(fig)
    fig = mc.autocorr_plot(fit, variogram=True, method="exponential", coords=xy)
    assert len(fig.axes) == 3
    assert fig.axes[-1].get_title() == "Variogram (Exponential)"
    plt.close(fig)
    with pytest.raises(ValueError):
        mc.autocorr_plot(fit, method="spherical", coords=xy)   # needs variogram=True
    with pytest.raises(ValueError):
        mc.autocorr_plot(fit, variogram=True)                   # needs coords
    with pytest.raises(ValueError):
        mc.autocorr_plot(fit, variogram=True, method="gaussian", coords=xy)
    with pytest.raises(ValueError):
        mc.autocorr_plot(fit, variogram=True, coords=xy[:10])


def test_predictor_plot_formula_and_matrix():
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(4)
    n = 200
    df = pd.DataFrame({"x": rng.uniform(-2, 2, n), "z": rng.normal(size=n),
                       "g": rng.choice(list("abc"), n)})
    df["y"] = 1 + df.x + 0.8 * df.x**2 + 0.5 * df.z + rng.normal(size=n)
    fit = smf.ols("y ~ x + z + C(g)", df).fit()
    fig = mc.predictor_plot(fit)
    titles = [a.get_title() for a in fig.axes if a.get_visible()]
    assert titles == ["Residuals vs x", "Residuals vs z", "Residuals vs g"]
    plt.close(fig)
    # the missing x^2 shows up: residuals are U-shaped in x
    r = mc.model_diagnostics(fit).std_residuals
    assert np.corrcoef(df.x**2, r)[0, 1] > 0.5
    # matrix API: non-constant design columns
    X = sm.add_constant(df[["x", "z"]].to_numpy())
    fig = mc.predictor_plot(sm.OLS(df.y.to_numpy(), X).fit())
    assert sum(a.get_visible() for a in fig.axes) == 2
    plt.close(fig)
    # explicit X, and a size mismatch
    fig = mc.predictor_plot(fit, X=df[["x"]])
    assert sum(a.get_visible() for a in fig.axes) == 1
    plt.close(fig)
    with pytest.raises(ValueError):
        mc.predictor_plot(fit, X=df[["x"]].iloc[:10])


def test_flagged_points_table():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"x": rng.uniform(0, 10, 120)})
    df["y"] = 1 + 0.5 * df.x + rng.normal(size=120)
    df.loc[7, "y"] += 6
    df.loc[119, ["x", "y"]] = [22, 2]
    fit = smf.ols("y ~ x", df).fit()
    tab = mc.flagged_points(fit)
    assert {7, 119} <= set(tab.index)
    assert tab.loc[7, "large_residual"] and tab.loc[7, "direction"] == "above prediction"
    assert tab.loc[119, "high_leverage"] and tab.loc[119, "influential"]
    assert tab.index[0] == 119                       # sorted by Cook's distance
    full = mc.flagged_points(fit, all_rows=True)
    assert len(full) == 120
    fig = mc.model_plot(fit)
    assert fig.flagged.equals(tab)
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_autocorr_plot_variogram_envelope():
    import matplotlib.pyplot as plt
    from scipy.spatial.distance import cdist

    rng = np.random.default_rng(2)
    m = 200
    xy = rng.uniform(0, 10, size=(m, 2))
    z = np.linalg.cholesky(np.exp(-cdist(xy, xy) / 1.5) + 1e-8 * np.eye(m)) @ rng.normal(size=m)
    x = rng.normal(size=m)
    cnt = rng.poisson(np.exp(0.5 + 0.5 * x + 0.6 * z))
    fit = sm.GLM(cnt, sm.add_constant(x), family=sm.families.Poisson()).fit()
    fig = mc.autocorr_plot(fit, variogram=True, coords=xy, method="exponential")
    vg = fig.variogram
    assert vg.envelope is not None and vg.envelope.shape == (2, vg.distance.size)
    # spatial structure: the first bins lie below the permutation envelope
    assert np.any(vg.semivariance[:3] < vg.envelope[0, :3])
    plt.close(fig)
    # independent residuals stay mostly inside the envelope
    flat = mc.residual_variogram(rng.normal(size=m), xy, "spherical", n_perm=99)
    inside = (flat.semivariance >= flat.envelope[0]) & (flat.semivariance <= flat.envelope[1])
    assert inside.mean() > 0.75
    fig = mc.autocorr_plot(fit, variogram=True, coords=xy, envelope=False)
    assert fig.variogram.envelope is None
    plt.close(fig)




def test_vif_arrays_plot_and_too_few_terms():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import statsmodels.api as sm

    rng = np.random.default_rng(0)
    x1 = rng.normal(size=300)
    x2 = x1 + 0.1 * rng.normal(size=300)        # nearly collinear with x1
    x3 = rng.normal(size=300)
    X = sm.add_constant(np.column_stack([x1, x2, x3]))
    fit = sm.OLS(x1 + x3 + rng.normal(size=300), X).fit()
    out = mc.vif(fit, plot=True)
    assert list(out.index) == ["x1", "x2", "x3"]
    assert out.loc["x1", "GVIF"] > 10 and out.loc["x3", "GVIF"] < 2
    plt.close("all")
    with pytest.raises(ValueError):
        mc.vif(sm.OLS(x3, sm.add_constant(x1)).fit())


def test_numerical_checks_and_glm_tests():
    import warnings

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(11)
    d = pd.DataFrame({"x": rng.normal(size=100)})
    d["x2"] = 2 * d.x                                    # exact copy: rank deficient
    d["y"] = 1 + d.x + rng.normal(size=100)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # statsmodels warns about the rank too
        nc = mc.numerical_checks(smf.ols("y ~ x + x2", d).fit())
    assert not nc.loc["full_rank", "ok"]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        mc.model_tests(smf.ols("y ~ x + x2", d).fit())
    assert any("rank" in str(m.message) for m in w)
    # separation: y is 1 exactly when x > 0
    d["yb"] = (d.x > 0).astype(int)
    from statsmodels.tools.sm_exceptions import PerfectSeparationError
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit_sep = smf.glm("yb ~ x", d, family=sm.families.Binomial()).fit()
        except PerfectSeparationError:
            fit_sep = None  # statsmodels < 0.14 refuses to fit at all
        if fit_sep is not None:
            assert not mc.numerical_checks(fit_sep).loc["separation", "ok"]
            assert mc.binary_diagnostics(fit_sep, plot=False).separation
    # GLMs only get the Ljung-Box test
    d["c"] = rng.poisson(np.exp(0.5 + 0.3 * d.x))
    tab = mc.model_tests(smf.glm("c ~ x", d, family=sm.families.Poisson()).fit())
    assert list(tab.index) == ["Ljung-Box", "Runs"]
    with pytest.raises(ValueError):
        mc.binary_diagnostics(smf.glm("c ~ x", d, family=sm.families.Poisson()).fit())
    fig = mc.influence_plot(smf.ols("y ~ x", d).fit())
    assert fig.influence.shape[0] == 100
    plt.close("all")


def test_model_tests_gls_uses_normalized_residuals():
    rng = np.random.default_rng(12)
    n = 150
    x = rng.normal(size=n)
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.6 * e[t - 1] + rng.normal()
    X = sm.add_constant(x)
    y = 1 + x + e
    ols = mc.model_tests(sm.OLS(y, X).fit())
    glsar = mc.model_tests(sm.GLSAR(y, X, rho=1).iterative_fit(maxiter=10))
    assert ols.loc["Breusch-Godfrey", "p_value"] < 0.01      # AR(1) left in the residuals
    assert glsar.loc["Breusch-Godfrey", "p_value"] > 0.05    # removed by the AR(1) model
    assert "RESET" in glsar.index


def test_extra_arrays_aligned_after_missing_rows():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(13)
    d = pd.DataFrame({"x": rng.normal(size=60), "t": np.arange(60)[::-1]})
    d["y"] = d.x + rng.normal(size=60)
    d.loc[[3, 10, 40], "x"] = np.nan              # the formula drops these rows
    fit = smf.ols("y ~ x", d).fit()
    clean = d.dropna()
    ref = mc.model_tests(smf.ols("y ~ x", clean).fit(), time=clean.t, order_by=clean.x)
    for t, o in [(d.t, d.x), (d.t.to_numpy(), d.x.to_numpy())]:   # pandas and arrays
        got = mc.model_tests(fit, time=t, order_by=o)
        np.testing.assert_allclose(got.statistic.astype(float), ref.statistic.astype(float))
    mc.autocorr_plot(fit, time=d.t, variogram=True, coords=(d.t, d.t * 0.5))
    mc.predictor_plot(fit, X=d[["x"]])
    plt.close("all")
    with pytest.raises(ValueError, match="rows used in the fit"):
        mc.model_tests(fit, time=np.arange(30))


def test_model_tests_glsar_match_prais_winsten_transformed_ols():
    # GLSAR(1): the whitened model equals OLS on the Prais-Winsten transformed
    # data (first row times sqrt(1 - rho^2), then y_t - rho * y_{t-1}),
    # built here independently of the package
    rng = np.random.default_rng(21)
    n = 120
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.6 * e[t - 1] + rng.normal()
    y = 1 + x - 0.5 * z + e
    X = sm.add_constant(np.column_stack([x, z]))
    gfit = sm.GLSAR(y, X, rho=1).iterative_fit(10)
    rho = float(np.atleast_1d(gfit.model.rho)[0])

    def pw(a):
        a = np.asarray(a, float)
        out = a.copy()
        out[0] = np.sqrt(1 - rho**2) * a[0]
        out[1:] = a[1:] - rho * a[:-1]
        return out

    ofit = sm.OLS(pw(y), pw(X)).fit()
    a = mc.model_tests(gfit, lags=2)
    with pytest.warns(UserWarning, match="no intercept"):  # the transformed model has none
        b = mc.model_tests(ofit, lags=2)
    assert list(a.index) == list(b.index)
    np.testing.assert_allclose(a["statistic"], b["statistic"], rtol=1e-8)
    np.testing.assert_allclose(a["p_value"], b["p_value"], rtol=1e-6, atol=1e-12)


def test_model_plot_robust_smoother_leaves_out_influential_points():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(112)
    dl = pd.DataFrame({"x": rng.uniform(0, 10, 120)})
    dl["y"] = 1 + 0.5 * dl.x + rng.normal(size=120)
    dl.loc[7, "y"] += 6
    dl.loc[119, ["x", "y"]] = [22, 2]          # Cook's distance about 7
    lm = smf.ols("y ~ x", dl).fit()
    fitted_max = lm.fittedvalues.drop(119).max()

    fig = mc.model_plot(lm)                      # smooth="robust" by default
    assert fig.smooth_excluded == [119]
    red = [ln for ln in fig.axes[0].lines if np.size(ln.get_xdata()) > 2][0]
    assert np.max(red.get_xdata()) <= fitted_max + 1e-12    # does not run to 119
    assert np.min(red.get_ydata()) > -2                     # not pulled down to -8
    # the axes zoom to the other observations; 119 stays as an edge marker
    assert fig.axes[0].get_xlim()[1] < 6 and fig.axes[3].get_xlim()[1] < 6
    assert fig.axes[2].get_xlim()[1] < 6 and fig.axes[4].get_xlim()[1] < 0.05
    assert fig.axes[0].get_ylim()[0] > -4
    assert any("119 (" in t.get_text() for t in fig.axes[0].texts)
    # 7: outlier (Bonferroni) but not influential -> orange; 119 red
    assert fig.outliers == [7] and fig.influential == [119]
    ck = mc.model_diagnostics(lm).cooks_distance
    np.testing.assert_allclose(fig.axes[5].get_ylim()[1], ck[7] + 0.05)
    plt.close(fig)

    plt.close(fig)
    fig = mc.model_plot(lm, ylim=None)           # ylim=None: every point inside the axes
    assert fig.axes[0].get_xlim()[1] > 10 and fig.axes[4].get_xlim()[1] > 0.2
    plt.close(fig)

    fig = mc.model_plot(lm, smooth="lowess")     # as R's plot.lm: all points
    assert fig.smooth_excluded == []
    red = [ln for ln in fig.axes[0].lines if np.size(ln.get_xdata()) > 2][0]
    assert np.min(red.get_ydata()) < -5
    plt.close(fig)

    fig = mc.model_plot(lm, smooth=None)
    assert not [ln for ln in fig.axes[0].lines if np.size(ln.get_xdata()) > 2]
    plt.close(fig)
    with pytest.raises(ValueError):
        mc.model_plot(lm, smooth="loess")


def test_outlier_test_matches_car_outlierTest():
    # R: car::outlierTest(lm(y ~ x)) on the model_plot example
    from scipy import stats

    rng = np.random.default_rng(112)
    dl = pd.DataFrame({"x": rng.uniform(0, 10, 120)})
    dl["y"] = 1 + 0.5 * dl.x + rng.normal(size=120)
    dl.loc[7, "y"] += 6
    dl.loc[119, ["x", "y"]] = [22, 2]
    st = mc.model_diagnostics(smf.ols("y ~ x", dl).fit()).studentized
    np.testing.assert_allclose(st[[119, 7]], [-8.601781, 4.928200], rtol=1e-6)
    bonf = 120 * 2 * stats.t.sf(np.abs(st[[119, 7]]), 117)
    np.testing.assert_allclose(bonf, [4.967e-12, 3.313e-04], rtol=1e-3)


def test_dfbetas_plot_panels_zoom_single_term_and_hover():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backend_bases import MouseEvent

    rng = np.random.default_rng(112)
    dl = pd.DataFrame({"x": rng.uniform(0, 10, 120), "z": rng.normal(size=120)})
    dl["y"] = 1 + 0.5 * dl.x + rng.normal(size=120)
    dl.loc[119, ["x", "y"]] = [22, 2]                  # influential
    fit = smf.ols("y ~ x + z", dl).fit()
    dfb = mc.influence_measures(fit)["dfb_x"]

    fig = mc.dfbetas_plot(fit)
    assert list(fig.dfbetas.columns) == ["intercept", "x", "z"]
    ax = fig.axes[1]
    lo, hi = ax.get_ylim()
    assert lo > dfb[119]                                   # zoomed past 119
    assert hi >= 2 / np.sqrt(120)                          # thresholds visible
    assert any(t.get_text().startswith("119 (") for t in ax.texts)
    plt.close(fig)

    fig = mc.dfbetas_plot(fit, zoom=False)
    assert fig.axes[1].get_ylim()[0] <= dfb[119]
    plt.close(fig)

    fig = mc.dfbetas_plot(fit, terms="x", interactive=True)
    assert len([a for a in fig.axes if a.get_visible()]) == 1
    ax = fig.axes[0]
    fig.canvas.draw()
    xd, yd = ax.transData.transform((51, 0))
    ax._pmc_hover(MouseEvent("motion_notify_event", fig.canvas, xd, yd))
    tip = [t for t in ax.texts if t.get_visible() and "observation" in t.get_text()]
    assert tip and "observation 50 (row 51)" in tip[0].get_text()
    plt.close(fig)

    with pytest.raises(ValueError, match="unknown term"):
        mc.dfbetas_plot(fit, terms="w")


def test_discrete_negative_binomial_matches_glm_at_estimated_alpha():
    # offset model, as R's glm.nb(y ~ x + offset(log(hours)))
    rng = np.random.default_rng(31)
    n = 80
    d = pd.DataFrame({"x": rng.normal(size=n), "g": rng.choice(list("abc"), n),
                      "hours": rng.uniform(50, 500, n)})
    mu = d.hours / 100 * np.exp(0.3 * d.x)
    d["y"] = rng.negative_binomial(3, 3 / (3 + mu))
    off = np.log(d.hours)
    nb = smf.negativebinomial("y ~ x + g", d, offset=off).fit(disp=0, maxiter=200)
    glm = smf.glm("y ~ x + g", d, offset=off,
                  family=sm.families.NegativeBinomial(alpha=nb.params["alpha"])).fit()
    a, b = mc.influence_measures(nb), mc.influence_measures(glm)
    assert list(a.columns) == list(b.columns)              # no column for alpha
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), rtol=1e-3, atol=1e-4)
    da, db = mc.model_diagnostics(nb), mc.model_diagnostics(glm)
    np.testing.assert_allclose(da.studentized, db.studentized, rtol=1e-3, atol=1e-4)
    ta, tb = mc.model_tests(nb), mc.model_tests(glm)       # deviance residuals for both
    np.testing.assert_allclose(ta["statistic"], tb["statistic"], rtol=1e-3)
    pa = mc.partial_residual_plot(nb).partial_residuals
    pb = mc.partial_residual_plot(glm).partial_residuals
    np.testing.assert_allclose(pa.to_numpy(), pb.to_numpy(), rtol=1e-3, atol=1e-4)
    assert mc.condition_indices(nb).shape[1] == 1 + 4       # index + 4 coefficients
    mc.added_variable_plot(nb)
