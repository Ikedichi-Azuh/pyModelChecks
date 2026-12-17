import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

import pymodelchecks.simulated as dh

N = 400


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def _x(rng, n=N):
    x = rng.uniform(-1, 1, n)
    return x, sm.add_constant(x)


# ---------------------------------------------------------------------------
# core
# ---------------------------------------------------------------------------


def test_pit_continuous_is_uniform(rng):
    y = rng.normal(size=2000)
    sims = rng.normal(size=(2000, 300))
    res = dh.create_simulated_residuals(sims, y, integer_response=False, seed=1)
    assert res.scaled_residuals.min() >= 0 and res.scaled_residuals.max() <= 1
    assert dh.uniformity_test(res).p_value > 0.01


def test_pit_integer_is_uniform(rng):
    y = rng.poisson(2.0, 2000)
    sims = rng.poisson(2.0, (2000, 300))
    res = dh.create_simulated_residuals(sims, y, seed=1)
    assert res.integer_response
    assert dh.uniformity_test(res).p_value > 0.01


def test_create_dharma_transposes_and_validates(rng):
    y = rng.poisson(3, 50)
    sims = rng.poisson(3, (200, 50))  # (n_sim, n) like posterior predictive
    res = dh.create_simulated_residuals(sims, y)
    assert res.simulated_response.shape == (50, 200)
    with pytest.raises(ValueError):
        dh.create_simulated_residuals(rng.normal(size=(10, 10)), np.zeros(5))


def test_seed_reproducible(rng):
    x, X = _x(rng)
    y = rng.poisson(np.exp(0.5 + x))
    fit = sm.GLM(y, X, family=sm.families.Poisson()).fit()
    a = dh.simulate_residuals(fit, seed=3).scaled_residuals
    b = dh.simulate_residuals(fit, seed=3).scaled_residuals
    np.testing.assert_array_equal(a, b)


def test_quantile_function_norm(rng):
    res = dh.create_simulated_residuals(rng.normal(size=(100, 50)), rng.normal(size=100))
    z = res.residuals("norm")
    assert np.all(np.isfinite(z))


# ---------------------------------------------------------------------------
# correctly specified models: residuals should look uniform
# ---------------------------------------------------------------------------


def _fit_correct_models(rng):
    x, X = _x(rng)
    out = {}
    y = 1 + 2 * x + rng.normal(size=N)
    out["ols"] = sm.OLS(y, X).fit()
    out["glm_gauss"] = sm.GLM(y, X).fit()
    mu = np.exp(0.5 + x)
    out["glm_pois"] = sm.GLM(rng.poisson(mu), X, family=sm.families.Poisson()).fit()
    p = 1 / (1 + np.exp(-(0.3 + 1.5 * x)))
    out["glm_binom"] = sm.GLM(rng.binomial(1, p), X, family=sm.families.Binomial()).fit()
    k = rng.binomial(10, p)
    out["glm_binom_trials"] = sm.GLM(
        np.c_[k, 10 - k], X, family=sm.families.Binomial()
    ).fit()
    out["glm_gamma"] = sm.GLM(
        rng.gamma(2.0, mu / 2.0), X, family=sm.families.Gamma(sm.families.links.Log())
    ).fit()
    ynb = rng.negative_binomial(2.0, 2.0 / (2.0 + mu))
    out["glm_nb"] = sm.GLM(ynb, X, family=sm.families.NegativeBinomial(alpha=0.5)).fit()
    out["nb2"] = sm.NegativeBinomial(ynb, X).fit(disp=0)
    out["poisson"] = sm.Poisson(rng.poisson(mu), X).fit(disp=0)
    out["logit"] = sm.Logit(rng.binomial(1, p), X).fit(disp=0)
    out["glm_invgauss"] = sm.GLM(
        rng.wald(mu, 5.0), X, family=sm.families.InverseGaussian(sm.families.links.Log())
    ).fit()
    return out


def test_correct_models_pass(rng):
    for name, fit in _fit_correct_models(rng).items():
        res = dh.simulate_residuals(fit, n_sim=250, seed=1)
        assert res.n == N, name
        assert dh.uniformity_test(res).p_value > 0.01, name
        assert dh.dispersion_test(res).p_value > 0.01, name


def test_zero_inflated_poisson(rng):
    from statsmodels.discrete.count_model import ZeroInflatedPoisson

    x, X = _x(rng, 600)
    y = rng.poisson(np.exp(1 + x)) * (rng.uniform(size=600) > 0.3)
    fit = ZeroInflatedPoisson(y, X, exog_infl=np.ones((600, 1))).fit(disp=0, maxiter=500)
    res = dh.simulate_residuals(fit, seed=2)
    assert dh.zero_inflation_test(res).p_value > 0.05
    # an ordinary Poisson misses the extra zeros
    res_p = dh.simulate_residuals(sm.Poisson(y, X).fit(disp=0), seed=2)
    zi = dh.zero_inflation_test(res_p)
    assert zi.p_value < 0.01 and zi.statistic["ratio_obs_sim"] > 1


# ---------------------------------------------------------------------------
# misspecification is detected
# ---------------------------------------------------------------------------


def test_overdispersion_detected(rng):
    x, X = _x(rng)
    mu = np.exp(1 + x)
    y = rng.negative_binomial(1.0, 1.0 / (1.0 + mu))  # strongly overdispersed
    fit = sm.GLM(y, X, family=sm.families.Poisson()).fit()
    res = dh.simulate_residuals(fit, seed=1)
    d = dh.dispersion_test(res)
    assert d.p_value < 0.01 and d.statistic["dispersion"] > 1.5
    assert dh.dispersion_test(res, type="pearson", alternative="greater").p_value < 0.01


def test_underdispersion_detected(rng):
    x, X = _x(rng)
    y = np.round(np.exp(1.5 + 0.5 * x))  # deterministic counts
    fit = sm.GLM(y, X, family=sm.families.Poisson()).fit()
    d = dh.dispersion_test(dh.simulate_residuals(fit, seed=1))
    assert d.p_value < 0.01 and d.statistic["dispersion"] < 1


def test_missing_quadratic_detected_by_quantiles(rng):
    x, X = _x(rng)
    y = rng.poisson(np.exp(0.5 + 2 * x**2))
    fit = sm.GLM(y, X, family=sm.families.Poisson()).fit()
    res = dh.simulate_residuals(fit, seed=1)
    assert dh.quantile_test(res, predictor=x).p_value < 0.01


def test_quantiles_pass_correct_model(rng):
    x, X = _x(rng)
    y = rng.poisson(np.exp(0.5 + x))
    fit = sm.GLM(y, X, family=sm.families.Poisson()).fit()
    assert dh.quantile_test(dh.simulate_residuals(fit, seed=1)).p_value > 0.01


def test_outliers(rng):
    x, X = _x(rng)
    y = 1 + x + rng.normal(size=N)
    y[:10] += 15
    fit = sm.OLS(y, X).fit()
    res = dh.simulate_residuals(fit, n_sim=200, seed=1)
    t = dh.outlier_test(res)
    assert t.p_value < 0.01 and t.statistic["outliers"] >= 10
    tb = dh.outlier_test(res, type="bootstrap", n_boot=50, seed=1)
    assert tb.p_value < 0.05


def test_outliers_count_data_calibrated():
    # correct Poisson models at large n: the binomial expectation 2/(n_sim+1)
    # is too high for count data (ties), the default bootstrap is calibrated
    rng = np.random.default_rng(3)
    p_def, p_bin = [], []
    for r in range(20):
        x = rng.normal(size=1000)
        X = sm.add_constant(x)
        y = rng.poisson(np.exp(0.5 + 0.3 * x))
        fit = sm.GLM(y, X, family=sm.families.Poisson()).fit()
        res = dh.simulate_residuals(fit, n_sim=250, seed=r)
        t = dh.outlier_test(res, n_boot=100)
        assert t.name == "Outlier test (bootstrap)"
        p_def.append(t.p_value)
        p_bin.append(dh.outlier_test(res, type="binomial").p_value)
    assert np.mean(np.array(p_def) < 0.05) <= 0.15
    assert np.mean(np.array(p_bin) < 0.05) >= 0.3


def test_tweedie_glm():
    rng = np.random.default_rng(4)
    n = 400
    x = rng.normal(size=n)
    X = sm.add_constant(x)
    mu = np.exp(1 + 0.3 * x)
    y = rng.poisson(mu / 2) * rng.gamma(2.0, 1.0, n)
    fit = sm.GLM(y, X, family=sm.families.Tweedie(var_power=1.5)).fit()
    res = dh.simulate_residuals(fit, n_sim=500, seed=1)
    sims = res.simulated_response
    # variance of the simulations is phi * mu^p
    v = sims.var(axis=1) / (fit.scale * fit.mu**1.5)
    assert abs(np.median(v) - 1) < 0.1
    assert np.all(sims >= 0) and np.any(sims == 0)
    assert dh.uniformity_test(res).p_value > 0.001


def test_temporal_autocorrelation(rng):
    n = 300
    t = np.arange(n)
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.8 * e[i - 1] + rng.normal()
    y = 2 + e
    fit = sm.OLS(y, np.ones((n, 1))).fit()
    res = dh.simulate_residuals(fit, seed=1)
    assert dh.temporal_autocorrelation_test(res, t).p_value < 0.01
    perm = rng.permutation(n)
    y2 = 2 + rng.normal(size=n)
    res2 = dh.simulate_residuals(sm.OLS(y2, np.ones((n, 1))).fit(), seed=1)
    assert dh.temporal_autocorrelation_test(res2, perm).p_value > 0.01
    with pytest.raises(ValueError):
        dh.temporal_autocorrelation_test(res, np.zeros(n))


def test_spatial_autocorrelation(rng):
    n = 200
    xs, ys = rng.uniform(0, 10, n), rng.uniform(0, 10, n)
    field = np.sin(xs) + np.cos(ys)
    y = 1 + 2 * field + rng.normal(scale=0.5, size=n)
    fit = sm.OLS(y, np.ones((n, 1))).fit()
    res = dh.simulate_residuals(fit, seed=1)
    assert dh.spatial_autocorrelation_test(res, xs, ys).p_value < 0.001
    y2 = 1 + rng.normal(size=n)
    res2 = dh.simulate_residuals(sm.OLS(y2, np.ones((n, 1))).fit(), seed=1)
    assert dh.spatial_autocorrelation_test(res2, xs, ys).p_value > 0.01


def test_phylogenetic_autocorrelation(rng):
    # block "clades": species in the same clade share an effect
    n_clade, per = 10, 15
    clade = np.repeat(np.arange(n_clade), per)
    C = (clade[:, None] == clade[None, :]).astype(float) * 0.8
    np.fill_diagonal(C, 1.0)
    y = rng.normal(size=n_clade)[clade] * 2 + rng.normal(size=clade.shape[0])
    fit = sm.OLS(y, np.ones((clade.shape[0], 1))).fit()
    res = dh.simulate_residuals(fit, seed=1)
    assert dh.phylogenetic_autocorrelation_test(res, correlation_matrix=C).p_value < 0.001


def test_morans_i_matches_known_value():
    # perfectly alternating pattern on a line -> strongly negative I
    v = np.array([0, 1, 0, 1, 0, 1, 0, 1], float)
    W = np.zeros((8, 8))
    for i in range(7):
        W[i, i + 1] = W[i + 1, i] = 1
    from pymodelchecks.simulated.diagnostics import morans_i

    I, EI, sd, p = morans_i(v, W)
    assert I < -0.9 and EI == pytest.approx(-1 / 7)



def test_morans_i_matches_ape():
    # reference values from ape::Moran.I(r, 1/dist), as used by DHARMa
    x = np.array([0.1, 0.4, 0.35, 0.8, 0.9, 0.2, 0.55, 0.7, 0.05, 0.95])
    y = np.array([0.3, 0.1, 0.8, 0.6, 0.2, 0.9, 0.45, 0.95, 0.6, 0.5])
    r = np.array([0.12, 0.3, 0.85, 0.7, 0.4, 0.9, 0.5, 0.99, 0.6, 0.2])
    D = np.sqrt((x[:, None] - x) ** 2 + (y[:, None] - y) ** 2)
    W = np.where(D > 0, 1 / np.where(D > 0, D, 1), 0)
    from pymodelchecks.simulated.diagnostics import morans_i

    I, EI, sd, p = morans_i(r, W)
    assert I == pytest.approx(0.0268950316502, abs=1e-10)
    assert sd == pytest.approx(0.0701624826965, abs=1e-10)
    assert p == pytest.approx(0.0491888974523, abs=1e-10)

def test_recalculate_residuals(rng):
    x, X = _x(rng)
    y = rng.poisson(np.exp(0.5 + x))
    res = dh.simulate_residuals(sm.GLM(y, X, family=sm.families.Poisson()).fit(), seed=1)
    g = np.repeat(np.arange(40), N // 40)
    agg = dh.recalculate_residuals(res, g)
    assert agg.n == 40
    assert agg.observed_response.sum() == y.sum()


def test_categorical(rng):
    g = np.repeat(np.array(["a", "b", "c"]), 100)
    y = rng.normal(size=300) * np.where(g == "c", 3, 1)
    res = dh.simulate_residuals(sm.OLS(y, np.ones((300, 1))).fit(), seed=1)
    assert dh.categorical_test(res, g).p_value < 0.01


# ---------------------------------------------------------------------------
# mixed models
# ---------------------------------------------------------------------------


def _mixed_data(rng, n_groups=40, per=10, sd_re=1.0, slope_re=False):
    g = np.repeat(np.arange(n_groups), per)
    x = rng.normal(size=g.shape[0])
    b0 = rng.normal(scale=sd_re, size=n_groups)
    b1 = rng.normal(scale=0.5, size=n_groups) if slope_re else 0 * b0
    y = 1 + 0.5 * x + b0[g] + b1[g] * x + rng.normal(size=g.shape[0])
    return pd.DataFrame({"y": y, "x": x, "g": g})


def test_mixedlm_unconditional_and_conditional(rng):
    d = _mixed_data(rng)
    fit = smf.mixedlm("y ~ x", d, groups="g").fit()
    for cond in (False, True):
        res = dh.simulate_residuals(fit, seed=1, conditional=cond)
        assert dh.dispersion_test(res).p_value > 0.01
    res = dh.simulate_residuals(fit, seed=1)
    assert res.info["conditional"]  # DHARMa >= 0.5.0 default
    assert dh.uniformity_test(res).p_value > 0.01


def test_mixedlm_random_slope(rng):
    d = _mixed_data(rng, slope_re=True)
    fit = smf.mixedlm("y ~ x", d, groups="g", re_formula="~x").fit()
    res = dh.simulate_residuals(fit, seed=1)
    assert res.simulated_response.shape == (d.shape[0], 250)
    assert dh.dispersion_test(res).p_value > 0.01


def test_mixedlm_variance_components(rng):
    d = _mixed_data(rng)
    d["sub"] = rng.integers(0, 3, d.shape[0])
    fit = smf.mixedlm("y ~ x", d, groups="g", vc_formula={"sub": "0 + C(sub)"}).fit()
    # unconditional, to test the variance-component draws; conditional
    # residuals are underdispersed here (120 BLUPs for 400 observations
    # absorb part of the residual variance), as they are in DHARMa
    res = dh.simulate_residuals(fit, seed=1, conditional=False)
    assert dh.dispersion_test(res).p_value > 0.01


def test_mixedlm_missing_random_effect_shows_in_grouped_residuals(rng):
    d = _mixed_data(rng, sd_re=1.5)
    fit = smf.ols("y ~ x", d).fit()  # ignores grouping
    res = dh.simulate_residuals(fit, seed=1)
    agg = dh.recalculate_residuals(res, d["g"].to_numpy())
    assert dh.dispersion_test(agg).p_value < 0.01


def test_bayes_mixed_glm(rng):
    from statsmodels.genmod.bayes_mixed_glm import PoissonBayesMixedGLM

    d = _mixed_data(rng, sd_re=0.5)
    d["y"] = rng.poisson(np.exp(0.2 + 0.5 * d["x"] + rng.normal(scale=0.5, size=40)[d["g"]]))
    model = PoissonBayesMixedGLM.from_formula("y ~ x", {"g": "0 + C(g)"}, d)
    fit = model.fit_vb()
    res = dh.simulate_residuals(fit, seed=1)
    assert res.integer_response
    assert dh.dispersion_test(res).p_value > 0.01


# ---------------------------------------------------------------------------
# extension & plotting
# ---------------------------------------------------------------------------


def test_unsupported_model_message():
    with pytest.raises(NotImplementedError, match="create_simulated_residuals"):
        dh.simulate_residuals(object())


def test_register_simulator(rng):
    class MyModel:
        def __init__(self, y):
            self.y = y

    def sim(m, n_sim, rng_, **kw):
        s = rng_.normal(size=(m.y.shape[0], n_sim))
        return dh.SimulationOutput(s, m.y, np.zeros_like(m.y), False, {})

    dh.register_simulator(lambda m: isinstance(m, MyModel), sim)
    res = dh.simulate_residuals(MyModel(rng.normal(size=100)), seed=1)
    assert res.n == 100


def test_plots_run(rng, tmp_path):
    import matplotlib.pyplot as plt

    x, X = _x(rng)
    y = rng.poisson(np.exp(0.5 + x))
    res = dh.simulate_residuals(sm.GLM(y, X, family=sm.families.Poisson()).fit(), seed=1)
    fig = dh.simulated_residual_plot(res)
    fig.savefig(tmp_path / "main.png")
    dh.simulated_residual_vs_plot(res, form=np.where(x > 0, "pos", "neg"))
    dh.simulated_residual_hist(res)
    from pymodelchecks.simulated.plotting import spatial_residual_plot, temporal_residual_plot

    temporal_residual_plot(res, np.arange(N))
    spatial_residual_plot(res, x, rng.uniform(size=N))
    dh.dispersion_test(res, plot=True)
    dh.zero_inflation_test(res, plot=True)
    out = dh.residual_tests(res, plot=True)
    assert set(out) >= {"uniformity", "dispersion", "outliers"}
    plt.close("all")


def test_mixedlm_no_spurious_quantile_trend(rng):
    d = _mixed_data(rng, sd_re=1.2)
    fit = smf.mixedlm("y ~ x", d, groups="g").fit()
    res = dh.simulate_residuals(fit, seed=1, conditional=False)
    assert dh.quantile_test(res).p_value > 0.01


def test_create_data_and_manual_create_dharma():
    data = dh.example_data(sample_size=200, overdispersion=0.5, family="poisson", seed=1)
    assert {"observedResponse", "Environment1", "group"} <= set(data.columns)
    fit = smf.glm("observedResponse ~ Environment1", data, family=sm.families.Poisson()).fit()

    def simulate_poisson_glm(fitted_model, n, rng):
        pred = fitted_model.predict()
        return rng.poisson(pred[:, None], size=(pred.shape[0], n))

    sim = simulate_poisson_glm(fit, 250, np.random.default_rng(1))
    res = dh.create_simulated_residuals(
        simulated_response=sim,
        observed_response=data["observedResponse"],
        fitted_predicted_response=fit.predict(),
        integer_response=True,
        seed=1,
    )
    assert res.n == 200 and res.n_sim == 250
    # overdispersion 0.5 plus the ignored group effect -> clearly overdispersed
    assert dh.dispersion_test(res).statistic["dispersion"] > 1.5
    for fam in ("binomial", "gaussian"):
        assert dh.example_data(50, family=fam, seed=2).shape[0] == 50
    with pytest.raises(ValueError):
        dh.example_data(family="gamma")


# ---------------------------------------------------------------------------
# GAMs
# ---------------------------------------------------------------------------


def _wiggly_counts(rng, n=400):
    x = rng.uniform(-1, 1, n)
    y = rng.poisson(np.exp(1 + np.sin(3 * x)))
    return x, y


def test_statsmodels_glmgam(rng):
    from statsmodels.gam.api import BSplines, GLMGam

    x, y = _wiggly_counts(rng)
    bs = BSplines(x[:, None], df=[10], degree=[3])
    gam = GLMGam(y, np.ones((x.size, 1)), smoother=bs, alpha=[0.5],
                 family=sm.families.Poisson()).fit()
    res = dh.simulate_residuals(gam, seed=1)
    assert res.integer_response
    assert dh.uniformity_test(res).p_value > 0.01
    assert dh.quantile_test(res, predictor=x).p_value > 0.01
    # a straight-line GLM misses the wiggle
    glm = sm.GLM(y, sm.add_constant(x), family=sm.families.Poisson()).fit()
    assert dh.quantile_test(dh.simulate_residuals(glm, seed=1), predictor=x).p_value < 0.01


def test_pygam_models(rng):
    pygam = pytest.importorskip("pygam")
    from pygam import LinearGAM, LogisticGAM, PoissonGAM, GammaGAM, s

    x, y = _wiggly_counts(rng)
    X = x[:, None]
    gam = PoissonGAM(s(0)).fit(X, y)
    res = dh.simulate_residuals(gam, X=X, y=y, seed=1)
    assert res.integer_response and res.n == x.size
    assert dh.uniformity_test(res).p_value > 0.01
    assert dh.dispersion_test(res).p_value > 0.01
    assert dh.quantile_test(res, predictor=x).p_value > 0.01

    yl = np.sin(3 * x) + rng.normal(scale=0.3, size=x.size)
    lin = LinearGAM(s(0)).fit(X, yl)
    assert dh.uniformity_test(dh.simulate_residuals(lin, X=X, y=yl, seed=1)).p_value > 0.01

    yb = rng.binomial(1, 1 / (1 + np.exp(-2 * np.sin(3 * x))))
    logit = LogisticGAM(s(0)).fit(X, yb)
    assert dh.simulate_residuals(logit, X=X, y=yb, seed=1).integer_response

    yg = rng.gamma(2.0, np.exp(1 + np.sin(3 * x)) / 2.0)
    gg = GammaGAM(s(0)).fit(X, yg)
    # the shape is the ML estimate (as MASS::gamma.shape), true value 2
    res_g = dh.simulate_residuals(gg, X=X, y=yg, seed=1)
    td = dh.dispersion_test(res_g)
    assert td.p_value > 0.01 and dh.uniformity_test(res_g).p_value > 0.01

    from pygam import InvGaussGAM

    yi = rng.wald(np.exp(1 + np.sin(3 * x)), 4.0)
    ig = InvGaussGAM(s(0)).fit(X, yi)
    res_ig = dh.simulate_residuals(ig, X=X, y=yi, seed=1)
    assert dh.uniformity_test(res_ig).p_value > 0.01

    with pytest.raises(ValueError, match="X=X, y=y"):
        dh.simulate_residuals(gam)


# ---------------------------------------------------------------------------
# GLS / GLSAR and rotation
# ---------------------------------------------------------------------------


def _ar1_data(rng, n=300, rho=0.7):
    x = rng.uniform(-1, 1, n)
    e = np.zeros(n)
    e[0] = rng.normal() / np.sqrt(1 - rho**2)
    for t in range(1, n):
        e[t] = rho * e[t - 1] + rng.normal()
    return x, 1 + 2 * x + e


def test_ols_on_ar1_flags_autocorrelation_glsar_fixes_it(rng):
    x, y = _ar1_data(rng)
    X = sm.add_constant(x)
    t = np.arange(x.size)
    ols = dh.simulate_residuals(sm.OLS(y, X).fit(), seed=1)
    assert dh.temporal_autocorrelation_test(ols, t).p_value < 0.01

    model = sm.GLSAR(y, X, rho=1)
    fit = model.iterative_fit(maxiter=10)
    res = dh.simulate_residuals(fit, seed=1)  # rotated with the fitted AR(1)
    assert res.info.get("rotation")
    assert dh.temporal_autocorrelation_test(res, t).p_value > 0.01
    assert dh.uniformity_test(res).p_value > 0.01
    assert dh.dispersion_test(res).p_value > 0.01
    # without rotation, residuals keep the (modelled) autocorrelation
    raw = dh.simulate_residuals(fit, seed=1, rotation=None)
    assert dh.temporal_autocorrelation_test(raw, t).p_value < 0.01


def test_gls_with_known_covariance(rng):
    n, rho = 200, 0.6
    idx = np.arange(n)
    sigma = rho ** np.abs(idx[:, None] - idx[None, :])
    x = rng.uniform(-1, 1, n)
    y = 1 + x + np.linalg.cholesky(sigma) @ rng.normal(size=n) * 1.5
    fit = sm.GLS(y, sm.add_constant(x), sigma=sigma).fit()
    res = dh.simulate_residuals(fit, seed=1)
    assert dh.temporal_autocorrelation_test(res, idx).p_value > 0.01
    assert dh.uniformity_test(res).p_value > 0.01
    # plain GLS without sigma behaves like OLS
    ols_like = dh.simulate_residuals(sm.GLS(y, sm.add_constant(x)).fit(), seed=1)
    assert dh.temporal_autocorrelation_test(ols_like, idx).p_value < 0.01


def test_rotation_errors_and_empirical(rng):
    x, X = _x(rng)
    y = rng.poisson(np.exp(0.5 + x))
    fit = sm.GLM(y, X, family=sm.families.Poisson()).fit()
    with pytest.raises(ValueError, match="rotation='model'"):
        dh.simulate_residuals(fit, rotation="model")
    # create_dharma with an empirical rotation on correlated simulations
    n, n_sim = 60, 2000
    idx = np.arange(n)
    cov = 0.8 ** np.abs(idx[:, None] - idx[None, :])
    L = np.linalg.cholesky(cov)
    sims = L @ rng.normal(size=(n, n_sim))
    obs = L @ rng.normal(size=n)
    res = dh.create_simulated_residuals(sims, obs, rotation="empirical", seed=1)
    assert res.info["rotation"]
    assert dh.temporal_autocorrelation_test(res, idx).p_value > 0.01


# ---------------------------------------------------------------------------
# Beta regression
# ---------------------------------------------------------------------------


def _beta_data(rng, n=500, phi_slope=0.0):
    x = rng.uniform(-1, 1, n)
    mu = 1 / (1 + np.exp(-(0.2 + x)))
    phi = np.exp(2 + phi_slope * x)
    return x, rng.beta(mu * phi, (1 - mu) * phi)


def test_beta_model(rng):
    from statsmodels.othermod.betareg import BetaModel

    x, y = _beta_data(rng)
    X = sm.add_constant(x)
    fit = BetaModel(y, X).fit(disp=0)
    res = dh.simulate_residuals(fit, seed=1)
    assert not res.integer_response
    assert np.all((res.simulated_response > 0) & (res.simulated_response < 1))
    assert dh.uniformity_test(res).p_value > 0.01
    assert dh.dispersion_test(res).p_value > 0.01
    assert dh.quantile_test(res).p_value > 0.01


def test_beta_model_precision_submodel(rng):
    from statsmodels.othermod.betareg import BetaModel

    x, y = _beta_data(rng, n=800, phi_slope=2.0)
    X = sm.add_constant(x)
    # constant precision misses the change in spread along x
    const = dh.simulate_residuals(BetaModel(y, X).fit(disp=0), seed=1)
    assert dh.quantile_test(const, predictor=x).p_value < 0.01
    # modelling the precision fixes it
    full = BetaModel(y, X, exog_precision=X).fit(disp=0)
    res = dh.simulate_residuals(full, seed=1)
    assert dh.quantile_test(res, predictor=x).p_value > 0.01
    assert dh.uniformity_test(res).p_value > 0.01


def test_durbin_watson_matches_lmtest():
    """Same DW statistic and p-values as lmtest::dwtest (exact for n < 100,
    normal approximation otherwise), which DHARMa uses."""
    import json
    from pathlib import Path

    from pymodelchecks.simulated.diagnostics import _dwtest

    ref = json.loads((Path(__file__).parent / "fixtures" / "dwtest_reference.json").read_text())
    alt = {"two.sided": "two-sided", "greater": "greater", "less": "less"}
    for row in ref["reference"]:
        e = np.asarray(ref["residuals"][str(row["n"])])
        dw, p = _dwtest(e, alt[row["alt"]])
        assert dw == pytest.approx(row["dw"], abs=1e-10)
        assert p == pytest.approx(row["p"], abs=1e-6)


def test_create_data_rejects_negative_overdispersion():
    with pytest.raises(ValueError):
        dh.example_data(overdispersion=-0.5)


def test_create_data_group_is_categorical_and_plots_as_boxes():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    d = dh.example_data(sample_size=120, num_groups=3, seed=1)
    assert str(d["group"].dtype) == "category"
    fit = smf.glm("observedResponse ~ Environment1", d, family=sm.families.Poisson()).fit()
    res = dh.simulate_residuals(fit, seed=1)
    _, ax = plt.subplots()
    dh.simulated_residual_vs_plot(res, form=d["group"], ax=ax)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["0", "1", "2"]
    plt.close("all")
def test_sim_p_matches_dharma_getP():
    # DHARMa's getP(): plain share of simulations, so 0 when the observed
    # value lies outside all of them (no +1 correction)
    from pymodelchecks.simulated.diagnostics import _sim_p
    sims = np.arange(1.0, 11.0)
    assert _sim_p(100.0, sims, "two-sided") == 0.0
    assert _sim_p(100.0, sims, "greater") == 0.0
    assert _sim_p(100.0, sims, "less") == 1.0
    assert _sim_p(3.0, sims, "two-sided") == min(1.0, 2 * min(0.8, 0.3))


def test_plot_residuals_keeps_factor_level_order():
    import matplotlib
    matplotlib.use("Agg")
    import pandas as pd
    rng = np.random.default_rng(0)
    n = 90
    g = pd.Categorical(rng.choice(["white", "black", "other"], n),
                       categories=["white", "black", "other"])
    y = rng.poisson(3, n)
    res = dh.create_simulated_residuals(rng.poisson(3, (n, 100)), y, seed=1)
    ax = dh.simulated_residual_vs_plot(res, form=pd.Series(g))
    assert [t.get_text() for t in ax.get_xticklabels()] == ["white", "black", "other"]


def test_plot_residuals_few_unique_predictions_as_factor():
    # DHARMa: < 10 distinct predictions with > 10 observations each -> box plots
    import matplotlib
    matplotlib.use("Agg")
    rng = np.random.default_rng(1)
    mu = np.repeat([1.0, 2.0, 4.0], 40)
    res = dh.create_simulated_residuals(rng.poisson(mu[:, None], (120, 100)), rng.poisson(mu),
                           fitted_predicted_response=mu, seed=1)
    ax = dh.simulated_residual_vs_plot(res)
    # rank-transformed levels (average rank / largest rank), as DHARMa
    assert [t.get_text() for t in ax.get_xticklabels()] == ["0.204", "0.602", "1"]   # R: rank(x) / max(rank(x))
    assert ax.get_xlabel().endswith("(rank transformed) (catPred)")
    ax2 = dh.simulated_residual_vs_plot(res, as_factor=False)
    assert "rank transformed" in ax2.get_xlabel()


def test_bh_matches_r_p_adjust():
    from pymodelchecks.simulated.diagnostics import _bh
    np.testing.assert_allclose(_bh(np.array([0.01, 0.04, 0.03, 0.5])),
                               [0.04, 0.0533333333, 0.0533333333, 0.5])


def test_factor_boxes_red_when_group_ks_significant():
    import matplotlib
    import matplotlib.colors as mcolors
    matplotlib.use("Agg")
    rng = np.random.default_rng(2)
    mu = np.repeat([1.0, 2.0, 4.0], 60)
    y = rng.negative_binomial(0.5, 0.5 / (0.5 + mu))        # overdispersed
    res = dh.create_simulated_residuals(rng.poisson(mu[:, None], (180, 200)), y,
                           fitted_predicted_response=mu, seed=1)
    ax = dh.simulated_residual_vs_plot(res)
    faces = [mcolors.to_hex(p.get_facecolor()) for p in ax.patches]
    assert "#f4b6b6" in faces


def test_gamma_shape_matches_mass():
    # reference: MASS::gamma.shape(glm(y ~ x, family = Gamma(link = "log")))
    x = np.arange(1.0, 13.0)
    y = np.array([2.1, 1.5, 3.8, 2.9, 5.2, 3.1, 7.9, 4.4, 9.8, 6.1, 12.5, 8.0])
    fit = sm.GLM(y, sm.add_constant(x),
                 family=sm.families.Gamma(sm.families.links.Log())).fit()
    res = dh.simulate_residuals(fit, seed=1)
    assert res.info["shape"] == pytest.approx(10.1892089016, rel=1e-8)


def test_python_gls_spatial(rng):
    pytest.importorskip("python_gls")
    from python_gls import GLS
    from python_gls.correlation import CorExp

    n = 120
    xy = rng.uniform(0, 10, size=(n, 2))
    D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    C = np.exp(-D / 2.0)
    e = np.linalg.cholesky(C + 1e-10 * np.eye(n)) @ rng.normal(size=n)
    d = pd.DataFrame({"y": 1 + 0.5 * xy[:, 0] + e, "x1": xy[:, 0]})
    cor = CorExp(nugget=True)
    cor.set_coordinates(0, xy)
    fit = GLS.from_formula("y ~ x1", data=d, correlation=cor, method="ML").fit()
    res = dh.simulate_residuals(fit, seed=1)
    assert res.info["rotation"]
    assert dh.spatial_autocorrelation_test(res, x=xy[:, 0], y=xy[:, 1]).p_value > 0.01
    assert dh.uniformity_test(res).p_value > 0.01
    # without the correlation structure the residuals are autocorrelated
    ols = dh.simulate_residuals(sm.OLS(d["y"], sm.add_constant(d["x1"])).fit(), seed=1)
    assert dh.spatial_autocorrelation_test(ols, x=xy[:, 0], y=xy[:, 1]).p_value < 0.01


def test_acf_spikes_beyond_bounds_are_red():
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex
    from pymodelchecks.simulated.plotting import ALERT

    rng = np.random.default_rng(5)
    n = 200
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.7 * e[i - 1] + rng.normal()
    t = np.arange(n)
    fit = sm.OLS(1 + e, np.ones((n, 1))).fit()
    res = dh.simulate_residuals(fit, seed=1)
    dh.temporal_autocorrelation_test(res, time=t, plot=True)
    acf_ax = plt.gcf().axes[1]
    colours = {to_hex(c) for coll in acf_ax.collections for c in coll.get_colors()}
    assert ALERT in colours
    plt.close("all")


def test_temporal_plot_has_pacf_panel():
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex
    from pymodelchecks.simulated.plotting import ALERT, temporal_residual_plot

    rng = np.random.default_rng(5)
    n = 200
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.7 * e[i - 1] + rng.normal()
    fit = sm.OLS(1 + e, np.ones((n, 1))).fit()
    res = dh.simulate_residuals(fit, seed=1)
    axes = temporal_residual_plot(res, np.arange(n))
    assert len(axes) == 3 and axes[2].get_ylabel() == "Partial ACF"
    # AR(1): the lag-1 partial autocorrelation is beyond the bounds (red)
    red = [c for c in axes[2].collections
           if ALERT in {to_hex(x) for x in c.get_colors()}]
    assert red and red[0].get_segments()[0][0][0] == 1
    # lag 0 is shown, equals 1 and is never red
    segs = [seg for c in axes[2].collections for seg in c.get_segments()]
    lag0 = [seg for seg in segs if seg[0][0] == 0]
    assert len(lag0) == 1 and np.isclose(lag0[0][1][1], 1.0)
    assert all(seg[0][0] != 0 for seg in red[0].get_segments())
    assert len(temporal_residual_plot(res, np.arange(n), pacf=False)) == 2
    plt.close("all")


def test_temporal_test_result_below_panels():
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(5)
    n = 200
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.7 * e[i - 1] + rng.normal()
    res = dh.simulate_residuals(sm.OLS(1 + e, np.ones((n, 1))).fit(), seed=1)
    dh.temporal_autocorrelation_test(res, time=np.arange(n), plot=True)
    fig = plt.gcf()
    assert fig._supxlabel is not None and "Durbin-Watson" in fig._supxlabel.get_text()
    assert all(not a.texts for a in fig.axes)
    plt.close("all")


def test_quantile_curves_smooth_for_small_n():
    # n = 32 with a correct model: the quantile curves must not chase the
    # points (they did, the Schwarz criterion picking near-interpolation)
    from scipy.special import expit

    n = 32
    rng = np.random.default_rng(7)
    x = rng.uniform(205, 450, n)
    mu = expit(-3.9 + 0.0073 * x)
    worst = 0.0
    for s in range(10):
        r = np.random.default_rng(s)
        y = r.beta(26 * mu, 26 * (1 - mu))
        sims = r.beta(26 * mu, 26 * (1 - mu), size=(200, n)).T
        res = dh.create_simulated_residuals(sims, y, mu, seed=s)
        curves = dh.quantile_test(res).details["curves"]
        for q in curves:
            c = np.asarray(curves[q][1])
            g = np.linspace(0, 1, c.shape[0])
            line = np.polyval(np.polyfit(g, c, 1), g)
            worst = max(worst, float(np.max(np.abs(c - line))))
    assert worst < 0.12


def test_quantile_curve_still_bends_for_real_pattern():
    rng = np.random.default_rng(3)
    n = 60
    x = np.sort(rng.uniform(-2, 2, n))
    r = np.clip(0.3 + 0.1 * x**2 + rng.uniform(-0.15, 0.15, n), 0, 1)  # U-shape
    sims = rng.uniform(size=(n, 250))
    res = dh.create_simulated_residuals(sims, r, x, seed=1)
    curve = np.asarray(dh.quantile_test(res, predictor=x).details["curves"][0.5][1])
    mid = curve[len(curve) // 2]
    assert curve[0] - mid > 0.15 and curve[-1] - mid > 0.15
