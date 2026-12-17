"""compare_performance() against R performance 0.10.8 (see fixtures/compare)."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

import pymodelchecks as mc

FIX = Path(__file__).parent / "fixtures" / "compare"
REF = json.loads((FIX / "compare_reference.json").read_text())


def _read(name):
    d = pd.read_csv(FIX / name)
    d.columns = [c.replace(".", "_") for c in d.columns]
    return d


iris, mtcars, quine, sleep = (_read(f) for f in ("iris.csv", "mtcars.csv", "quine.csv", "sleepstudy.csv"))


def _link(name):
    # statsmodels < 0.14 names the link classes in lower case
    links = sm.families.links
    return getattr(links, name, None) or getattr(links, name.lower())


def _check(row, ref, skip=(), rtol=1e-6):
    for key, val in ref.items():
        if key in ("Name", "Model") or key in skip:
            continue
        got = row[key] if key in row else np.nan
        if val is None:
            assert pd.isna(got), key
        else:
            assert got == pytest.approx(val, rel=rtol, abs=1e-12), key


@pytest.fixture(scope="module")
def iris_lms():
    lm1 = smf.ols("Sepal_Length ~ Species", data=iris).fit()
    lm2 = smf.ols("Sepal_Length ~ Species + Petal_Length", data=iris).fit()
    lm3 = smf.ols("Sepal_Length ~ Species * Sepal_Width", data=iris).fit()
    return lm1, lm2, lm3


def test_same_kind_matches_r(iris_lms):
    lm1, lm2, lm3 = iris_lms
    out = mc.compare_performance(lm1, lm2, lm3)
    assert list(out.columns) == ["Name", "Model", "AIC", "AIC_wt", "AICc", "AICc_wt", "BIC", "BIC_wt",
                                 "R2", "R2_adjusted", "RMSE", "Sigma"]
    assert list(out["Name"]) == ["lm1", "lm2", "lm3"]  # variable names, like R
    assert set(out["Model"]) == {"OLS"}
    for row, ref in zip(out.to_dict("records"), REF["iris"]):
        _check(row, ref)


def test_rank_matches_r(iris_lms):
    lm1, lm2, lm3 = iris_lms
    out = mc.compare_performance(lm1, lm2, lm3, rank=True)
    assert list(out.columns) == ["Name", "Model", "R2", "R2_adjusted", "RMSE", "Sigma",
                                 "AIC_wt", "AICc_wt", "BIC_wt", "Performance_Score"]
    assert list(out["Name"]) == [r["Name"] for r in REF["iris_rank"]]
    for row, ref in zip(out.to_dict("records"), REF["iris_rank"]):
        _check(row, ref)


def test_names_keywords_and_dict(iris_lms):
    lm1, lm2, _ = iris_lms
    assert list(mc.compare_performance(a=lm1, b=lm2)["Name"]) == ["a", "b"]
    assert list(mc.compare_performance({"x": lm1, "y": lm2})["Name"]) == ["x", "y"]
    assert list(mc.compare_performance(lm1, lm2, names=["p", "q"])["Name"]) == ["p", "q"]
    with pytest.raises(ValueError):
        mc.compare_performance(lm1, lm2, names=["p"])
    with pytest.raises(ValueError):
        mc.compare_performance(lm1, metrics=["AIC", "nonsense"])


def test_metrics_subset(iris_lms):
    lm1, lm2, _ = iris_lms
    out = mc.compare_performance(lm1, lm2, metrics=["aic", "R2"])
    assert list(out.columns) == ["Name", "Model", "AIC", "AIC_wt", "R2"]


@pytest.fixture(scope="module")
def mixed_kinds():
    m1 = smf.ols("mpg ~ wt + cyl", data=mtcars).fit()
    m2 = smf.glm("vs ~ wt + mpg", data=mtcars, family=sm.families.Binomial()).fit()
    # powell reaches lme4's optimum; the default lbfgs stops a little short on this flat surface
    m3 = smf.mixedlm("Petal_Length ~ Sepal_Length", data=iris, groups="Species").fit(method="powell")
    return m1, m2, m3


def test_different_kinds_match_r(mixed_kinds):
    m1, m2, m3 = mixed_kinds
    with pytest.warns(UserWarning, match="not all models were fit from same data"):
        out = mc.compare_performance(m1, m2, m3)
    r_cols = list(REF["mixed_kinds"][0])
    ours = [c for c in out.columns if c not in ("Accuracy", "AUC")]
    assert ours == r_cols
    assert list(out["Model"]) == ["OLS", "GLM", "MixedLM"]
    for row, ref in zip(out.to_dict("records"), REF["mixed_kinds"]):
        # R's performance 0.10.8 scores binary models with dbinom(size = sum(y)); we use size 1
        _check(row, ref, skip=("Score_log", "Score_spherical"), rtol=1e-5)
    m2row = out.iloc[1]
    assert m2row["Score_log"] == pytest.approx(-m2row["Log_loss"])
    assert np.isnan(out.loc[0, "AUC"]) and np.isnan(out.loc[2, "Accuracy"])


def test_mixed_reml_estimator(mixed_kinds):
    _, _, m3 = mixed_kinds
    row = mc.model_performance(m3, estimator="REML").iloc[0]
    _check(row, REF["lmer_reml"][0], rtol=1e-5)
    slope = smf.mixedlm("Reaction ~ Days", data=sleep, groups="Subject", re_formula="~Days").fit()
    _check(mc.model_performance(slope, estimator="REML").iloc[0], REF["lmer_slope"][0], rtol=1e-5)
    assert m3.model.reml  # restored after the ML evaluation


@pytest.mark.parametrize("case", ["glm_gaussian", "glm_gamma", "glm_poisson", "glm_probit",
                                  "lm_weighted", "discrete_poisson", "discrete_probit", "glm_nb"])
def test_single_models_match_r(case):
    fams = sm.families
    fits = {
        "glm_gaussian": lambda: smf.glm("mpg ~ wt", data=mtcars).fit(),
        "glm_gamma": lambda: smf.glm("mpg ~ wt", data=mtcars, family=fams.Gamma(_link("Log")())).fit(),
        "glm_poisson": lambda: smf.glm("Days ~ Eth + Sex + Age", data=quine, family=fams.Poisson()).fit(),
        "glm_probit": lambda: smf.glm("vs ~ wt + mpg", data=mtcars,
                                      family=fams.Binomial(_link("Probit")())).fit(),
        "lm_weighted": lambda: smf.wls("mpg ~ wt", data=mtcars, weights=mtcars["hp"]).fit(),
        "discrete_poisson": lambda: smf.poisson("Days ~ Eth + Sex + Age", data=quine).fit(disp=0),
        "discrete_probit": lambda: smf.probit("vs ~ wt + mpg", data=mtcars).fit(disp=0),
        "glm_nb": lambda: smf.negativebinomial("Days ~ Eth + Sex + Age", data=quine).fit(disp=0),
    }
    ref_key = {"discrete_poisson": "glm_poisson", "discrete_probit": "glm_probit"}.get(case, case)
    row = mc.model_performance(fits[case]()).iloc[0]
    # Binary and NB scores: R 0.10.8 uses size = sum(y) for dbinom and size = exp(Pearson
    # dispersion) for dnbinom; we use the Bernoulli size and the fitted theta.
    skip = ("Score_log", "Score_spherical") if case in ("glm_probit", "discrete_probit", "glm_nb") else ()
    _check(row, REF[ref_key][0], skip=skip, rtol=2e-5)


def test_count_models_show_dispersion_and_r2():
    pois = smf.glm("Days ~ Eth + Sex + Age", data=quine, family=sm.families.Poisson()).fit()
    nb = smf.negativebinomial("Days ~ Eth + Sex + Age", data=quine).fit(disp=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = mc.compare_performance(pois=pois, nb=nb, rank=True)
    for col in ("Dispersion", "R2_Nagelkerke", "RMSE", "Score_log", "AIC_wt"):
        assert col in out.columns
    disp = out.set_index("Name")["Dispersion"]
    assert disp["pois"] == pytest.approx(pois.pearson_chi2 / pois.df_resid)
    assert disp["pois"] > 10 and 0.5 < disp["nb"] < 2  # quine is overdispersed
    assert out["Name"].iloc[0] == "nb"


def test_binary_models_show_accuracy_auc_rmse():
    a = smf.logit("vs ~ wt + mpg", data=mtcars).fit(disp=0)
    b = smf.logit("vs ~ mpg", data=mtcars).fit(disp=0)
    out = mc.compare_performance(a, b)
    for col in ("RMSE", "Accuracy", "AUC", "R2_Tjur", "PCP", "Log_loss"):
        assert out[col].notna().all(), col
    p, y = np.asarray(a.predict()), mtcars["vs"].to_numpy()
    assert out.loc[0, "Accuracy"] == pytest.approx(np.mean((p > 0.5) == (y == 1)))
    pos, neg = p[y == 1], p[y == 0]
    auc = np.mean([(pi > ni) + 0.5 * (pi == ni) for pi in pos for ni in neg])
    assert out.loc[0, "AUC"] == pytest.approx(auc)
    # Logit and the logistic GLM agree
    g = smf.glm("vs ~ wt + mpg", data=mtcars, family=sm.families.Binomial()).fit()
    pd.testing.assert_series_equal(mc.model_performance(a).iloc[0].drop("Sigma"),
                                   mc.model_performance(g).iloc[0].drop("Sigma"),
                                   check_names=False, rtol=1e-6)


def test_psis_loo_waic_and_stacking_match_r():
    la = pd.read_csv(FIX / "loglik_a.csv.gz").to_numpy()
    lb = pd.read_csv(FIX / "loglik_b.csv.gz").to_numpy()
    ref = REF["loo"]
    loo = mc.psis_loo(la)
    assert loo["elpd_loo"] == pytest.approx(ref["a"]["elpd"], rel=1e-10)
    assert loo["se_elpd_loo"] == pytest.approx(ref["a"]["elpd_se"], rel=1e-10)
    np.testing.assert_allclose(loo["pareto_k"], ref["a"]["pareto_k"], rtol=1e-8)
    assert mc.waic(la)["waic"] == pytest.approx(ref["a"]["waic"], rel=1e-10)
    with pytest.warns(UserWarning, match="Pareto k"):  # observation 5 has a heavy tail on purpose
        out = mc.compare_performance(a=la, b=lb)
    assert list(out.columns[:9]) == ["Name", "Model", "ELPD", "ELPD_SE", "LOOIC", "LOOIC_wt",
                                     "LOOIC_SE", "WAIC", "WAIC_wt"]
    assert out.loc[1, "LOOIC"] == pytest.approx(ref["b"]["looic"], rel=1e-10)
    np.testing.assert_allclose(out["LOOIC_wt"], ref["stacking"], atol=1e-4)
    # chains x draws x observations is flattened the same way
    assert mc.psis_loo(la.reshape(2, 200, -1))["elpd_loo"] == pytest.approx(loo["elpd_loo"])


def test_stacking_weights_interior():
    rng = np.random.default_rng(1)
    lpd = np.column_stack([rng.normal(-1, 0.5, 200), rng.normal(-1, 0.5, 200)])
    w = mc.compare.stacking_weights(lpd)
    assert w.sum() == pytest.approx(1) and np.all(w > 0.1)


def test_unsupported_model_is_dropped(iris_lms):
    lm1, lm2, _ = iris_lms
    with pytest.warns(UserWarning, match="not supported"):
        out = mc.compare_performance(lm1, lm2, "not a model")
    assert len(out) == 2


def test_multinomial_classification_matches_r():
    d = iris.assign(species_code=pd.Categorical(iris["Species"]).codes)
    mn = smf.mnlogit("species_code ~ Sepal_Length", data=d).fit(disp=0)
    row = mc.model_performance(mn).iloc[0]
    _check(row, REF["multinom"], rtol=2e-5)  # nnet and statsmodels stop at slightly different points
    assert mc.compare_performance(mn, mn.model.fit(disp=0), names=["a", "b"])["Model"].eq("MNLogit").all()


def test_multiclass_auc_equals_binary_auc_for_two_classes():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 80)
    p1 = np.clip(0.3 * y + rng.uniform(0, 0.7, 80), 0, 1)
    P = np.column_stack([1 - p1, p1])
    assert mc.compare._auc_multiclass(y, P) == pytest.approx(mc.compare._auc(y.astype(float), p1))
