"""Compare the formal tests, influence measures, partial-residual and
added-variable plots, condition indices and the Hosmer-Lemeshow test with R.

The reference numbers in fixtures/extra_reference.json were produced by
fixtures/make_extra_reference.R (R 4.3, lmtest, car) from fixtures/extra_data.csv.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import statsmodels.api as sm  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402

import pymodelchecks as mc  # noqa: E402

FIX = Path(__file__).parent / "fixtures"
REF = json.loads((FIX / "extra_reference.json").read_text())
DATA = pd.read_csv(FIX / "extra_data.csv")

ROWS = {"bp": "Breusch-Pagan", "white": "White", "gq": "Goldfeld-Quandt",
        "reset": "RESET", "shapiro": "Shapiro-Wilk", "dw": "Durbin-Watson",
        "bg2": "Breusch-Godfrey"}


@pytest.mark.parametrize("n", [80, 150])     # exact DW p-value below 100, normal approx. above
# (lmtest uses Farebrother's algorithm, we use Imhof's: tiny p-values agree to 1e-6)
def test_model_tests_match_lmtest(n):
    d = DATA.iloc[:n]
    tab = mc.model_tests(smf.ols("y ~ x + z", d).fit(), order_by=d.x, lags=2)
    ref = REF[f"tests_n{n}"]
    for key, row in ROWS.items():
        np.testing.assert_allclose(tab.loc[row, "statistic"], ref[key]["statistic"], rtol=1e-6)
        np.testing.assert_allclose(tab.loc[row, "p_value"], ref[key]["p"], rtol=1e-4, atol=1e-6)
    # Ljung-Box with 5 lags
    lb = mc.model_tests(smf.ols("y ~ x + z", d).fit(), lags=5).loc["Ljung-Box"]
    np.testing.assert_allclose(lb["statistic"], ref["lb"]["statistic"], rtol=1e-6)
    np.testing.assert_allclose(lb["p_value"], ref["lb"]["p"], rtol=1e-6)
    runs = mc.model_tests(smf.ols("y ~ x + z", d).fit()).loc["Runs"]
    np.testing.assert_allclose(runs["statistic"], ref["runs"]["statistic"], rtol=1e-8)
    np.testing.assert_allclose(runs["p_value"], ref["runs"]["p"], rtol=1e-6)


def _infl(fit, ref, rtol=1e-6):
    vals = mc.influence_measures(fit)
    flags = mc.influence_measures(fit, flags=True)
    np.testing.assert_allclose(vals.to_numpy(),
                               np.asarray(ref["values"]), rtol=rtol, atol=1e-7)
    np.testing.assert_array_equal(flags.to_numpy(), np.asarray(ref["inf"]))
    assert mc.influence_measures(fit, flags="r_rules").equals(flags)
    scr = mc.influence_measures(fit, flags="screening")
    th = mc.influence_thresholds(fit)["screening"]
    np.testing.assert_array_equal(scr["cook_d"], vals["cook_d"] > 4 / len(vals))
    assert th["Cook's distance"] == 4 / len(vals)


def test_influence_measures_match_r():
    # same column order as R: intercept, x, z, g dummies
    d = DATA.assign(gb=(DATA.g == "b").astype(float), gc=(DATA.g == "c").astype(float))
    _infl(smf.ols("y ~ x + z + gb + gc", d).fit(), REF["influence_lm"])
    _infl(smf.glm("count ~ x + z", DATA, family=sm.families.Poisson()).fit(),
          REF["influence_pois"], rtol=1e-4)   # IRLS stops at slightly different points


def test_partial_residuals_and_av_match_r():
    fig = mc.partial_residual_plot(smf.ols("y ~ x + z + C(g)", DATA).fit())
    pr = fig.partial_residuals
    ref = np.asarray(REF["partial_lm"])
    np.testing.assert_allclose(pr[["x", "z", "C(g)"]].to_numpy(), ref, rtol=1e-6, atol=1e-10)
    plt.close(fig)
    fig = mc.partial_residual_plot(smf.glm("count ~ x + z", DATA, family=sm.families.Poisson()).fit())
    np.testing.assert_allclose(fig.partial_residuals.to_numpy(), np.asarray(REF["partial_pois"]),
                               rtol=1e-6, atol=1e-10)
    plt.close(fig)
    fig = mc.added_variable_plot(smf.ols("y ~ x + z + C(g)", DATA).fit())
    for nm in ("x", "z"):
        np.testing.assert_allclose(np.column_stack(fig.added_variable[nm]),
                                   np.asarray(REF[f"av_{nm}"]), rtol=1e-6, atol=1e-10)
    plt.close(fig)


def test_condition_indices_match_r():
    ci = mc.condition_indices(smf.ols("y ~ x + z", DATA).fit())
    np.testing.assert_allclose(ci["condition_index"], REF["cond_index"], rtol=1e-8)
    np.testing.assert_allclose(ci.drop(columns="condition_index").to_numpy(),
                               np.asarray(REF["cond_prop"]), rtol=1e-6, atol=1e-12)


def test_hosmer_lemeshow_and_brier_match_r():
    r = mc.binary_diagnostics(smf.glm("yb ~ x + z", DATA, family=sm.families.Binomial()).fit(),
                              plot=False)
    np.testing.assert_allclose(r.hosmer_lemeshow, REF["hoslem"]["statistic"], rtol=1e-5)
    np.testing.assert_allclose(r.brier, REF["hoslem"]["brier"], rtol=1e-6)


def test_calibration_line_matches_r():
    r = mc.binary_diagnostics(smf.probit("yb ~ x + z", DATA).fit(disp=0), plot=False)
    np.testing.assert_allclose([r.calibration_intercept, r.calibration_slope],
                               REF["calib_probit"], rtol=1e-5, atol=1e-7)


def _check_tests(tab, ref):
    for key, row in {"bp": "Breusch-Pagan", "white": "White", "reset": "RESET",
                     "shapiro": "Shapiro-Wilk", "dw": "Durbin-Watson",
                     "bg2": "Breusch-Godfrey"}.items():
        np.testing.assert_allclose(tab.loc[row, "statistic"], ref[key]["statistic"], rtol=1e-6)
        np.testing.assert_allclose(tab.loc[row, "p_value"], ref[key]["p"], rtol=1e-4, atol=1e-6)


def test_model_tests_wls_and_gls_match_lmtest_on_transformed_model():
    # WLS: lmtest on the model with rows multiplied by sqrt(w)
    wls = smf.wls("y ~ x + z", DATA, weights=DATA.w).fit()
    _check_tests(mc.model_tests(wls, lags=2), REF["tests_wls"])
    lb = mc.model_tests(wls, lags=5).loc["Ljung-Box"]
    np.testing.assert_allclose(lb["statistic"], REF["tests_wls"]["lb"]["statistic"], rtol=1e-6)
    # GLS with a fixed AR(1) correlation: nlme's normalized residuals
    d = DATA.iloc[:80]
    S = 0.6 ** np.abs(np.subtract.outer(np.arange(80), np.arange(80)))
    gls = sm.GLS(d.y.to_numpy(), sm.add_constant(d[["x", "z"]].to_numpy()), sigma=S).fit()
    _check_tests(mc.model_tests(gls, lags=2), REF["tests_gls"])
    np.testing.assert_allclose(mc.model_diagnostics(gls).acf_residuals,
                               REF["tests_gls"]["normalized"], rtol=1e-6)


def test_influence_and_partial_residuals_logit_wls_match_r():
    flog = smf.glm("yb ~ x + z", DATA, family=sm.families.Binomial()).fit()
    _infl(flog, REF["influence_logit"], rtol=1e-4)
    _infl(smf.wls("y ~ x + z", DATA, weights=DATA.w).fit(), REF["influence_wls"])
    fig = mc.partial_residual_plot(flog)
    np.testing.assert_allclose(fig.partial_residuals.to_numpy(), np.asarray(REF["partial_logit"]),
                               rtol=1e-5, atol=1e-8)
    plt.close(fig)
    # the discrete Logit gives the same partial residuals as the binomial GLM
    fig = mc.partial_residual_plot(smf.logit("yb ~ x + z", DATA).fit(disp=0))
    np.testing.assert_allclose(fig.partial_residuals.to_numpy(), np.asarray(REF["partial_logit"]),
                               rtol=1e-4, atol=1e-6)
    plt.close(fig)
