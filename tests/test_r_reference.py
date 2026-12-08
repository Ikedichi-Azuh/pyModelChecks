"""Compare pyModelChecks with R on the same data.

The reference numbers in fixtures/r_reference.json were produced by
fixtures/make_r_reference.R (R 4.3, gstat 2.1) from fixtures/r_data.csv.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

import pymodelchecks as dh
from pymodelchecks.model_plot import _vg_model

FIX = Path(__file__).parent / "fixtures"
REF = json.loads((FIX / "r_reference.json").read_text())
DATA = pd.read_csv(FIX / "r_data.csv")


def _check(fit, ref, rtol=1e-6):
    d = dh.model_diagnostics(fit)
    np.testing.assert_allclose(d.leverage, ref["hat"], rtol=rtol, atol=1e-10)
    np.testing.assert_allclose(d.std_residuals, ref["rstandard"], rtol=rtol, atol=1e-10)
    np.testing.assert_allclose(d.studentized, ref["rstudent"], rtol=rtol, atol=1e-10)
    np.testing.assert_allclose(d.cooks_distance, ref["cooks"], rtol=rtol, atol=1e-10)


def test_lm_matches_r_plot_lm():
    _check(smf.ols("y ~ x + z + C(g)", DATA).fit(), REF["lm"])


def test_poisson_glm_matches_r():
    _check(smf.glm("count ~ x", DATA, family=sm.families.Poisson()).fit(),
           REF["poisson"])


def test_gamma_log_glm_matches_r():
    fam = sm.families.Gamma(sm.families.links.Log())
    # both sides stop IRLS at their own tolerance: compare to 1e-4
    _check(smf.glm("pos ~ x", DATA, family=fam).fit(), REF["gamma_log"], rtol=1e-4)


def test_acf_pacf_match_r():
    from statsmodels.tsa.stattools import acf, pacf

    r = dh.model_diagnostics(smf.ols("y ~ x + z + C(g)", DATA).fit()).std_residuals
    np.testing.assert_allclose(acf(r, nlags=20, fft=True), REF["acf"], atol=1e-10)
    # R's pacf() = Durbin-Levinson on the biased ACF = statsmodels "ywm",
    # the method autocorr_plot() uses
    np.testing.assert_allclose(pacf(r, nlags=20, method="ywm")[1:], REF["pacf"],
                               atol=1e-10)


def test_variogram_matches_gstat():
    fit = smf.ols("y ~ x + z + C(g)", DATA).fit()
    xy = DATA[["lon", "lat"]].to_numpy()
    vg = dh.residual_variogram(fit.resid, xy, n_bins=12, max_dist=6.0)
    ref = REF["variogram"]
    np.testing.assert_array_equal(vg.n_pairs, ref["np"])
    np.testing.assert_allclose(vg.distance, ref["dist"], rtol=1e-9)
    np.testing.assert_allclose(vg.semivariance, ref["gamma"], rtol=1e-9)
    # fitted models (gstat fit.method = 1: weights N_j, as here). gstat's
    # exponential range is the scale a; pyDHARMa reports 3a.
    for m, key, mult in [("spherical", "fit_Sph", 1.0), ("exponential", "fit_Exp", 3.0)]:
        f, r = vg.fits[m], REF[key]
        h = np.linspace(0, 6, 50)
        ours = _vg_model(m, h, f["nugget"], f["partial_sill"], f["range"])
        theirs = _vg_model(m, h, r["nugget"], r["psill"], r["range"] * mult)
        # same fitted curve (parameters can trade off along flat directions)
        np.testing.assert_allclose(ours, theirs, rtol=0.02, atol=0.01 * theirs.max())
        assert f["range"] == pytest.approx(r["range"] * mult, rel=0.05)


VIF_REF = json.loads((FIX / "vif_reference.json").read_text())
VIF_DATA = pd.read_csv(FIX / "vif_data.csv")


@pytest.mark.parametrize("key, fit", [
    ("lm_numeric", lambda d: smf.ols("y ~ x1 + x2 + x3", d).fit()),
    ("lm_factor", lambda d: smf.ols("y ~ x1 + x2 + x3 + C(g)", d).fit()),
    ("pois_factor", lambda d: smf.glm("count ~ x1 + x2 + x3 + C(g)", d,
                                      family=sm.families.Poisson()).fit()),
])
def test_vif_matches_car(key, fit):
    ref = VIF_REF[key]
    out = dh.vif(fit(VIF_DATA))
    out.index = [t.replace("C(g)", "g") for t in out.index]   # patsy puts factors first
    out = out.loc[ref["term"]]
    np.testing.assert_allclose(out["GVIF"], ref["GVIF"], rtol=1e-6)
    np.testing.assert_array_equal(out["Df"], ref["Df"])
    np.testing.assert_allclose(out["GVIF^(1/(2*Df))"], ref["adj"], rtol=1e-6)
