"""Diagnostics for binary (0/1) regression models: calibration, Brier score,
Hosmer-Lemeshow test and separation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from ._style import ALERT, CURVE_OK, INK, INK_2, POINT, _style


@dataclass
class BinaryDiagnostics:
    """Result of :func:`binary_diagnostics`."""

    brier: float                 # mean squared error of the probabilities
    brier_reference: float       # Brier score of always predicting mean(y)
    calibration_intercept: float  # 0 if the probabilities are right on average
    calibration_slope: float      # 1 if they are neither too extreme nor too timid
    hosmer_lemeshow: float       # chi-square statistic
    hl_df: int
    hl_p_value: float
    calibration: "object"        # pandas.DataFrame, one row per bin
    separation: bool             # fitted probabilities at 0 or 1
    n_separated: int
    figure: "object" = None

    def __repr__(self):
        return (
            "Binary model diagnostics\n"
            f"  Brier score = {self.brier:.4f} (reference, always predicting the mean: "
            f"{self.brier_reference:.4f})\n"
            f"  calibration intercept = {round(self.calibration_intercept, 3) + 0.0:.3f} (ideal 0), "
            f"slope = {self.calibration_slope:.3f} (ideal 1)\n"
            f"  Hosmer-Lemeshow: X2 = {self.hosmer_lemeshow:.3f}, df = {self.hl_df}, "
            f"p-value = {self.hl_p_value:.4g}\n"
            f"  separation: {'YES, ' + str(self.n_separated) + ' fitted probabilities at 0 or 1' if self.separation else 'none'}"
        )


def _wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return c - h, c + h


def _calibration_line(y, p):
    """Calibration intercept (slope fixed at 1) and slope of logit(p)."""
    import statsmodels.api as sm

    lp = np.log(np.clip(p, 1e-12, 1 - 1e-12) / np.clip(1 - p, 1e-12, 1 - 1e-12))
    fam = sm.families.Binomial()
    slope = sm.GLM(y, sm.add_constant(lp), family=fam).fit().params[1]
    inter = sm.GLM(y, np.ones((len(y), 1)), family=fam, offset=lp).fit().params[0]
    return float(inter), float(slope)


def binary_diagnostics(fit, n_bins: int = 10, plot: bool = True, figsize=(8, 4)):
    """Calibration, Brier score, Hosmer-Lemeshow test and a separation check
    for a 0/1 response (Logit, Probit or a binomial GLM).

    * **Calibration**: observations are grouped into ``n_bins`` bins by
      their fitted probability (quantile breaks, as the Hosmer-Lemeshow
      test); in a well calibrated model the observed share of 1s in each bin
      is close to the mean fitted probability, i.e. the points lie on the
      diagonal.
      The dashed diagonal is perfect calibration.
    * **Calibration intercept and slope** (Cox 1958): logistic regression of
      y on the logit of the fitted probabilities. The intercept (with the
      slope fixed at 1, "calibration in the large") is 0 when the
      probabilities are right on average; the slope is 1 when they are
      neither too extreme (slope < 1, typical of overfitting) nor too timid
      (slope > 1). On the data the model was fitted to, a logistic
      regression with an intercept gives intercept 0 and slope 1 by
      construction, so these two are most informative on new data or for
      other link functions.
    * **Brier score**: mean of (y - p)^2, lower is better; compare it with
      the reference score of always predicting the overall share of 1s. It
      mixes calibration and discrimination.
    * **Hosmer-Lemeshow**: chi-square test of observed vs expected counts
      in the bins, with ``n_bins - 2`` df, as
      ``ResourceSelection::hoslem.test(y, fitted(fit), g = 10)``. A small
      p-value means poor calibration. Use it with care and never on its own:
      the result depends on the number of bins and on where the bin edges
      fall; with small samples it has little power, and with large samples
      it flags differences too small to matter. Read it together with the
      calibration plot and the Brier score.
    * **Separation**: fitted probabilities numerically 0 or 1 point to
      complete or quasi-complete separation; the coefficients are then not
      finite and their standard errors meaningless.

    Returns
    -------
    BinaryDiagnostics; with ``plot=True`` the figure (calibration plot and
    histograms of the fitted probabilities by outcome) is in ``.figure``.
    """
    import pandas as pd

    model = fit.model
    y = np.asarray(model.endog, float)
    if y.ndim != 1 or not set(np.unique(y)) <= {0.0, 1.0}:
        raise ValueError("binary_diagnostics needs a 0/1 response")
    p = np.asarray(fit.predict(), float)
    n = y.shape[0]

    brier = float(np.mean((y - p) ** 2))
    ref = float(np.mean((y - y.mean()) ** 2))
    cal_int, cal_slope = _calibration_line(y, p)

    breaks = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    # right-closed bins with the lowest value included, as R's cut(include.lowest=TRUE)
    b = np.clip(np.searchsorted(breaks, p, side="left"), 1, len(breaks) - 1) - 1
    rows = []
    for g in range(len(breaks) - 1):
        m = b == g
        if not m.any():
            continue
        k, nn = y[m].sum(), m.sum()
        lo, hi = _wilson(k, nn)
        rows.append((f"({breaks[g]:.3g}, {breaks[g + 1]:.3g}]", int(nn), p[m].mean(),
                     k / nn, lo, hi, k, p[m].sum()))
    cal = pd.DataFrame(rows, columns=["bin", "n", "mean_predicted", "observed",
                                      "observed_lo", "observed_hi", "obs_1", "exp_1"])
    obs1, exp1 = cal["obs_1"].to_numpy(), cal["exp_1"].to_numpy()
    obs0, exp0 = cal["n"].to_numpy() - obs1, cal["n"].to_numpy() - exp1
    hl = float(np.sum((obs1 - exp1) ** 2 / exp1) + np.sum((obs0 - exp0) ** 2 / exp0))
    hl_df = len(cal) - 2
    hl_p = float(stats.chi2.sf(hl, hl_df))
    cal = cal.drop(columns=["obs_1", "exp_1"])

    eps = 1e-8
    n_sep = int(np.sum((p < eps) | (p > 1 - eps)))
    res = BinaryDiagnostics(brier, ref, cal_int, cal_slope, hl, hl_df, hl_p, cal,
                            n_sep > 0, n_sep)

    if plot:
        import matplotlib.pyplot as plt

        from .model_plot import _model_title

        fig, (a1, a2) = plt.subplots(1, 2, figsize=figsize)
        a1.plot([0, 1], [0, 1], color=INK_2, ls="--", lw=1, label="perfect calibration")
        a1.errorbar(cal["mean_predicted"], cal["observed"],
                    yerr=[cal["observed"] - cal["observed_lo"],
                          cal["observed_hi"] - cal["observed"]],
                    fmt="o", color=POINT, ecolor=POINT, ms=5, capsize=2, lw=1)
        a1.plot(cal["mean_predicted"], cal["observed"], color=CURVE_OK, lw=1)
        a1.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability",
               ylabel="Observed share of 1s")
        a1.legend(frameon=False, fontsize=8, loc="upper left")
        a1.text(0.98, 0.03, f"intercept {round(cal_int, 2) + 0.0:.2f}, slope {cal_slope:.2f}",
                transform=a1.transAxes, ha="right", fontsize=8, color=INK_2)
        col = ALERT if hl_p < 0.05 else INK
        a1.set_title(f"Calibration (Hosmer-Lemeshow p = {hl_p:.3g})", fontsize=10, color=col)
        bins = np.linspace(0, 1, 21)
        a2.hist(p[y == 0], bins=bins, color=POINT, label="y = 0", histtype="step", lw=1.8)
        a2.hist(p[y == 1], bins=bins, color=ALERT, label="y = 1", histtype="step", lw=1.8)
        a2.set(xlabel="Fitted probability", ylabel="Count")
        a2.set_title(f"Brier score {brier:.3f} (reference {ref:.3f})", fontsize=10)
        a2.legend(frameon=False, fontsize=8)
        a1.set_box_aspect(1)
        a2.set_box_aspect(1)
        for a in (a1, a2):
            _style(a)
            a.title.set_color(col if a is a1 else INK)
        fig.suptitle(_model_title(fit), fontsize=12, color=INK)
        fig.tight_layout()
        res.figure = fig
    return res
