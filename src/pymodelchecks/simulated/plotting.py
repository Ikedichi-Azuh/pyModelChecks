"""Diagnostic plots for :class:`~pymodelchecks.SimulatedResiduals` objects.

All functions accept an optional matplotlib ``ax`` and return it, so they can
be combined in custom figures.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import stats

from ._core import SimulatedResiduals

INK = "#191919"
INK_2 = "#666666"
POINT = "#257de0"
CURVE_OK = "#1757ac"
ALERT = "#dc3c3d"
GRID = "#e6e6e6"


def _plt():
    import matplotlib.pyplot as plt

    return plt


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.title.set_color(INK)


def _pfmt(p):
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def _is_categorical(x) -> bool:
    if str(getattr(x, "dtype", "")) == "category":
        return True
    x = np.asarray(x)
    return x.dtype.kind in "OUSb" or str(x.dtype) == "category"


def uniform_qq_plot(
    result: SimulatedResiduals,
    ax=None,
    tests: bool = True,
    alpha_level: float = 0.05,
):
    """QQ plot of the scaled residuals against Uniform(0, 1).

    With ``tests=True`` the KS uniformity, dispersion and outlier tests are
    printed in the panel; significant results are shown in red and marked
    "(significant)".
    """
    from .diagnostics import dispersion_test, outlier_test, uniformity_test

    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 3.2), constrained_layout=True)
    r = np.sort(result.scaled_residuals)
    n = r.shape[0]
    expected = (np.arange(1, n + 1) - 0.5) / n
    ax.plot([0, 1], [0, 1], color=INK, lw=1.2, ls="--", zorder=1)
    ax.scatter(expected, r, s=10, color=POINT, alpha=0.6, lw=0, zorder=2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Expected")
    ax.set_ylabel("Observed")
    ax.set_title("QQ plot residuals", fontsize=11)
    if tests:
        lines = [
            ("KS test", uniformity_test(result).p_value),
            ("Dispersion test", dispersion_test(result).p_value),
            ("Outlier test", outlier_test(result).p_value),
        ]
        from matplotlib.transforms import offset_copy

        for i, (label, p) in enumerate(lines):
            sig = p < alpha_level
            txt = f"{label}: p {_pfmt(p)}" + (" (significant)" if sig else "")
            # fixed line spacing in points, so lines never overlap on small figures
            tr = offset_copy(ax.transAxes, fig=ax.figure, y=-12 * i, units="points")
            ax.text(
                0.03, 0.97, txt, transform=tr, fontsize=8.5,
                va="top", color=ALERT if sig else INK_2,
                fontweight="bold" if sig else "normal",
            )
    _style(ax)
    return ax


def simulated_residual_vs_plot(
    result: SimulatedResiduals,
    form=None,
    ax=None,
    quantreg: bool = True,
    rank: bool = True,
    xlabel: Optional[str] = None,
    alpha_level: float = 0.05,
    as_factor: Optional[bool] = None,
):
    """Residuals against model predictions (or a predictor ``form``).

    Dashed lines mark the expected 0.25, 0.5 and 0.75 quantiles. Solid lines
    are penalized spline quantile regressions of the residuals with a faint
    95% confidence band; they are straight when the residuals show no
    structure and bend when they do, and turn red when
    :func:`~pymodelchecks.quantile_test` finds a significant deviation.
    Observations outside all simulations are shown as red stars.

    For a categorical ``form`` a box plot per level is drawn instead. As in
    DHARMa, a numeric predictor (or the predictions) with fewer than 10
    distinct values and more than 10 observations per value is treated as a
    factor too; ``as_factor=True`` / ``False`` overrides this.
    """
    from .diagnostics import _rank_transform, quantile_test

    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 3.2), constrained_layout=True)
    r = result.scaled_residuals
    level_order = None
    if form is not None and _is_categorical(form):
        # keep the factor's own level order (as R does); otherwise sorted
        cats = getattr(getattr(form, "cat", None), "categories", None)
        if cats is None:
            cats = getattr(form, "categories", None)
        if cats is not None:
            level_order = [str(c) for c in cats]
        form = np.asarray(form).astype(str)
    x = result.fitted_predicted_response if form is None else np.asarray(form)
    if xlabel is None:
        xlabel = "Model predictions" if form is None else "Predictor"
    if not _is_categorical(x):
        xv = np.asarray(x, float)
        uniq = np.unique(xv)
        if as_factor is None:   # DHARMa: (nuniq == 1) | (nuniq < 10 & ndata / nuniq > 10)
            as_factor = uniq.shape[0] == 1 or (uniq.shape[0] < 10
                                               and xv.shape[0] / uniq.shape[0] > 10)
        if as_factor:
            # as DHARMa: levels are the (rank-transformed) values, and the
            # x label gets "(catPred)"
            shown = _rank_transform(xv) if rank else xv
            labels = {v: f"{t:.3g}" for v, t in zip(xv, shown)}
            level_order = list(dict.fromkeys(labels[u] for u in uniq))
            x = np.array([labels[v] for v in xv])
            xlabel += " (rank transformed)" if rank else ""
    if _is_categorical(x):
        present = set(np.unique(x))
        levels = ([lv for lv in level_order if lv in present] if level_order
                  else list(np.unique(x)))
        data = [r[x == lv] for lv in levels]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True)
        ax.set_xticks(range(1, len(levels) + 1), [str(lv) for lv in levels])
        # as DHARMa: a box is red when the KS test for uniformity within
        # that group is significant (Holm-adjusted across groups)
        from .diagnostics import categorical_test

        tc = categorical_test(result, x)
        group_p = dict(zip([str(lv) for lv in tc.details["levels"]],
                           np.asarray(tc.details["uniformity_p_adjusted"], float)))
        for lv, patch in zip(levels, bp["boxes"]):
            bad = group_p.get(str(lv), 1.0) < alpha_level
            patch.set(facecolor="#f4b6b6" if bad else "#cce3fd",
                      edgecolor=ALERT if bad else INK_2)
        for key in ("whiskers", "caps", "medians"):
            for line in bp[key]:
                line.set_color(INK_2)
        for q in (0.25, 0.5, 0.75):
            ax.axhline(q, color=INK, lw=1, ls="--", zorder=0)
        ax.set_ylim(0, 1)
        ax.set_xlabel(xlabel + " (catPred)")          # as DHARMa for any factor
        ax.set_ylabel("scaledResiduals")
        # two-line title with the test results, as DHARMa's plotResiduals for a factor
        lev_sig = bool(tc.p_value < alpha_level)
        ks_sig = bool(np.any(np.asarray(tc.details["uniformity_p_adjusted"]) < alpha_level))
        for y, label, sig in (
            (1.10, "Levene Test for homogeneity of variance", lev_sig),
            (1.03, "Within-group deviation from uniformity", ks_sig),
        ):
            ax.text(0.5, y, f"{label} {'significant' if sig else 'n.s.'}",
                    transform=ax.transAxes, ha="center", va="bottom", fontsize=9.5,
                    color=ALERT if sig else INK,
                    fontweight="bold" if sig else "normal")
        _style(ax)
        return ax
    x = np.asarray(x, float)
    xp = _rank_transform(x) if rank else x
    obs = result.observed_response
    sims = result.simulated_response
    outlier = (obs < sims.min(axis=1)) | (obs > sims.max(axis=1))
    ax.scatter(xp[~outlier], r[~outlier], s=10, color=POINT, alpha=0.6, lw=0)
    if outlier.any():
        ax.scatter(
            xp[outlier], r[outlier], s=60, marker="*", color=ALERT,
            label="Simulation outlier",
        )
        from matplotlib.transforms import offset_copy

        # place the legend a fixed distance below the x label, whatever the figure size
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), fontsize=8,
                  frameon=False,
                  bbox_transform=offset_copy(ax.transAxes, fig=ax.figure, y=-34, units="points"))
    for q in (0.25, 0.5, 0.75):
        ax.axhline(q, color=INK, lw=1, ls="--", zorder=1)
    title = "Residual vs. predicted"
    if quantreg and r.shape[0] >= 10:
        t = quantile_test(result, predictor=x)
        any_sig = False
        xsorted = np.sort(x)
        for q, (grid, yy) in t.details["curves"].items():
            p_adj = t.statistic[f"q{q:g}"]
            sig = p_adj < alpha_level
            any_sig |= sig
            if rank:
                xs = grid
            else:  # map rank grid back to the original predictor scale
                xs = np.quantile(xsorted, grid)
            lo, hi = t.details["bands"][q]
            color = ALERT if sig else CURVE_OK
            ax.fill_between(xs, lo, hi, color=color, alpha=0.12, lw=0, zorder=2)
            ax.plot(xs, yy, color=color, lw=2, zorder=3)
        if any_sig:
            combined = "significant" if t.p_value < alpha_level else "n.s."
            title += ("\nQuantile deviations detected (red curves)"
                      f"\nCombined adjusted quantile test {combined}")
        else:
            title += "\nNo significant problems detected"
    ax.set_title(title, fontsize=11, color=ALERT if "detected (" in title else INK)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(xlabel + (" (rank transformed)" if rank else ""))
    ax.set_ylabel("Scaled residual")
    _style(ax)
    if "detected (" in title:
        ax.title.set_color(ALERT)
    return ax


def simulated_residual_plot(result: SimulatedResiduals, form=None, quantreg: bool = True, rank: bool = True,
         title: str = "Simulated residual diagnostics", figsize=(8, 4.8)):
    """Main diagnostic plot: QQ plot with tests + residuals vs. predicted.

    Both panels are square, as in DHARMa. ``figsize`` is (width, height) in
    inches; e.g. ``figsize=(7, 4)`` for a smaller figure.
    """
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    uniform_qq_plot(result, ax=axes[0])
    simulated_residual_vs_plot(result, form=form, ax=axes[1], quantreg=quantreg, rank=rank)
    for ax in axes:
        ax.set_box_aspect(1)
    fig.suptitle(title, fontsize=12, color=INK)
    fig.tight_layout()
    return fig


def simulated_residual_hist(result: SimulatedResiduals, ax=None, bins: int = 20):
    """Histogram of scaled residuals (should be flat)."""
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 3), constrained_layout=True)
    ax.hist(result.scaled_residuals, bins=np.linspace(0, 1, bins + 1),
            color=POINT, edgecolor="white", linewidth=2)
    ax.axhline(result.n / bins, color=INK, ls="--", lw=1)
    ax.set_xlabel("Scaled residual")
    ax.set_ylabel("Count")
    ax.set_title("Residual histogram (expected: flat, dashed line)", fontsize=11)
    _style(ax)
    return ax


def simulated_statistic_plot(observed, simulated, name: str = "", ax=None,
                             p_value=None, alternative: str = "two-sided",
                             n_sim=None):
    """Histogram of a simulated test statistic with the observed value.

    As DHARMa's testGeneric() plot: grey histogram of the simulated values
    (max(n_sim / 5, 20) bins), x-axis spanning simulations and observed
    value, red line at the observed (fitted model) value.
    """
    import textwrap

    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 3), constrained_layout=True)
    simulated = np.asarray(simulated, float)
    n_sim = simulated.shape[0] if n_sim is None else n_sim
    lo, hi = min(simulated.min(), observed), max(simulated.max(), observed)
    pad = 0.04 * (hi - lo) if hi > lo else 0.5
    ax.hist(simulated, bins=max(round(n_sim / 5), 20), color="#d3d3d3",
            edgecolor=INK, linewidth=0.4, zorder=2)
    ax.axvline(observed, color=ALERT, lw=2, zorder=3)
    ax.set_xlim(lo - pad, hi + pad)
    xlabel = "Simulated values, red line = fitted model."
    if p_value is not None:
        xlabel += f"\np-value ({alternative}) = {p_value:.4g}"
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel("Frequency")
    ax.set_title("\n".join(textwrap.wrap(name or "Simulated statistic", 50)), fontsize=9.5)
    _style(ax)
    return ax


def _test_legend(ax, test):
    if test is None:
        return
    sig = test.p_value < 0.05
    ax.text(0.97, 0.97,
            f"{test.name}  p= {round(test.p_value, 5):g}\n"
            f"Deviation  {'significant' if sig else 'n.s.'}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
            color="red" if sig else INK,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))


def _corr_panel(ax, lags, vals, ci, ylabel, title):
    """Spikes of an ACF/PACF with 95% bounds; spikes beyond them in red."""
    out = (np.abs(vals) > ci) & (lags > 0)
    ax.vlines(lags[~out], 0, vals[~out], color=INK, lw=1.5)
    ax.vlines(lags[out], 0, vals[out], color=ALERT, lw=1.5)
    ax.axhline(ci, color="blue", ls="--", lw=1)
    ax.axhline(-ci, color="blue", ls="--", lw=1)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xlabel("Lag")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.set_ylim(-1.05, 1.05)


def temporal_residual_plot(result: SimulatedResiduals, time, ax=None, test=None,
                           pacf: bool = True):
    """Residuals over time, their autocorrelation function (ACF) and their
    partial autocorrelation function (PACF).

    The first two panels are the plot of DHARMa's
    ``testTemporalAutocorrelation()``; the PACF panel is an addition that
    helps to pick the order of an AR error model (for AR(p) errors the
    PACF cuts off after lag p). Spikes beyond the 95% bounds are red.
    Use ``pacf=False`` (or pass two axes) for the two-panel DHARMa layout.
    With ``test`` (as from ``temporal_autocorrelation_test(plot=True)``),
    the test result is centred below the panels, as it concerns the whole
    residual series rather than one panel.
    """
    plt = _plt()
    if ax is None:
        n_panels = 3 if pacf else 2
        _, ax = plt.subplots(1, n_panels, figsize=(4 * n_panels, 4.2),
                             constrained_layout=True)
    ax = np.atleast_1d(ax)
    time = np.asarray(time)
    o = np.argsort(time, kind="stable")
    r = result.scaled_residuals[o]
    ax[0].plot(time[o], r, color=INK, lw=1)
    ax[0].axhline(0.5, color=INK, lw=1)
    for h in (0, 0.25, 0.75, 1):
        ax[0].axhline(h, color=INK, ls="--", lw=0.8)
    ax[0].set_xlabel("Time")
    ax[0].set_ylabel("Scaled residuals")
    ax[0].set_title("Residuals vs. time", fontsize=11)
    if ax.shape[0] == 1:
        _test_legend(ax[0], test)
    _style(ax[0])
    if ax.shape[0] > 1:
        z = r - r.mean()
        max_lag = min(int(np.floor(10 * np.log10(len(z)))), len(z) - 1)
        acf = np.asarray([1.0] + [np.sum(z[k:] * z[:-k]) / np.sum(z**2)
                                  for k in range(1, max_lag + 1)])
        ci = 1.96 / np.sqrt(len(z))
        _corr_panel(ax[1], np.arange(max_lag + 1), acf, ci, "ACF", "Autocorrelation")
        _style(ax[1])
        if ax.shape[0] > 2:
            from statsmodels.tsa.stattools import pacf as _pacf

            # Yule-Walker on the biased ACF, as R's pacf(); lag 0 is shown
            # (always 1, as in the ACF), the bounds apply from lag 1
            pac = _pacf(z, nlags=max_lag, method="ywm")
            _corr_panel(ax[2], np.arange(max_lag + 1), pac, ci, "Partial ACF",
                        "Partial autocorrelation")
            _style(ax[2])
    if ax.shape[0] > 1 and test is not None:
        # one test for the whole residual series: centred below all panels
        sig = test.p_value < 0.05
        # the leading blank line keeps the text clear of the "Lag" labels
        ax[0].figure.supxlabel(
            f"\n{test.name}: p = {round(test.p_value, 5):g}, "
            f"deviation {'significant' if sig else 'n.s.'}",
            fontsize=11, color="red" if sig else INK, linespacing=0.8)
    for a_ in ax:
        a_.set_box_aspect(1)
    return ax


def spatial_residual_plot(result: SimulatedResiduals, x, y, ax=None, test=None):
    """Map of residuals as the plot of DHARMa's
    ``testSpatialAutocorrelation()``: open circles on a red-white-blue ramp
    (0 red, 0.5 white, 1 blue) in a boxed panel, a colour legend block on
    the right, and the test result in the title (red when significant)."""
    plt = _plt()
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4.4))
        fig.subplots_adjust(left=0.1, right=0.78, top=0.83, bottom=0.13)
    cmap = plt.get_cmap("bwr_r")
    r = np.asarray(result.scaled_residuals, float)
    sc = ax.scatter(x, y, c=r, cmap=cmap, vmin=0, vmax=1, s=22)
    sc.set_facecolor("none")
    sc.set_edgecolor(cmap(r))
    sc.set_linewidth(1.0)
    # legend block as in R: a wide colour bar, ticks 0 and 1, title above
    cax = ax.inset_axes([1.05, 0.42, 0.14, 0.38])
    cb = plt.colorbar(sc, cax=cax, ticks=[0, 1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=10, length=4, colors="black")
    cb.ax.set_title("Standardized\nresiduals", fontsize=8.5, color="black", pad=10)
    ax.set_xlabel("x", color="black")
    ax.set_ylabel("y", color="black")
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("black")
    ax.tick_params(colors="black", labelsize=10)
    # R's axis range (4 % beyond the data) and pretty() tick steps
    from matplotlib.ticker import MaxNLocator
    ax.margins(0.04)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))
    plt.setp(ax.get_yticklabels(), rotation=90, va="center")  # as R's axis()
    # bold title, test lines below it, red when significant
    if test is None:
        ax.set_title("Standardized residuals in space", fontsize=9.5,
                     fontweight="bold")
    else:
        sig = test.p_value < 0.05
        ax.set_title("Standardized residuals in space", fontsize=9.5,
                     fontweight="bold", pad=30)
        ax.text(0.5, 1.01,
                f"{test.name}\np = {round(test.p_value, 5):g}, "
                f"Deviation {'significant' if sig else 'n.s.'}",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=9,
                color="red" if sig else "black")
    return ax
