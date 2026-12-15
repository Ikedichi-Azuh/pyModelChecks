"""Influence measures (DFBETAS, DFFITS, COVRATIO), as R's ``influence.measures()``."""

from __future__ import annotations

import numpy as np
from scipy import stats

from ._style import ALERT, INK, INK_2, POINT, _style


def _parts(fit):
    """Weighted design, residuals e (R's weighted.residuals), hat values,
    Pearson residuals and dispersion, for linear models and GLM-type fits."""
    from .model_plot import _LINEAR, _working_weights, model_diagnostics

    model = fit.model
    name = type(model).__name__
    X = np.asarray(model.exog, float)
    if name in {"GLS", "GLSAR"}:
        raise NotImplementedError("influence measures are not defined here for GLS/GLSAR")
    if name in _LINEAR:
        w = np.broadcast_to(np.asarray(getattr(model, "weights", 1.0), float),
                            (X.shape[0],))
        e = np.asarray(fit.resid, float) * np.sqrt(w)
        Xw = X * np.sqrt(w)[:, None]
        pear, disp, glm_like = e, None, False
    else:
        is_glm = any(c.__name__ == "GLM" for c in type(model).__mro__)
        w = _working_weights(fit, name, is_glm)
        Xw = X * np.sqrt(w)[:, None]
        d = model_diagnostics(fit)
        e = np.asarray(d.residuals, float)            # deviance residuals
        try:
            pear = np.asarray(fit.resid_pearson, float)
        except AttributeError:      # discrete NB in statsmodels < 0.14
            from .model_plot import _nb_alpha_power

            alpha, power = _nb_alpha_power(fit)
            mu = np.asarray(fit.predict(), float)
            y = np.asarray(model.endog, float)
            pear = (y - mu) / np.sqrt(mu + alpha * mu**power)
        disp, glm_like = float(d.scale), True
    return Xw, e, pear, disp, glm_like


def influence_thresholds(fit):
    """Flagging thresholds for the influence measures, as a table.

    Two sets are given, because there is no single correct cut-off:

    * ``screening``: the size-adjusted guidelines common in textbooks
      (Belsley, Kuh & Welsch 1980; Cook 1977): ``|DFBETAS| > 2/sqrt(n)``,
      ``|DFFITS| > 2 sqrt(p/n)``, Cook's distance > 4/n, ``|COVRATIO - 1| > 3p/n``,
      leverage > 2p/n. They are deliberately sensitive: they point to
      observations worth a look.
    * ``r_rules``: the stricter rules R's ``influence.measures()`` uses to
      mark observations with ``*``: ``|DFBETAS| > 1``, ``|DFFITS| > 3 sqrt(p/(n-p))``,
      ``|1 - COVRATIO| > 3p/(n-p)``, Cook's distance above the median of
      F(p, n - p), leverage > 3p/n.

    Both are screening guidelines, not tests: an observation beyond them is
    not wrong, and one inside them is not necessarily harmless. Look at the
    observation, and at how much the conclusions change without it.

    Returns
    -------
    pandas.DataFrame indexed by measure, columns ``screening`` and ``r_rules``
    (numbers; for COVRATIO the allowed distance from 1).
    """
    import pandas as pd

    Xw, *_ = _parts(fit)
    n = Xw.shape[0]
    p = int(np.linalg.matrix_rank(Xw))
    return pd.DataFrame(
        {"screening": [2 / np.sqrt(n), 2 * np.sqrt(p / n), 3 * p / n, 4 / n, 2 * p / n],
         "r_rules": [1.0, 3 * np.sqrt(p / (n - p)), 3 * p / (n - p),
                     float(stats.f.ppf(0.5, p, n - p)), 3 * p / n]},
        index=pd.Index(["|DFBETAS|", "|DFFITS|", "|COVRATIO - 1|", "Cook's distance",
                        "leverage"], name="measure"))


def influence_measures(fit, flags=False):
    """DFBETAS, DFFITS, COVRATIO, Cook's distance and leverage per observation.

    Follows R's ``influence.measures()`` for ``lm`` and ``glm`` fits (and
    gives the same numbers): for GLMs the deviance residuals and the IRLS
    weights are used, as R does.

    * ``dfb_<coef>``: change in each coefficient when the observation is
      left out, in units of its standard error (DFBETAS).
    * ``dffit``: change in the observation's own fitted value when it is
      left out, in standard errors (DFFITS).
    * ``cov_r``: ratio of the determinant of the coefficient covariance
      without and with the observation (COVRATIO); far from 1 means the
      observation changes the precision of the estimates.
    * ``cook_d``, ``hat``: Cook's distance and leverage.

    The values and the thresholds are kept apart: by default only the
    values are returned. :func:`influence_thresholds` lists the cut-offs;
    ``flags`` applies them.

    Parameters
    ----------
    fit : fitted statsmodels OLS, WLS, GLM or discrete (Logit, Probit,
        Poisson) model.
    flags : False, "screening" or "r_rules"
        False (default) returns the values. ``"screening"`` returns, for each
        observation and measure, whether it is beyond the common screening
        guideline; ``"r_rules"`` (or True) the same for R's stricter rules.
        These are guidelines for where to look, not significance tests.

    Returns
    -------
    pandas.DataFrame, one row per observation.
    """
    import pandas as pd

    from .model_plot import _row_labels

    Xw, e, pear, disp, glm_like = _parts(fit)
    n = Xw.shape[0]
    Q, R = np.linalg.qr(Xw)
    p = int(np.linalg.matrix_rank(Xw))
    h = np.sum(Q**2, axis=1)
    omh = np.clip(1 - h, 1e-12, None)
    xxi = np.linalg.pinv(R.T @ R)
    df_res = n - p
    s = np.sqrt(np.sum(e**2) / df_res)
    # leave-one-out sigma, as R's lm.influence()$sigma. For an extreme GLM
    # observation the approximation can go negative; R then gives NaN for
    # DFBETAS, DFFITS and COVRATIO of that observation, and so do we
    s2i = (np.sum(e**2) - e**2 / omh) / (df_res - 1)
    with np.errstate(invalid="ignore"):
        si = np.where(s2i > 0, np.sqrt(np.clip(s2i, 0, None)), np.nan)
    dfbeta = (Xw @ xxi) * (e / omh)[:, None]
    dfbetas = dfbeta / np.outer(si, np.sqrt(np.diag(xxi)))
    dffit = e * np.sqrt(h) / (si * omh)
    cov_r = (si / s) ** (2 * p) / omh
    if glm_like:
        cook = (pear / omh) ** 2 * h / (disp * p)
    else:
        cook = (e / (s * omh)) ** 2 * h / p

    names = [str(c) for c in fit.model.exog_names][:Xw.shape[1]]   # NB: no alpha
    names = ["intercept" if c in ("Intercept", "const") else c for c in names]
    cols = [f"dfb_{c}" for c in names]
    labels = _row_labels(fit, n)
    vals = pd.DataFrame(dfbetas, columns=cols, index=labels)
    vals["dffit"] = dffit
    vals["cov_r"] = cov_r
    vals["cook_d"] = cook
    vals["hat"] = h
    if not flags:
        return vals

    which = "r_rules" if flags is True else flags
    if which not in ("screening", "r_rules"):
        raise ValueError('flags must be False, "screening" or "r_rules"')
    th = influence_thresholds(fit)[which]
    inf = pd.DataFrame(np.abs(dfbetas) > th["|DFBETAS|"], columns=cols, index=labels)
    inf["dffit"] = np.abs(dffit) > th["|DFFITS|"]
    inf["cov_r"] = np.abs(1 - cov_r) > th["|COVRATIO - 1|"]
    inf["cook_d"] = cook > th["Cook's distance"]
    inf["hat"] = h > th["leverage"]
    return inf


def _influential(tab):
    """Influential observations by R's Cook's distance rule F(0.5; p, n - p)."""
    p = sum(c.startswith("dfb_") for c in tab.columns)
    n = len(tab)
    cut = stats.f.ppf(0.5, p, max(n - p, 1))
    return np.nan_to_num(tab["cook_d"].to_numpy()) > cut


def _needle_panel(ax, v, centre, cut, labels, infl, label_beyond, both=True,
                  zoom=True, name="", interactive=False):
    """Needle (index) plot of one influence measure.

    Needles start at ``centre``; lines at centre +- cut. Observations beyond
    the line are red (influential by Cook's distance) or orange, the rest
    blue. With ``zoom`` the y-axis is fitted to the non-influential
    observations and the thresholds; influential values beyond it become
    red triangles on the edge, labelled with their value.
    """
    from ._style import OUTLIER

    v = np.asarray(v, float)
    n = v.shape[0]
    x = np.arange(1, n + 1)
    dev = np.abs(v - centre)
    beyond = dev > cut
    col = np.where(infl, ALERT, np.where(beyond, OUTLIER, POINT))
    fin = np.isfinite(v)
    rest = v[~infl & fin] if zoom and infl.any() else v[fin]
    if zoom and infl.any() and rest.size:
        # clip only influential values far outside the others' range;
        # ones that would fit with a modest widening are kept in view
        span = max(float(np.max(np.abs(rest - centre))), cut)
        near = infl & fin & (np.abs(v - centre) <= 1.5 * span)
        rest = v[(~infl | near) & fin]
    if both:
        top_ = max(float(rest.max()) - centre if rest.size else 0.0, cut)
        bot_ = max(centre - float(rest.min()) if rest.size else 0.0, cut)
        hi, lo = centre + top_ * 1.15, centre - bot_ * 1.15
    else:
        hi = max(float(rest.max()) if rest.size else 0.0, centre + cut) * 1.15
        lo = min(centre, float(rest.min()) if rest.size else centre)
    vc = np.clip(v, lo, hi)
    ax.vlines(x, centre, vc, colors=list(col), lw=1.1, zorder=2)
    ax.scatter(x[beyond], vc[beyond], s=12, c=list(col[beyond]), zorder=3)
    for c in ((centre - cut, centre + cut) if both else (centre + cut,)):
        ax.axhline(c, color=INK_2, ls="--", lw=1, zorder=1)
    ax.axhline(centre, color=INK, lw=0.8, zorder=1)
    clipped = (v > hi) | (v < lo)
    for i in np.flatnonzero(clipped):
        up = v[i] > hi
        ax.scatter([x[i]], [hi if up else lo], marker="^" if up else "v", s=40,
                   color=col[i], zorder=4, clip_on=False)
        ax.annotate(f"{labels[i]} ({v[i]:.3g})", (x[i], hi if up else lo),
                    xytext=(-5, -11 if up else 4), textcoords="offset points",
                    fontsize=8, color=INK, ha="right")
    placed = []                          # (x, side, stack level) to avoid overlaps
    for i in sorted(np.flatnonzero(label_beyond & ~clipped), key=lambda j: x[j]):
        right = x[i] > 0.75 * n          # keep labels near the right edge inside
        side = 1 if v[i] >= centre else -1
        level = sum(1 for px, ps in placed if ps == side and abs(px - x[i]) <= max(2, n // 30))
        placed.append((x[i], side))
        ax.annotate(str(labels[i]), (x[i], v[i]), fontsize=8, color=INK,
                    ha="right" if right else "left",
                    xytext=(-3 if right else 3, 3 + 10 * level if side > 0 else -9 - 10 * level),
                    textcoords="offset points")
    ax.set_ylim(lo, hi)
    ax.set_xlim(0, n + 1)
    if interactive:
        _hover(ax, x, v, labels, name)
    _style(ax)


def _legend(fig, infl, any_beyond, cut_text):
    from matplotlib.lines import Line2D

    from ._style import OUTLIER

    h, t = [], []
    if infl.any():
        h.append(Line2D([], [], ls="", marker="o", ms=5, color=ALERT))
        t.append("influential (Cook's distance > F(0.5; p, n \u2212 p))")
    if any_beyond:
        h.append(Line2D([], [], ls="", marker="o", ms=5, color=OUTLIER))
        t.append(f"beyond the screening guideline{cut_text}, not influential")
    if h:
        fig.legend(handles=h, labels=t, loc="upper center", bbox_to_anchor=(0.5, 0.955),
                   ncol=len(h), fontsize=8, frameon=False, handletextpad=0.3,
                   columnspacing=1.5)
        return (0, 0, 1, 0.94)
    return None


def _hover(ax, x, v, labels, name):
    """Tooltip with the observation and its value when the mouse is near a
    needle. Needs an interactive Matplotlib backend (a window, or
    ``%matplotlib widget`` in Jupyter); inline images cannot react."""
    fig = ax.figure
    tip = ax.annotate("", (0, 0), xytext=(10, 10), textcoords="offset points",
                      fontsize=8, color=INK, zorder=10,
                      bbox=dict(boxstyle="round", fc="white", ec=INK_2, alpha=0.95))
    tip.set_visible(False)

    def on_move(event):
        if event.inaxes is not ax or event.xdata is None:
            if tip.get_visible():
                tip.set_visible(False)
                fig.canvas.draw_idle()
            return
        i = int(np.clip(np.rint(event.xdata) - 1, 0, len(x) - 1))
        tip.xy = (x[i], np.clip(v[i], *ax.get_ylim()))
        tip.set_text(f"{name} = {v[i]:.3g}\nobservation {labels[i]} (row {x[i]})")
        tip.set_visible(True)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", on_move)
    ax._pmc_hover = on_move          # kept for tests


def dfbetas_plot(fit, terms=None, id_n=None, zoom: bool = True, interactive: bool = False,
                 ncols=None, figsize=None, title=None):
    """DFBETAS index plots: how much each observation moves each coefficient.

    One needle plot per coefficient, with lines at the screening guideline
    +-2/sqrt(n) (:func:`influence_thresholds`). Needles beyond it are orange,
    or red for observations that are influential by Cook's distance
    (F(0.5; p, n - p)); the rest are blue.

    Parameters
    ----------
    fit : fitted OLS, WLS, GLM or discrete model
    terms : str or list of str, optional
        Coefficients to plot (e.g. ``"wt"`` or ``["hp", "wt"]``); default all.
        A single term gives one large, fully labelled plot.
    id_n : int, optional
        Number of observations beyond the guideline to label in each panel,
        largest first. Default: all of them for a single term, 3 otherwise.
    zoom : bool
        Fit the y-axis to the non-influential observations (default True);
        influential values beyond it are drawn as red triangles on the edge,
        labelled with their value. False shows every needle in full.
    interactive : bool
        Show a tooltip with the observation and its DFBETAS when the mouse is
        over a needle. Needs an interactive backend (a plot window, or
        ``%matplotlib widget`` in Jupyter with ipympl).
    ncols, figsize, title : layout options

    Returns
    -------
    matplotlib Figure; the DFBETAS table is in ``fig.dfbetas``.
    """
    import matplotlib.pyplot as plt

    from .model_plot import _model_title

    tab = influence_measures(fit)
    cut = float(influence_thresholds(fit).loc["|DFBETAS|", "screening"])
    cols = [c for c in tab.columns if c.startswith("dfb_")]
    names = [c[4:] for c in cols]
    if terms is not None:
        want = [terms] if isinstance(terms, str) else list(terms)
        missing = [t for t in want if t not in names]
        if missing:
            raise ValueError(f"unknown term(s) {missing}; choose from {names}")
        cols = [f"dfb_{t}" for t in want]
        names = want
    single = len(cols) == 1
    if id_n is None:
        id_n = tab.shape[0] if single else 3
    if ncols is None:
        ncols = 1 if single else 2
    nrows = int(np.ceil(len(cols) / ncols))
    if figsize is None:
        figsize = (9, 5.5) if single else (4.6 * ncols, 2.9 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False,
                             sharex=True)
    axes = list(axes.ravel())
    labels = np.asarray(tab.index)
    infl = _influential(tab)
    any_beyond = False
    for ax, col, name in zip(axes, cols, names):
        v = tab[col].to_numpy()
        dev = np.abs(v)
        beyond = dev > cut
        any_beyond |= bool((beyond & ~infl).any())
        top = np.zeros_like(beyond)
        top[[i for i in np.argsort(-dev) if beyond[i]][:id_n]] = True
        _needle_panel(ax, v, 0.0, cut, labels, infl, top, zoom=zoom,
                      name=f"DFBETAS {name}", interactive=interactive)
        ax.set_title(name if not single else f"Influence on {name}", fontsize=11)
        ax.set_ylabel("DFBETAS")
    for ax in axes[len(cols):]:
        ax.set_visible(False)
    for ax in axes[max(0, len(cols) - ncols):len(cols)]:
        ax.set_xlabel("Observation")
        ax.xaxis.set_tick_params(labelbottom=True)
    fig.suptitle(title if title is not None else
                 f"{_model_title(fit)}: DFBETAS (dashed lines \u00b12/\u221an = \u00b1{cut:.2g})",
                 fontsize=12, color=INK)
    rect = _legend(fig, infl, any_beyond, "")
    fig.tight_layout(rect=rect)
    fig.dfbetas = tab[cols].set_axis(names, axis=1)
    return fig


def influence_plot(fit, id_n: int = 3, ncols=None, figsize=None, title=None,
                   zoom: bool = True, interactive: bool = False):
    """Index plots of DFBETAS (one panel per coefficient), DFFITS, COVRATIO
    and Cook's distance.

    Dashed lines mark the common screening guidelines from
    :func:`influence_thresholds`: +-2/sqrt(n) for DFBETAS, +-2 sqrt(p/n) for
    DFFITS, 1 +- 3p/n for COVRATIO and 4/n for Cook's distance. Needles
    beyond them are orange, or red for observations that are influential by
    Cook's distance (F(0.5; p, n - p)); the ``id_n`` most extreme in each
    panel are labelled. These lines show where to look, not which
    observations are wrong. ``zoom`` and ``interactive`` work as in
    :func:`dfbetas_plot`; use that function for a larger plot of one
    coefficient.

    Returns
    -------
    matplotlib Figure; the table is kept in ``fig.influence``.
    """
    import matplotlib.pyplot as plt

    from .model_plot import _model_title

    tab = influence_measures(fit)
    th = influence_thresholds(fit)["screening"]
    labels = np.asarray(tab.index)
    infl = _influential(tab)
    panels = [(c, f"DFBETAS: {c[4:]}", th["|DFBETAS|"], 0.0, True)
              for c in tab.columns if c.startswith("dfb_")]
    panels += [("dffit", "DFFITS", th["|DFFITS|"], 0.0, True),
               ("cov_r", "COVRATIO", th["|COVRATIO - 1|"], 1.0, True),
               ("cook_d", "Cook's distance", th["Cook's distance"], 0.0, False)]
    if ncols is None:
        ncols = 2 if len(panels) <= 4 else 3
    nrows = int(np.ceil(len(panels) / ncols))
    if figsize is None:
        figsize = (3.8 * ncols, 2.8 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    axes = list(axes.ravel())
    any_beyond = False
    for ax, (col, name, cut, centre, both) in zip(axes, panels):
        v = tab[col].to_numpy()
        dev = np.abs(v - centre)
        beyond = dev > cut
        any_beyond |= bool((beyond & ~infl).any())
        top = np.zeros_like(beyond)
        top[[i for i in np.argsort(-dev) if beyond[i]][:id_n]] = True
        _needle_panel(ax, v, centre, cut, labels, infl, top, both=both, zoom=zoom,
                      name=name, interactive=interactive)
        lines = (f"{centre - cut:.2g}, {centre + cut:.2g}" if centre and both
                 else f"\u00b1{cut:.2g}" if both else f"{cut:.2g}")
        ax.set_title(f"{name}  (lines at {lines})", fontsize=10)
        ax.set_xlabel("Observation")
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    fig.suptitle(title if title is not None else _model_title(fit) + ": influence",
                 fontsize=12, color=INK)
    rect = _legend(fig, infl, any_beyond, "")
    fig.tight_layout(rect=rect)
    fig.influence = tab
    return fig
