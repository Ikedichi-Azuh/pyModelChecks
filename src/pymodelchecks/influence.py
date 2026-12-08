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
        pear = np.asarray(getattr(fit, "resid_pearson"), float)
        disp, glm_like = float(d.scale), True
    return Xw, e, pear, disp, glm_like


def influence_measures(fit, flags: bool = False):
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

    An observation is marked ``influential`` when any of R's rules holds:
    |DFBETAS| > 1, |DFFITS| > 3 sqrt(p / (n - p)), |1 - COVRATIO| > 3p / (n - p),
    the F(p, n - p) probability of Cook's distance > 0.5, or leverage > 3p/n.

    Parameters
    ----------
    fit : fitted statsmodels OLS, WLS, GLM or discrete (Logit, Probit,
        Poisson) model.
    flags : bool
        If True, return the table of which rule each observation breaks
        (True/False per column) instead of the values.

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
    si = np.sqrt(np.clip((np.sum(e**2) - e**2 / omh) / (df_res - 1), 1e-300, None))
    dfbeta = (Xw @ xxi) * (e / omh)[:, None]
    dfbetas = dfbeta / np.outer(si, np.sqrt(np.diag(xxi)))
    dffit = e * np.sqrt(h) / (si * omh)
    cov_r = (si / s) ** (2 * p) / omh
    if glm_like:
        cook = (pear / omh) ** 2 * h / (disp * p)
    else:
        cook = (e / (s * omh)) ** 2 * h / p

    names = [str(c) for c in fit.model.exog_names]
    names = ["intercept" if c in ("Intercept", "const") else c for c in names]
    cols = [f"dfb_{c}" for c in names]
    labels = _row_labels(fit, n)
    vals = pd.DataFrame(dfbetas, columns=cols, index=labels)
    vals["dffit"] = dffit
    vals["cov_r"] = cov_r
    vals["cook_d"] = cook
    vals["hat"] = h

    inf = pd.DataFrame(np.abs(dfbetas) > 1, columns=cols, index=labels)
    inf["dffit"] = np.abs(dffit) > 3 * np.sqrt(p / (n - p))
    inf["cov_r"] = np.abs(1 - cov_r) > 3 * p / (n - p)
    inf["cook_d"] = stats.f.cdf(cook, p, n - p) > 0.5
    inf["hat"] = h > 3 * p / n
    if flags:
        return inf
    vals["influential"] = inf.any(axis=1).to_numpy()
    return vals


def influence_plot(fit, id_n: int = 3, ncols=None, figsize=None, title=None):
    """Index plots of DFBETAS (one panel per coefficient), DFFITS and COVRATIO.

    Dashed lines mark the size-adjusted cut-offs common in practice:
    +-2/sqrt(n) for DFBETAS, +-2 sqrt(p/n) for DFFITS and 1 +- 3p/n for
    COVRATIO. Points beyond them are red; the ``id_n`` most extreme in each
    panel are labelled. The stricter rules of R's ``influence.measures()``
    are in the ``influential`` column of :func:`influence_measures`.

    Returns
    -------
    matplotlib Figure; the table is kept in ``fig.influence``.
    """
    import matplotlib.pyplot as plt

    from .model_plot import _model_title

    tab = influence_measures(fit)
    n = len(tab)
    p = sum(c.startswith("dfb_") for c in tab.columns)
    idx = np.arange(n)
    labels = np.asarray(tab.index)
    panels = [(c, f"DFBETAS: {c[4:]}", 2 / np.sqrt(n), 0.0)
              for c in tab.columns if c.startswith("dfb_")]
    panels += [("dffit", "DFFITS", 2 * np.sqrt(p / n), 0.0),
               ("cov_r", "COVRATIO", 3 * p / n, 1.0)]
    if ncols is None:
        ncols = 2 if len(panels) <= 4 else 3
    nrows = int(np.ceil(len(panels) / ncols))
    if figsize is None:
        figsize = (3.6 * ncols, 2.8 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    axes = list(axes.ravel())
    for ax, (col, name, cut, centre) in zip(axes, panels):
        v = tab[col].to_numpy()
        dev = np.abs(v - centre)
        out = dev > cut
        ax.vlines(idx, centre, v, color=np.where(out, ALERT, POINT), lw=1)
        ax.scatter(idx[out], v[out], s=14, color=ALERT, zorder=3)
        for c in (centre - cut, centre + cut):
            ax.axhline(c, color=INK_2, ls="--", lw=1)
        ax.axhline(centre, color=INK, lw=0.8)
        for i in np.argsort(-dev)[:id_n]:
            if out[i]:
                ax.annotate(str(labels[i]), (idx[i], v[i]), fontsize=8, color=INK,
                            xytext=(3, 0), textcoords="offset points")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Observation index")
        _style(ax)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    fig.suptitle(title if title is not None else _model_title(fit) + ": influence",
                 fontsize=12, color=INK)
    fig.tight_layout()
    fig.influence = tab
    return fig
