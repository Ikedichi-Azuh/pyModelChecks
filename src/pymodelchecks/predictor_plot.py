"""Residuals against each predictor."""

from __future__ import annotations

import re
import warnings

import numpy as np

from ._style import CURVE_OK, INK, POINT, _is_dharma, _style

_MAX_LEVELS = 5  # numeric columns with this many distinct values or fewer are categorical


def _predictor_frame(fit, X=None):
    """Predictors as a DataFrame aligned with the model's observations."""
    import pandas as pd

    if X is not None:
        if isinstance(X, pd.DataFrame):
            return X
        X = np.asarray(X)
        if X.ndim == 1:
            X = X[:, None]
        return pd.DataFrame(X, columns=[f"x{j}" for j in range(X.shape[1])])

    model = getattr(fit, "model", None)
    if model is None:
        raise ValueError("pass the predictors with X=")
    data = getattr(model, "data", None)
    frame = getattr(data, "frame", None)
    formula = getattr(model, "formula", None)
    if frame is not None and formula is not None:
        lhs, _, rhs = str(formula).partition("~")
        lhs_names = set(re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", lhs))
        cols = []
        for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", rhs):
            if tok in frame.columns and tok not in lhs_names and tok not in cols:
                cols.append(tok)
        rows = getattr(data, "row_labels", None)
        sub = frame[cols]
        if rows is not None and len(rows) != len(frame):
            sub = sub.loc[rows]
        return sub
    exog = np.asarray(model.exog, float)
    names = list(getattr(model, "exog_names", None)
                 or [f"x{j}" for j in range(exog.shape[1])])
    keep = [j for j in range(exog.shape[1]) if np.ptp(exog[:, j]) > 0]
    labels = getattr(data, "row_labels", None)
    df = pd.DataFrame(exog[:, keep], columns=[names[j] for j in keep])
    if labels is not None and len(labels) == len(df):
        df.index = labels
    return df


def _residuals(fit):
    from .model_plot import model_diagnostics

    if _is_dharma(fit):
        return (np.asarray(fit.scaled_residuals, float), "Scaled residuals",
                True, getattr(fit, "model", None))
    d = model_diagnostics(fit)
    return np.asarray(d.std_residuals, float), d.std_label, False, fit


def predictor_plot(fit, X=None, ncols: int = 3, figsize=None, title=None,
                   id_n: int = 0):
    """Residuals against each predictor, one panel per variable.

    The quickest way to see a missing quadratic term, a wrong functional
    form or a predictor whose effect changes the spread. Numeric predictors
    get a scatter plot with a red lowess smoother; predictors with at most
    five distinct values (factors, dummies) get box plots per level.

    Parameters
    ----------
    fit : a fitted statsmodels model (standardized residuals, as in
        :func:`model_plot`) or a DHARMa result from
        pyDHARMa's ``simulate_residuals`` (scaled residuals in [0, 1], with dashed
        lines at 0.25, 0.5 and 0.75). The DHARMa route works for any model,
        including mixed models and GAMs.
    X : DataFrame or array, optional
        Predictors to plot against, one row per observation. By default
        they are taken from the model: the variables named on the right of
        the formula, or the non-constant columns of the design matrix for
        array fits (``sm.OLS(y, X)``). Needed for pyGAM and external
        simulations.
    ncols : panels per row
    figsize : (width, height), optional. Default 3.6 x 3.0 inches per panel.
    title : str, optional
    id_n : number of largest residuals to label in each panel (default 0)

    Returns
    -------
    matplotlib Figure
    """
    import matplotlib.pyplot as plt
    import pandas as pd

    from .model_plot import _fit_title, _label_top, _lowess

    resid, ylabel, uniform, model_fit = _residuals(fit)
    if X is None and model_fit is None:
        raise ValueError("this DHARMa result has no model: pass X=")
    P = _predictor_frame(model_fit, X)
    if len(P) != resid.shape[0]:
        raise ValueError(f"X has {len(P)} rows but there are {resid.shape[0]} "
                         "residuals")
    labels = np.asarray(P.index)
    if P.shape[1] == 0:
        raise ValueError("the model has no non-constant predictors")

    k = P.shape[1]
    ncols = max(1, min(ncols, k))
    nrows = int(np.ceil(k / ncols))
    if figsize is None:
        figsize = (3.6 * ncols, 3.0 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    axes = list(axes.ravel())
    ref = dict(color=INK, ls="--", lw=1.2, zorder=1)
    pt = dict(s=16, color=POINT, zorder=2)
    score = np.abs(resid - 0.5) if uniform else np.abs(resid)

    for ax, col in zip(axes, P.columns):
        v = P[col]
        categorical = (not pd.api.types.is_numeric_dtype(v)
                       or pd.api.types.is_bool_dtype(v)
                       or v.nunique(dropna=True) <= _MAX_LEVELS)
        if uniform:
            for yv in (0.25, 0.75):
                ax.axhline(yv, **{**ref, "color": CURVE_OK})
            ax.axhline(0.5, **ref)
        else:
            ax.axhline(0, **ref)
        if categorical:
            levels = list(pd.unique(v.dropna()))
            try:
                levels = sorted(levels)
            except TypeError:
                pass
            vv = v.to_numpy()
            groups = [resid[vv == lev] for lev in levels]
            ax.boxplot(groups,
                       widths=0.5, patch_artist=True,
                       boxprops=dict(facecolor="#d6e6f9", edgecolor=POINT),
                       medianprops=dict(color=INK, lw=1.4),
                       whiskerprops=dict(color=POINT),
                       capprops=dict(color=POINT),
                       flierprops=dict(marker="o", markersize=3,
                                       markerfacecolor=POINT,
                                       markeredgecolor=POINT))
            ax.set_xticks(np.arange(1, len(levels) + 1),
                          [str(lev) for lev in levels])
        else:
            x = v.to_numpy(float)
            ax.scatter(x, resid, **pt)
            _lowess(ax, x, resid)
            if id_n:
                _label_top(ax, x, resid, score, labels, id_n)
        if uniform:
            ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel(str(col))
        ax.set_ylabel(ylabel)
        ax.set_title(f"Residuals vs {col}", fontsize=11)
        _style(ax)
    for ax in axes[k:]:
        ax.set_visible(False)
    fig.suptitle(title if title is not None else _fit_title(fit),
                 fontsize=12, color=INK)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig.tight_layout()
    return fig
