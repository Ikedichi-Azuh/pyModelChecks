"""Partial-residual (component + residual) and added-variable plots, as R's
``car::crPlots()`` and ``car::avPlots()``."""

from __future__ import annotations

import re
import warnings

import numpy as np
from scipy import stats

from ._style import CURVE_OK, INK, POINT, _style


def _design(fit):
    """X, coefficient names, term -> columns (intercept dropped), working
    residuals, working weights and the working response."""
    from .model_plot import _LINEAR, _working_weights

    model = fit.model
    name = type(model).__name__
    if name in {"GLS", "GLSAR"}:
        raise NotImplementedError("not available for GLS/GLSAR")
    X = np.asarray(model.exog, float)
    names = list(model.exog_names)[:np.asarray(model.exog).shape[1]]
    k = X.shape[1]
    beta = np.asarray(fit.params, float)[:k]
    eta = X @ beta
    if name in _LINEAR:
        w = np.broadcast_to(np.asarray(getattr(model, "weights", 1.0), float),
                            (X.shape[0],)).copy()
        rw = np.asarray(model.endog, float) - eta
    else:
        is_glm = any(c.__name__ == "GLM" for c in type(model).__mro__)
        w = _working_weights(fit, name, is_glm)
        if is_glm:
            rw = np.asarray(fit.resid_working, float)
        else:   # discrete: working residual (y - mu) * d eta / d mu
            mu = np.asarray(fit.predict(), float)
            y = np.asarray(model.endog, float)
            if name in {"Poisson", "NegativeBinomial", "NegativeBinomialP"}:   # log link
                rw = (y - mu) / mu
            else:  # Logit / Probit
                dmu = (mu * (1 - mu)) if name == "Logit" else stats.norm.pdf(eta)
                rw = (y - mu) / np.clip(dmu, 1e-12, None)
    data = getattr(model, "data", None)
    spec = getattr(data, "design_info", None) or getattr(data, "model_spec", None)
    if spec is not None and hasattr(spec, "term_name_slices"):
        groups = {n: list(range(s.start, s.stop)) for n, s in spec.term_name_slices.items()}
    elif spec is not None and hasattr(spec, "term_slices"):
        groups = {str(t): list(range(s.start, s.stop)) for t, s in spec.term_slices.items()}
    else:
        const = [j for j in range(k) if np.ptp(X[:, j]) == 0]
        groups = {names[j]: [j] for j in range(k) if j not in const}
    groups = {n: c for n, c in groups.items() if n not in ("Intercept", "1")}
    return X, names, beta, groups, rw, w, eta


def _factor_levels(names, cols, Xcols):
    """Level label per row for a dummy-coded factor term."""
    labs = []
    for nm in names:
        m = re.search(r"\[(?:T\.)?(.*)\]$", nm)
        labs.append(m.group(1) if m else nm)
    out = np.full(Xcols.shape[0], "reference", dtype=object)
    for j, lab in enumerate(labs):
        out[Xcols[:, j] == 1] = lab
    return out


def _term_values(fit, term):
    """The original values of a factor term, from the model's data frame."""
    frame = getattr(getattr(fit.model, "data", None), "frame", None)
    if frame is None:
        return None
    m = re.fullmatch(r"C\((\w+)(?:,.*)?\)", term)
    var = m.group(1) if m else term
    if var in frame.columns and len(frame) == fit.model.exog.shape[0]:
        return frame[var].astype(str).to_numpy(dtype=object)
    return None


def _grid(n_panels, ncols, figsize, w=3.6, h=3.6):
    import matplotlib.pyplot as plt

    ncols = max(1, min(ncols, n_panels))
    nrows = int(np.ceil(n_panels / ncols))
    if figsize is None:
        figsize = (w * ncols, h * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    axes = list(axes.ravel())
    for ax in axes[n_panels:]:
        ax.set_visible(False)
    return fig, axes


def partial_residual_plot(fit, terms=None, ncols: int = 3, figsize=None, title=None):
    """Component + residual (partial-residual) plots, as R's ``car::crPlots()``.

    For each term the partial residual, working residual + the term's
    contribution to the linear predictor (centred, as R's
    ``residuals(fit, type = "partial")``), is plotted against the predictor.
    The blue line is the fitted linear component; the red LOWESS curve
    follows the data. If the red curve bends away from the blue line, the
    predictor's effect is not linear on the link scale: add a quadratic or
    spline term or transform the predictor. Factor terms get box plots per
    level.

    Parameters
    ----------
    fit : fitted statsmodels OLS, WLS, GLM or discrete model.
    terms : list of str, optional
        Terms to plot (names as in the formula, e.g. ``"x"``); default all.

    Returns
    -------
    matplotlib Figure; the partial residuals are in ``fig.partial_residuals``
    (a DataFrame, one column per term).
    """
    import pandas as pd

    from .model_plot import _lowess, _model_title

    X, names, beta, groups, rw, _, _ = _design(fit)
    if terms is not None:
        groups = {t: groups[t] for t in terms}
    fig, axes = _grid(len(groups), ncols, figsize)
    pres = {}
    for ax, (term, cols) in zip(axes, groups.items()):
        Xc = X[:, cols] - X[:, cols].mean(axis=0)
        comp = Xc @ beta[cols]
        pr = rw + comp
        pres[term] = pr
        is_factor = all(set(np.unique(X[:, j])) <= {0.0, 1.0} for j in cols) and \
            (len(cols) > 1 or "[" in names[cols[0]])
        if is_factor:
            lev = _term_values(fit, term)
            if lev is None:
                lev = _factor_levels([names[j] for j in cols], cols, X[:, cols])
            levels = sorted(pd.unique(lev), key=lambda v: (v != "reference", v))
            ax.boxplot([pr[lev == lv] for lv in levels], widths=0.5, patch_artist=True,
                       boxprops=dict(facecolor="#d6e6f9", edgecolor=POINT),
                       medianprops=dict(color=INK))
            ax.set_xticks(np.arange(1, len(levels) + 1), levels)
        elif len(cols) == 1:
            x = X[:, cols[0]]
            o = np.argsort(x)
            ax.scatter(x, pr, s=14, color=POINT, alpha=0.7, lw=0)
            ax.plot(x[o], comp[o], color=CURVE_OK, lw=1.6, ls="--")
            _lowess(ax, x, pr)
        else:
            warnings.warn(f"term {term} has several columns; plotted against its "
                          "combined component", stacklevel=2)
            o = np.argsort(comp)
            ax.scatter(comp, pr, s=14, color=POINT, alpha=0.7, lw=0)
            ax.plot(comp[o], comp[o], color=CURVE_OK, lw=1.6, ls="--")
            _lowess(ax, comp, pr)
        ax.set_xlabel(term)
        ax.set_ylabel("Component + residual")
        ax.set_title(f"Partial residuals: {term}", fontsize=10)
        ax.set_box_aspect(1)
        _style(ax)
    fig.suptitle(title if title is not None else _model_title(fit), fontsize=12, color=INK)
    fig.tight_layout()
    fig.partial_residuals = pd.DataFrame(pres)
    return fig


def added_variable_plot(fit, ncols: int = 3, figsize=None, title=None, id_n: int = 2):
    """Added-variable (partial regression) plots, as R's ``car::avPlots()``.

    For each coefficient the response and that column of the design matrix
    are both regressed on all the other columns; the plot shows the two sets
    of residuals against each other. The slope of the line is exactly the
    coefficient in the full model, so the plot shows which observations
    drive it: points far out on either axis have most leverage on that
    coefficient. For GLMs the working response and the final IRLS weights
    are used.

    Returns
    -------
    matplotlib Figure; the residual pairs are in ``fig.added_variable``
    (a dict: coefficient -> (x residuals, y residuals)).
    """
    from .model_plot import _label_top, _model_title, _row_labels

    X, names, beta, groups, rw, w, eta = _design(fit)
    z = eta + rw                                   # working response
    y_name = getattr(fit.model, "endog_names", None)   # as car::avPlots: "y | others"
    if not isinstance(y_name, str) or not y_name:
        y_name = "response"
    sw = np.sqrt(w)
    coefs = [j for cols in groups.values() for j in cols]
    fig, axes = _grid(len(coefs), ncols, figsize)
    labels = _row_labels(fit, X.shape[0])
    out = {}
    for ax, j in zip(axes, coefs):
        others = [c for c in range(X.shape[1]) if c != j]
        A = X[:, others] * sw[:, None]
        B = np.column_stack([X[:, j], z]) * sw[:, None]
        coef, *_ = np.linalg.lstsq(A, B, rcond=None)
        R = (B - A @ coef) / sw[:, None]               # back to the data scale
        ex, ey = R[:, 0], R[:, 1]
        out[names[j]] = (ex, ey)
        ax.scatter(ex, ey, s=14, color=POINT, alpha=0.7, lw=0)
        grid = np.linspace(ex.min(), ex.max(), 2)
        ax.plot(grid, beta[j] * grid, color=CURVE_OK, lw=1.6)
        _label_top(ax, ex, ey, np.abs(ex) * np.abs(ey - beta[j] * ex) + np.abs(ex),
                   labels, id_n)
        ax.set_xlabel(f"{names[j]} | others")
        ax.set_ylabel(f"{y_name} | others")
        ax.set_title(f"Added variable: {names[j]}  (slope {beta[j]:.3g})", fontsize=10)
        ax.set_box_aspect(1)
        _style(ax)
    fig.suptitle(title if title is not None else _model_title(fit), fontsize=12, color=INK)
    fig.tight_layout()
    fig.added_variable = out
    return fig
