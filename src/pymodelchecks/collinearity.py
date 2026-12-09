"""Variance inflation factors (VIF / generalized VIF), as in R's ``car::vif``."""

from __future__ import annotations

import numpy as np

from ._style import ALERT, INK_2, _style

AMBER = "#e8a33d"
GOOD = "#3a9b5b"


def _terms(fit):
    """(term name, coefficient positions) for each model term, intercept dropped.

    Formula fits group the dummy columns of a factor into one term, so that a
    factor gets one generalized VIF. Fits without a formula use one term per column.
    """
    model = fit.model
    names = list(model.exog_names)
    k = len(names)
    data = getattr(model, "data", None)
    spec = getattr(data, "design_info", None) or getattr(data, "model_spec", None)
    groups = None
    if spec is not None and hasattr(spec, "term_name_slices"):        # patsy
        groups = {n: range(sl.start, sl.stop) for n, sl in spec.term_name_slices.items()}
    elif spec is not None and hasattr(spec, "term_slices"):           # formulaic
        groups = {str(t): range(sl.start, sl.stop) for t, sl in spec.term_slices.items()}
    if groups is not None:
        terms = [(n, list(idx)) for n, idx in groups.items() if n not in ("Intercept", "1")]
    else:
        exog = np.asarray(model.exog, float)
        const = [j for j in range(exog.shape[1]) if np.ptp(exog[:, j]) == 0]
        terms = [(names[j], [j]) for j in range(exog.shape[1]) if j not in const]
    # models with extra parameters (negative binomial alpha, beta precision ...)
    # carry them after the mean coefficients; only the mean part is used
    return [(n, [j for j in idx if j < k]) for n, idx in terms], k


def vif(fit, plot: bool = False, ax=None):
    """Variance inflation factors for a fitted statsmodels model.

    Computed from the correlation matrix of the coefficient estimates, the way
    R's ``car::vif`` does it, so it works for linear models and GLMs alike (the
    GLM weights are taken into account). For a term with several coefficients,
    such as a factor with three or more levels or a polynomial, the generalized
    VIF of Fox & Monette (1992) is given.

    Parameters
    ----------
    fit : fitted statsmodels results with at least two terms besides the intercept.
    plot : bool
        Also draw a bar chart with the usual thresholds 5 and 10.
    ax : matplotlib Axes, optional

    Returns
    -------
    pandas.DataFrame indexed by term with columns ``GVIF``, ``Df`` and
    ``GVIF^(1/(2*Df))``. For one-coefficient terms GVIF is the ordinary VIF;
    for comparing terms with different Df, square the last column, which puts
    it on the VIF scale (that is what the plot shows).

    Rules of thumb: below 5 is low, 5 to 10 moderate, above 10 high collinearity.
    """
    import pandas as pd

    terms, k = _terms(fit)
    if len(terms) < 2:
        raise ValueError("vif needs at least two terms besides the intercept")
    cov = np.asarray(fit.cov_params())[:k, :k]
    keep = sorted(j for _, idx in terms for j in idx)
    pos = {j: i for i, j in enumerate(keep)}
    v = cov[np.ix_(keep, keep)]
    sd = np.sqrt(np.diag(v))
    R = v / np.outer(sd, sd)
    det_R = np.linalg.det(R)

    rows = []
    for name, idx in terms:
        inside = [pos[j] for j in idx]
        outside = [i for i in range(len(keep)) if i not in inside]
        g = (np.linalg.det(R[np.ix_(inside, inside)])
             * np.linalg.det(R[np.ix_(outside, outside)]) / det_R)
        df = len(idx)
        rows.append((name, g, df, g ** (1 / (2 * df))))
    out = pd.DataFrame(rows, columns=["term", "GVIF", "Df", "GVIF^(1/(2*Df))"]).set_index("term")

    if plot:
        _plot_vif(out, ax)
    return out


def _plot_vif(table, ax=None):
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 0.45 * len(table) + 1.4))
    adj = table["GVIF^(1/(2*Df))"].to_numpy() ** 2      # on the VIF scale
    colors = [GOOD if a < 5 else AMBER if a < 10 else ALERT for a in adj]
    y = np.arange(len(table))[::-1]
    ax.barh(y, adj, color=colors, height=0.6)
    ax.set_yticks(y, table.index)
    for yi, a in zip(y, adj):
        ax.text(a, yi, f" {a:.1f}", va="center", fontsize=8.5, color=INK_2)
    for x, ls in ((5, "--"), (10, "-")):
        ax.axvline(x, color=INK_2, lw=1, ls=ls)
    ax.set_xlim(0, max(11, adj.max() * 1.15))
    ax.set_xlabel("VIF  (GVIF^(1/Df) for multi-coefficient terms)")
    ax.set_title("Collinearity: green < 5, amber 5-10, red > 10", fontsize=10)
    _style(ax)
    return ax


def condition_indices(fit):
    """Condition indices and variance-decomposition proportions (Belsley,
    Kuh & Welsch 1980), as ``perturb::colldiag()`` or ``olsrr::ols_eigen_cindex()``.

    The design matrix, intercept included, is scaled to unit column length
    (not centred) and decomposed by SVD. Each row is one dimension:

    * ``condition_index``: largest singular value / this one. Above 30
      signals strong collinearity (10 to 30 moderate).
    * one column per coefficient: the share of that coefficient's variance
      tied to this dimension. A high condition index with two or more
      proportions above 0.5 shows *which* coefficients are entangled.

    Unlike :func:`vif`, this also catches collinearity with the intercept,
    e.g. a predictor with a large mean and little spread.

    Returns
    -------
    pandas.DataFrame, rows sorted from the smallest to the largest index.
    """
    import pandas as pd

    X = np.asarray(fit.model.exog, float)
    names = [str(c) for c in fit.model.exog_names][:X.shape[1]]   # NB: no alpha
    Xs = X / np.linalg.norm(X, axis=0)
    _, sv, vt = np.linalg.svd(Xs, full_matrices=False)
    phi = (vt.T ** 2) / sv**2                 # coefficient x dimension
    prop = (phi / phi.sum(axis=1, keepdims=True)).T
    out = pd.DataFrame(prop, columns=names)
    out.insert(0, "condition_index", sv[0] / sv)
    out.index = pd.RangeIndex(1, len(sv) + 1, name="dimension")
    return out
