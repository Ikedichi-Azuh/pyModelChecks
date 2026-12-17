"""Classic 2x3 regression diagnostics, plus residual autocorrelation plots, like R's ``plot()`` for lm/glm fits.

These are classic diagnostics: they use the usual deviance/Pearson
residuals and leverage from the fitted model.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import stats

from ._style import ALERT, CURVE_OK, INK, INK_2, OUTLIER, POINT, _style

_LINEAR = {"OLS", "WLS"}
_DISCRETE = {"Poisson", "Logit", "Probit"}


@dataclass
class ModelDiagnostics:
    """Quantities shown by :func:`model_plot`."""

    fitted: np.ndarray          # x-axis: fitted values / linear predictor
    residuals: np.ndarray       # raw (lm) or deviance/Pearson (glm) residuals
    std_residuals: np.ndarray   # standardized residuals (Q-Q)
    std_pearson: np.ndarray     # standardized Pearson residuals (leverage plot)
    leverage: np.ndarray        # hat values
    cooks_distance: np.ndarray
    n_params: int
    labels: np.ndarray
    fitted_label: str
    resid_label: str
    std_label: str
    studentized: np.ndarray = None  # externally studentized residuals
    scale: float = 1.0              # dispersion / residual variance
    unit_scale: bool = True         # residuals already on a unit scale
    acf_residuals: np.ndarray = None  # residuals for ACF/PACF/variogram
    acf_label: str = "Standardized residuals"


def _row_labels(fit, n):
    labels = getattr(getattr(fit.model, "data", None), "row_labels", None)
    if labels is None or len(labels) != n:
        return np.arange(n)
    return np.asarray(labels)


def _working_weights(fit, name, is_glm) -> np.ndarray:
    """IRLS working weights 1 / (V(mu) g'(mu)^2), times prior weights."""
    model = fit.model
    if is_glm:
        mu = np.asarray(fit.mu, float)
        w = np.asarray(model.family.weights(mu), float)
        n = w.shape[0]
        for attr in ("var_weights", "freq_weights"):
            pw = getattr(model, attr, None)
            if pw is not None:
                w = w * np.broadcast_to(np.asarray(pw, float), (n,))
        return w
    mu = np.asarray(fit.predict(), float)
    if name == "Poisson":
        return mu
    if name == "Logit":
        return mu * (1 - mu)
    if name == "Probit":
        eta = np.asarray(fit.fittedvalues, float)
        return stats.norm.pdf(eta) ** 2 / np.clip(mu * (1 - mu), 1e-300, None)
    if name in {"NegativeBinomial", "NegativeBinomialP"}:
        # log link: W = mu^2 / Var(y), Var(y) = mu + alpha * mu^power
        alpha, power = _nb_alpha_power(fit)
        return mu**2 / (mu + alpha * mu**power)
    raise NotImplementedError(f"no working weights for {name}")


def _nb_alpha_power(fit):
    model = fit.model
    alpha = float(np.asarray(fit.params, float)[-1])
    if type(model).__name__ == "NegativeBinomial":
        power = {"nb2": 2.0, "nb1": 1.0, "geometric": 2.0}[model.loglike_method]
        if model.loglike_method == "geometric":
            alpha = 1.0
    else:
        power = float(model.parameterization)
    return alpha, power


def _nb_diagnostics(fit) -> ModelDiagnostics:
    """Leverage, residuals and Cook's distance for discrete NB models.

    statsmodels cannot compute influence for these models, so we use the
    equivalent GLM quantities at the fitted dispersion: IRLS weights
    W = mu^2 / Var(y) with Var(y) = mu + alpha * mu^power (log link).
    """
    model = fit.model
    name = type(model).__name__
    params = np.asarray(fit.params, float)
    alpha = float(params[-1])
    beta = params[:-1]
    if name == "NegativeBinomial":
        power = {"nb2": 2.0, "nb1": 1.0, "geometric": 2.0}[model.loglike_method]
        if model.loglike_method == "geometric":
            alpha = 1.0
    else:
        power = float(model.parameterization)
    X = np.asarray(model.exog, float)
    y = np.asarray(model.endog, float)
    mu = np.asarray(fit.predict(), float)
    var = mu + alpha * mu**power
    w = mu**2 / var
    Q, _ = np.linalg.qr(X * np.sqrt(w)[:, None])
    h = np.sum(Q**2, axis=1)
    one_minus_h = np.clip(1.0 - h, 1e-12, None)
    pear = (y - mu) / np.sqrt(var)
    if power == 2.0:
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = np.where(y > 0, y * np.log(y / mu), 0.0)
            t2 = (y + 1 / alpha) * np.log((1 + alpha * y) / (1 + alpha * mu))
        dev = np.sign(y - mu) * np.sqrt(np.clip(2 * (t1 - t2), 0, None))
        resid, resid_label = dev, "Deviance residuals"
    else:
        resid, resid_label = pear, "Pearson residuals"
    p = beta.shape[0]
    std = resid / np.sqrt(one_minus_h)
    std_p = pear / np.sqrt(one_minus_h)
    cooks = std_p**2 * h / (p * one_minus_h)
    stud = np.sign(resid) * np.sqrt(resid**2 + h * pear**2 / one_minus_h)
    # as R's rstudent() for glm.nb: divided by the leave-one-out sigma
    # (only binomial and Poisson keep the dispersion fixed at 1)
    n = h.shape[0]
    disp_i = (np.sum(resid**2) - resid**2 / one_minus_h) / max(n - p - 1, 1)
    with np.errstate(invalid="ignore"):
        stud = stud / np.where(disp_i > 0, np.sqrt(np.clip(disp_i, 0, None)), np.nan)
    std_label = "Standardized residuals"
    return ModelDiagnostics(
        X @ beta + np.log(mu / np.exp(X @ beta)), resid, std, std_p, h, cooks,
        p, _row_labels(fit, h.shape[0]), "Predicted values (linear predictor)",
        resid_label, std_label, stud, 1.0, True,
    )


def _linear_core(resid_w, Xw, scale):
    """Leverage, standardized/studentized residuals, Cook's for (whitened) LM."""
    Q, _ = np.linalg.qr(Xw)
    h = np.sum(Q**2, axis=1)
    p = int(np.linalg.matrix_rank(Xw))
    one_minus_h = np.clip(1 - h, 1e-12, None)
    std = resid_w / np.sqrt(scale * one_minus_h)
    cooks = std**2 * h / (p * one_minus_h)
    n = resid_w.shape[0]
    stud = std * np.sqrt((n - p - 1) / np.clip(n - p - std**2, 1e-12, None))
    return h, p, std, cooks, stud


def _gls_diagnostics(fit) -> ModelDiagnostics:
    """GLS / GLSAR: diagnostics on the whitened (decorrelated) scale.

    With error covariance scale * S and S = L L', the normalized residuals
    L^-1 e / sigma are independent under the model (R's
    ``resid(gls, type = "normalized")``). Leverage and Cook's distance use
    the whitened design L^-1 X. Plot 1 still shows the raw residuals.
    """
    from scipy.linalg import solve_triangular

    from ._gls import _gls_covariance

    model = fit.model
    scale = float(fit.scale)
    S = _gls_covariance(fit) / scale
    L = np.linalg.cholesky(S)
    X = np.asarray(model.exog, float)
    fitted = X @ np.asarray(fit.params, float)
    resid = np.asarray(model.endog, float) - fitted
    Xw = solve_triangular(L, X, lower=True)
    rw = solve_triangular(L, resid, lower=True)
    h, p, std, cooks, stud = _linear_core(rw, Xw, scale)
    return ModelDiagnostics(
        fitted, resid, std, std, h, cooks, p, _row_labels(fit, h.shape[0]),
        "Fitted values", "Residuals", "Standardized residuals", stud, scale,
        False, rw / np.sqrt(scale), "Normalized residuals",
    )


class _PyGAMData:
    def __init__(self, row_labels):
        self.row_labels = row_labels


def _is_pygam(fit) -> bool:
    return type(fit).__module__.split(".")[0] == "pygam"


class _PyGAMFit:
    """Wraps a fitted pyGAM model with the data it was fitted to, so the
    classic diagnostics can treat it like a statsmodels result."""

    def __init__(self, gam, X, y, weights=None):
        if X is None or y is None:
            raise ValueError(
                "pyGAM models do not keep their data: pass the fitting data, "
                "e.g. model_plot(gam, X=X, y=y)")
        labels = getattr(X, "index", None)
        self.gam = gam
        self.X = np.asarray(X, float)
        if self.X.ndim == 1:
            self.X = self.X[:, None]
        self.y = np.asarray(y, float).ravel()
        self.weights = (np.ones_like(self.y) if weights is None
                        else np.asarray(weights, float).ravel())
        model_cls = type(type(gam).__name__, (), {})
        self.model = model_cls()
        self.model.data = _PyGAMData(None if labels is None else np.asarray(labels))
        self.model.family = None


def _as_fit(fit, X=None, y=None, weights=None):
    if isinstance(fit, _PyGAMFit):
        return fit
    if _is_pygam(fit):
        return _PyGAMFit(fit, X, y, weights)
    return fit


def _pygam_diagnostics(f) -> ModelDiagnostics:
    """Penalized-GAM diagnostics for pyGAM, as mgcv defines them: leverage
    from the penalized hat matrix, Cook's distance with the effective
    degrees of freedom, dispersion from the Pearson residuals."""
    import scipy.sparse as sps

    gam, X, y, w0 = f.gam, f.X, f.y, f.weights
    dist = gam.distribution
    dname = type(dist).__name__
    B = gam._modelmat(X)
    B = B.toarray() if sps.issparse(B) else np.asarray(B, float)
    eta = np.asarray(B @ gam.coef_, float).ravel()
    mu = np.asarray(gam.link.mu(eta, dist), float).ravel()
    sw = np.asarray(gam._W(mu, w0, y).diagonal(), float)   # sqrt IRLS weights
    m = B.shape[1]
    P = gam._P()
    P = P.toarray() if sps.issparse(P) else np.asarray(P, float)
    if getattr(gam.terms, "hasconstraint", False):
        C = gam._C()
        P = P + (C.toarray() if sps.issparse(C) else np.asarray(C, float))
    eps = np.finfo(float).eps
    A = B * sw[:, None]
    M = A.T @ A + P + np.sqrt(eps) * np.eye(m)
    h = np.sum((A @ np.linalg.inv(M)) * A, axis=1)
    p = float(np.sum(h))                                   # effective df
    n = y.shape[0]
    V = np.asarray(dist.V(mu), float)
    levels = getattr(dist, "levels", None)
    if dname == "BinomialDist" and levels is not None:
        lv = np.broadcast_to(np.asarray(levels, float), (n,))
        V = mu * (1 - mu / lv)
    pear = (y - mu) * np.sqrt(w0) / np.sqrt(V)
    dev = np.asarray(gam.deviance_residuals(X, y, weights=w0), float).ravel()
    fixed_scale = dname in {"PoissonDist", "BinomialDist"}
    scale = 1.0 if fixed_scale else float(np.sum(pear**2) / max(n - p, 1.0))
    one_minus_h = np.clip(1.0 - h, 1e-12, None)
    std = dev / np.sqrt(scale * one_minus_h)
    std_p = pear / np.sqrt(scale * one_minus_h)
    cooks = std_p**2 * h / (p * one_minus_h)
    lik = np.sign(dev) * np.sqrt(dev**2 + h * pear**2 / one_minus_h)
    if fixed_scale:
        disp_i = np.ones(n)
    else:
        tot = np.sum(dev**2)
        disp_i = np.clip((tot - dev**2 / one_minus_h) / max(n - p - 1, 1.0), 1e-12, None)
    stud = lik / np.sqrt(disp_i)
    identity = type(gam.link).__name__ == "IdentityLink"
    return ModelDiagnostics(
        eta, dev, std, std_p, h, cooks, p, _row_labels(f, n),
        "Fitted values" if identity else "Predicted values (linear predictor)",
        "Residuals" if dname == "NormalDist" else "Deviance residuals",
        "Standardized residuals", stud, scale, bool(fixed_scale),
    )


def model_diagnostics(fit, X=None, y=None, weights=None) -> ModelDiagnostics:
    """Compute residuals, leverage and Cook's distances for a fitted model.

    Supports statsmodels OLS, WLS, GLS, GLSAR, GLM (all families), GLMGam,
    the discrete models Poisson, NegativeBinomial(P), Logit and Probit, and
    pyGAM models. For GAMs (GLMGam, pyGAM) leverage comes from the penalized
    hat matrix and Cook's distance uses the effective degrees of freedom, as
    mgcv's ``influence.gam()`` and ``cooks.distance.gam()``. pyGAM models do
    not keep their data: pass ``X``, ``y`` (and ``weights`` if used).
    """
    fit = _as_fit(fit, X, y, weights)
    if isinstance(fit, _PyGAMFit):
        return _pygam_diagnostics(fit)
    model = getattr(fit, "model", None)
    name = type(model).__name__
    if name in {"GLS", "GLSAR"}:
        return _gls_diagnostics(fit)
    if name in _LINEAR:
        resid = np.asarray(fit.resid, float)
        w = np.broadcast_to(np.asarray(getattr(model, "weights", 1.0), float),
                            resid.shape)
        Xw = np.asarray(model.exog, float) * np.sqrt(w)[:, None]
        Q, _ = np.linalg.qr(Xw)
        h = np.sum(Q**2, axis=1)
        p = int(np.linalg.matrix_rank(Xw))
        rw = resid * np.sqrt(w)
        std = rw / np.sqrt(float(fit.scale) * np.clip(1 - h, 1e-12, None))
        cooks = std**2 * h / (p * np.clip(1 - h, 1e-12, None))
        fitted = np.asarray(fit.fittedvalues, float)
        n = rw.shape[0]
        # externally studentized (leave-one-out sigma), like R's rstudent()
        df = n - p - 1
        stud = std * np.sqrt(df / np.clip(n - p - std**2, 1e-12, None))
        return ModelDiagnostics(
            fitted, rw, std, std, h, cooks, p,
            _row_labels(fit, h.shape[0]), "Fitted values", "Residuals",
            "Standardized residuals", stud, float(fit.scale), False,
        )
    is_glm = any(c.__name__ == "GLM" for c in type(model).__mro__)
    if name in {"NegativeBinomial", "NegativeBinomialP"}:
        return _nb_diagnostics(fit)
    if is_glm or name in _DISCRETE:
        # Leverage from the IRLS (expected-information) working weights, as
        # R's hatvalues() does. statsmodels' influence classes use the
        # observed information, which differs for non-canonical links
        # (e.g. Gamma/log, probit).
        X = np.asarray(model.exog, float)
        w = _working_weights(fit, name, is_glm)
        is_gam = name == "GLMGam"
        if is_gam:
            # penalized hat matrix X (X'WX + S)^-1 X'W, as mgcv's model$hat
            h = np.asarray(fit.get_hat_matrix_diag(observed=False), float)
        else:
            Q, _ = np.linalg.qr(X * np.sqrt(w)[:, None])
            h = np.sum(Q**2, axis=1)
        if is_glm:
            scale = float(fit.scale)
            dev = np.asarray(fit.resid_deviance, float)
            pear = np.asarray(fit.resid_pearson, float)
            fitted = np.asarray(model.family.link(np.asarray(fit.mu)), float)
            resid, resid_label = dev, "Deviance residuals"
        else:
            scale = 1.0
            pear = np.asarray(fit.resid_pearson, float)
            dev = getattr(fit, "resid_dev", None)
            fitted = np.asarray(fit.fittedvalues, float)  # linear predictor
            if dev is not None:
                resid, resid_label = np.asarray(dev, float), "Deviance residuals"
            else:
                resid, resid_label = pear, "Pearson residuals"
        one_minus_h = np.clip(1.0 - h, 1e-12, None)
        std = resid / np.sqrt(scale * one_minus_h)
        std_p = pear / np.sqrt(scale * one_minus_h)
        # GAMs: effective degrees of freedom, as mgcv's cooks.distance.gam()
        n_par = float(np.sum(h)) if is_gam else int(np.linalg.matrix_rank(X))
        cooks = std_p**2 * h / (n_par * one_minus_h)
        std_label = "Standardized residuals"
        # Studentized residuals as in R's rstudent.glm (Williams' likelihood
        # residuals): sign(d) * sqrt(d^2 + h * p^2 / (1 - h)), divided by a
        # leave-one-out dispersion estimate (fixed at 1 for Poisson /
        # binomial-type models). For a Gaussian GLM this equals the usual
        # externally studentized residual.
        p = n_par if is_gam else int(len(fit.params))
        n = h.shape[0]
        lik = np.sign(resid) * np.sqrt(resid**2 + h * pear**2 / one_minus_h)
        fam = getattr(model, "family", None)
        fixed_scale = (not is_glm) or type(fam).__name__ in {"Poisson", "Binomial"}
        if fixed_scale:
            disp_i = np.ones(n)
        else:
            # leave-one-out dispersion from the deviance residuals, as R's
            # lm.influence()$sigma (via weighted.residuals) does for GLMs
            tot = np.sum(resid**2)
            disp_i = (tot - resid**2 / one_minus_h) / max(n - p - 1, 1)
            disp_i = np.clip(disp_i, 1e-12, None)
        stud = lik / np.sqrt(disp_i)
        return ModelDiagnostics(
            fitted, resid, std, std_p, h, cooks, n_par if is_gam else p,
            _row_labels(fit, h.shape[0]), "Predicted values (linear predictor)",
            resid_label, std_label, stud, scale,
            bool(fixed_scale),
        )
    raise NotImplementedError(
        f"model_plot() supports OLS, WLS, GLS, GLSAR, GLM, GLMGam, pyGAM and "
        f"discrete count/binary models; "
        f"got {name}."
    )


def _smooth_excluded(d, smooth):
    """Observations left out of the smoother: with smooth="robust", those
    whose Cook's distance exceeds R's rule F(0.5; p, n - p)."""
    if smooth != "robust":
        return np.zeros(d.cooks_distance.shape[0], bool)
    return np.nan_to_num(d.cooks_distance) > _cook_cut(d)


def _outlier_mask(fit, d, alpha=0.05):
    """Bonferroni outlier test on the studentized residuals, as R's
    car::outlierTest(): t with n - p - 1 df for linear and negative binomial
    models, normal for other GLMs; an outlier if n * p-value < alpha."""
    st = np.asarray(d.studentized, float)
    n = st.shape[0]
    a = np.abs(np.nan_to_num(st))
    name = type(fit.model).__name__
    fam = type(getattr(fit.model, "family", None)).__name__
    # car::outlierTest(): t for lm and for glm.nb (class "negbin"), normal
    # for other glm fits
    if (name in {"OLS", "WLS", "GLS", "GLSAR", "NegativeBinomial", "NegativeBinomialP"}
            or fam == "NegativeBinomial"):
        p = 2 * stats.t.sf(a, max(n - d.n_params - 1, 1))
    else:
        p = 2 * stats.norm.sf(a)
    return np.minimum(1.0, n * p) < alpha


def _cook_cut(d):
    n_obs = d.cooks_distance.shape[0]
    return stats.f.ppf(0.5, d.n_params, max(n_obs - d.n_params, 1))


def _lowess(ax, x, y, keep=None):
    """Red LOWESS line (f = 2/3, 3 robustness iterations, as R's lowess()).
    ``keep``: boolean mask of the observations the line is fitted to."""
    from statsmodels.nonparametric.smoothers_lowess import lowess

    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if keep is not None:
        ok &= np.asarray(keep, bool)
    if ok.sum() < 5:
        return
    sm_ = lowess(y[ok], x[ok], frac=2 / 3, it=3, return_sorted=True)
    ax.plot(sm_[:, 0], sm_[:, 1], color=ALERT, lw=1.8, zorder=3)


def _label_top(ax, x, y, score, labels, k):
    if k <= 0:
        return
    idx = np.argsort(-np.abs(score))[:k]
    for i in idx:
        ax.annotate(str(labels[i]), (x[i], y[i]), xytext=(4, 2),
                    textcoords="offset points", fontsize=8, color=INK)


def _limited_scatter(ax, x, y, axis_lim, labels, id_n, score, pt, colors=None):
    """Scatter with a fixed y-range; points beyond it become edge triangles.

    ``axis_lim`` is the y-axis half-range, or None to show every point.
    ``colors``: optional colour per point (points and edge triangles).
    Returns the y-axis half-range used.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    score = np.asarray(score, float)
    if colors is not None:
        colors = np.asarray(colors, object)
        pt = {k: v for k, v in pt.items() if k != "color"}
    if axis_lim is None:
        ax.scatter(x, y, **pt, **({} if colors is None else {"c": list(colors)}))
        _label_top(ax, x, y, score, labels, id_n)
        return max(3.0, float(np.nanmax(np.abs(y))) * 1.08)
    inside = np.abs(y) <= axis_lim * 0.97
    ax.scatter(x[inside], y[inside], **pt,
               **({} if colors is None else {"c": list(colors[inside])}))
    edge = axis_lim * 0.97
    for sign, marker in ((1, "^"), (-1, "v")):
        out = (sign * y > edge) & np.isfinite(y)
        if out.any():
            ax.scatter(x[out], np.full(out.sum(), sign * edge), marker=marker,
                       s=40, zorder=3, clip_on=False,
                       **({"color": ALERT} if colors is None else {"c": list(colors[out])}))
            for i in np.flatnonzero(out):
                ax.annotate(f"{labels[i]} ({y[i]:.1f})", (x[i], sign * edge),
                            xytext=(5, -10 if sign > 0 else 4),
                            textcoords="offset points", fontsize=8, color=INK)
    _label_top(ax, x, y, np.where(inside, score, 0.0), labels, id_n)
    return float(axis_lim)


# --------------------------------------------------------------------------
# autocorrelation helpers
# --------------------------------------------------------------------------

_VARIOGRAM_METHODS = ("spherical", "exponential")


def _vg_model(method, h, nugget, psill, rng):
    h = np.asarray(h, float)
    if method == "spherical":
        r = np.clip(h / rng, 0.0, 1.0)
        return nugget + psill * (1.5 * r - 0.5 * r**3)
    # exponential, parameterised by the practical range (95 % of the sill)
    return nugget + psill * (1.0 - np.exp(-3.0 * h / rng))


@dataclass
class VariogramResult:
    """Empirical residual semivariogram with optional fitted models."""

    distance: np.ndarray      # bin centres (mean pair distance per bin)
    semivariance: np.ndarray  # 0.5 * mean squared difference per bin
    n_pairs: np.ndarray
    variance: float           # residual variance (the sill if no autocorrelation)
    fits: dict                # method -> {"nugget", "partial_sill", "range", "sill"}
    envelope: np.ndarray = None  # (2, n_bins) permutation band, or None

    def model(self, method, h):
        f = self.fits[method]
        return _vg_model(method, h, f["nugget"], f["partial_sill"], f["range"])


def residual_variogram(residuals, coords, method=None, n_bins: int = 15,
                       max_dist=None, max_points: int = 2000, seed=0,
                       n_perm: int = 0, level: float = 0.95):
    """Empirical semivariogram of residuals, with fitted variogram models.

    Parameters
    ----------
    residuals : array (n,)
    coords : array (n, 2) or a tuple ``(x, y)`` of projected spatial
        coordinates. Distances are Euclidean, so use linear units such as
        metres, not longitude and latitude in degrees.
    method : {"spherical", "exponential"}, list of them, or None for both
    n_bins : number of equal-width distance bins
    max_dist : largest distance considered (default: half the largest
        pairwise distance)
    max_points : random subsample size used when n is larger
    seed : seed of that subsample and of the permutations
    n_perm : number of permutations for the envelope (0: none). The
        residuals are shuffled over the locations, which destroys any
        spatial structure; the band holds the central ``level`` share of
        the permuted semivariances in each bin. Points outside it are
        unlikely under "no spatial autocorrelation".
    level : coverage of the envelope (default 0.95)

    The models (nugget + partial sill, with a range) are fitted by weighted
    least squares to the binned semivariances, weighting each bin by its
    number of pairs. For the exponential model the reported range is the
    practical range (distance at which 95 % of the sill is reached).
    """
    from scipy.optimize import least_squares
    from scipy.spatial.distance import pdist

    r = np.asarray(residuals, float).ravel()
    xy = _as_coords(coords, r.shape[0])
    ok = np.isfinite(r) & np.all(np.isfinite(xy), axis=1)
    r, xy = r[ok], xy[ok]
    if r.shape[0] > max_points:
        idx = np.random.default_rng(seed).choice(r.shape[0], max_points,
                                                 replace=False)
        r, xy = r[idx], xy[idx]
    d = pdist(xy)
    g = 0.5 * pdist(r[:, None], "sqeuclidean")
    if max_dist is None:
        max_dist = 0.5 * float(d.max())
    keep = (d > 0) & (d <= max_dist)
    d, g = d[keep], g[keep]
    edges = np.linspace(0.0, max_dist, n_bins + 1)
    b = np.clip(np.digitize(d, edges) - 1, 0, n_bins - 1)
    npairs = np.bincount(b, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        dist = np.bincount(b, d, n_bins) / npairs
        sv = np.bincount(b, g, n_bins) / npairs
    m = npairs > 0
    dist, sv, npairs = dist[m], sv[m], npairs[m]
    var = float(np.var(r, ddof=1))
    envelope = None
    if n_perm:
        rng = np.random.default_rng(seed)
        perm = np.empty((n_perm, int(m.sum())))
        for k in range(n_perm):
            gp = 0.5 * pdist(rng.permutation(r)[:, None], "sqeuclidean")[keep]
            with np.errstate(invalid="ignore", divide="ignore"):
                perm[k] = (np.bincount(b, gp, n_bins) / np.bincount(b, minlength=n_bins))[m]
        a = (1 - level) / 2
        envelope = np.quantile(perm, [a, 1 - a], axis=0)

    methods = _variogram_methods(method)
    fits = {}
    w = np.sqrt(npairs / npairs.sum())
    for meth in methods:
        top = max(float(sv.max()), var)
        x0 = [max(float(sv[0]) * 0.5, 1e-6), max(top - float(sv[0]) * 0.5, 1e-6),
              max_dist * 0.5]

        def res(theta, meth=meth):
            return w * (_vg_model(meth, dist, *theta) - sv)

        sol = least_squares(res, x0, bounds=([0, 0, max_dist * 1e-3],
                                             [np.inf, np.inf, max_dist * 4]))
        nug, ps, rg = (float(v) for v in sol.x)
        fits[meth] = {"nugget": nug, "partial_sill": ps, "range": rg,
                      "sill": nug + ps}
    return VariogramResult(dist, sv, npairs, var, fits, envelope)


def _variogram_methods(method):
    if method is None:
        return list(_VARIOGRAM_METHODS)
    ms = [method] if isinstance(method, str) else list(method)
    for m in ms:
        if m not in _VARIOGRAM_METHODS:
            raise ValueError('method must be "spherical" or "exponential"')
    return ms


@dataclass
class CorrelogramResult:
    """Spatial correlogram of residuals: Moran's I per distance class."""

    distance: np.ndarray      # mean pair distance per class
    moran_i: np.ndarray       # Moran's I per class
    n_pairs: np.ndarray
    expected: float           # E[I] = -1/(n-1) without autocorrelation
    p_value: np.ndarray = None   # two-sided permutation p-value per class
    envelope: np.ndarray = None  # (2, n_classes) permutation band, or None


def residual_correlogram(residuals, coords, n_bins: int = 15, max_dist=None,
                         max_points: int = 2000, seed=0, n_perm: int = 99,
                         level: float = 0.95):
    """Spatial correlogram of residuals: Moran's I per distance class.

    For each distance class, Moran's I is computed with binary weights
    (pairs whose distance falls in the class), as in R's
    ``ncf::correlog()`` and ``spdep::moran()`` with a distance-band
    neighbour list. I > 0 means residuals that far apart are more alike
    than expected; values near ``E[I] = -1/(n-1)`` mean no
    autocorrelation at that distance. Where the variogram shows how
    dissimilarity grows with distance, the correlogram shows correlation
    directly, on a -1 to 1 like scale, and tests each class.

    Parameters
    ----------
    residuals : array (n,)
    coords : array (n, 2) or a tuple ``(x, y)`` of projected spatial
        coordinates (Euclidean distances, so not degrees).
    n_bins : number of equal-width distance classes
    max_dist : largest distance considered (default: half the largest
        pairwise distance)
    max_points : random subsample size used when n is larger
    seed : seed of that subsample and of the permutations
    n_perm : number of permutations (0: none). The residuals are shuffled
        over the locations; this gives a two-sided p-value per class and an
        envelope holding the central ``level`` share of the permuted I.
    level : coverage of the envelope (default 0.95)
    """
    from scipy.spatial.distance import pdist

    r = np.asarray(residuals, float).ravel()
    xy = _as_coords(coords, r.shape[0])
    ok = np.isfinite(r) & np.all(np.isfinite(xy), axis=1)
    r, xy = r[ok], xy[ok]
    if r.shape[0] > max_points:
        idx = np.random.default_rng(seed).choice(r.shape[0], max_points,
                                                 replace=False)
        r, xy = r[idx], xy[idx]
    n = r.shape[0]
    d = pdist(xy)
    if max_dist is None:
        max_dist = 0.5 * float(d.max())
    keep = (d > 0) & (d <= max_dist)
    edges = np.linspace(0.0, max_dist, n_bins + 1)
    b = np.clip(np.digitize(d[keep], edges) - 1, 0, n_bins - 1)
    npairs = np.bincount(b, minlength=n_bins)
    m = npairs > 0
    iu, ju = np.triu_indices(n, k=1)
    iu, ju = iu[keep], ju[keep]

    def moran(z):
        z = z - z.mean()
        cross = np.bincount(b, z[iu] * z[ju], n_bins)
        with np.errstate(invalid="ignore", divide="ignore"):
            # I = n / S0 * sum_ij w_ij z_i z_j / sum z^2, with S0 = 2 * pairs
            return (n * cross / (npairs * np.sum(z**2)))[m]

    with np.errstate(invalid="ignore", divide="ignore"):
        dist = (np.bincount(b, d[keep], n_bins) / npairs)[m]
    obs = moran(r)
    expected = -1.0 / (n - 1)
    p_value = envelope = None
    if n_perm:
        rng = np.random.default_rng(seed)
        perm = np.array([moran(rng.permutation(r)) for _ in range(n_perm)])
        dev = np.abs(perm - expected)
        p_value = (1 + np.sum(dev >= np.abs(obs - expected) - 1e-12, axis=0)) / (n_perm + 1)
        a = (1 - level) / 2
        envelope = np.quantile(perm, [a, 1 - a], axis=0)
    return CorrelogramResult(dist, obs, npairs[m], expected, p_value, envelope)


def _as_coords(coords, n):
    if isinstance(coords, (tuple, list)) and len(coords) == 2 and n != 2:
        xy = np.column_stack([np.asarray(c, float).ravel() for c in coords])
    else:
        xy = np.asarray(coords, float)
        if xy.ndim == 1:
            xy = xy[:, None]
    if xy.shape[0] != n:
        raise ValueError(
            f"coords has {xy.shape[0]} rows but the model has {n} "
            "observations (drop rows with missing values first)")
    return xy


def _plot_acf(ax, r, nlags, partial, pt_color):
    from statsmodels.tsa.stattools import acf as _acf, pacf as _pacf

    n = r.shape[0]
    if partial:
        # lag 0 included (always 1, as in the ACF); the bounds apply from lag 1
        vals = _pacf(r, nlags=nlags, method="ywm")
    else:
        vals = _acf(r, nlags=nlags, fft=True)
    lags = np.arange(0, nlags + 1)
    band = 1.96 / np.sqrt(n)
    out = (np.abs(vals) > band) & (lags > 0)
    ax.vlines(lags[~out], 0, vals[~out], color=pt_color, lw=1.6)
    ax.vlines(lags[out], 0, vals[out], color=ALERT, lw=1.6)
    ax.axhline(0, color=INK, lw=0.8, zorder=1)
    for yv in (-band, band):
        ax.axhline(yv, color=CURVE_OK, ls="--", lw=1.2, zorder=1)
    lo = min(-0.25, float(np.min(vals)) - 0.05, -band * 1.3)
    ax.set_ylim(lo, 1.05)
    ax.set_xlim(-0.5, nlags + 0.5)
    ax.set_xlabel("Lag")
    ax.set_ylabel("Partial ACF" if partial else "ACF")
    return vals


def _fmt(v, ref=1.0):
    return "0" if abs(v) < 1e-4 * max(abs(ref), 1e-12) else f"{v:.3g}"


def _plot_variogram(ax, vg, method, pt):
    if vg.envelope is not None:
        ax.fill_between(vg.distance, vg.envelope[0], vg.envelope[1],
                        color=INK_2, alpha=0.18, lw=0, zorder=0,
                        label="permutation envelope")
    ax.scatter(vg.distance, vg.semivariance, **pt)
    hh = np.linspace(0, float(vg.distance.max()) * 1.05, 200)
    f = vg.fits[method]
    ax.plot(hh, vg.model(method, hh), color=ALERT, lw=1.6, zorder=3)
    ax.axhline(vg.variance, color=INK, ls="--", lw=1.2, zorder=1,
               label=f"residual variance = {vg.variance:.3g}")
    ax.text(0.97, 0.05,
            f"nugget = {_fmt(f['nugget'], f['sill'])}\nsill = {f['sill']:.3g}\n"
            f"range = {f['range']:.3g}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            color=INK)
    top = max(float(vg.semivariance.max()), f["sill"], vg.variance,
              float(vg.envelope.max()) if vg.envelope is not None else 0) * 1.15
    ax.set_ylim(0, top)
    ax.set_xlim(0, hh.max())
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.set_xlabel("Distance")
    ax.set_ylabel("Semivariance")
    ax.set_title(f"Variogram ({method.capitalize()})", fontsize=11)


def _plot_correlogram(ax, cg, pt):
    if cg.envelope is not None:
        ax.fill_between(cg.distance, cg.envelope[0], cg.envelope[1],
                        color=INK_2, alpha=0.18, lw=0, zorder=0)
    ax.axhline(cg.expected, color=INK, ls="--", lw=1.2, zorder=1)
    ax.plot(cg.distance, cg.moran_i, color=pt["color"], lw=1.2, zorder=2)
    sig = (cg.p_value < 0.05) if cg.p_value is not None else np.zeros(
        cg.distance.shape[0], bool)
    ax.scatter(cg.distance[~sig], cg.moran_i[~sig], s=pt.get("s", 22),
               color=pt["color"], zorder=3)
    if sig.any():
        ax.scatter(cg.distance[sig], cg.moran_i[sig], s=pt.get("s", 22),
                   color=ALERT, zorder=4)
    lo = min(float(np.nanmin(cg.moran_i)), cg.expected)
    hi = max(float(np.nanmax(cg.moran_i)), cg.expected)
    if cg.envelope is not None:
        lo, hi = min(lo, float(cg.envelope.min())), max(hi, float(cg.envelope.max()))
    pad = 0.15 * max(hi - lo, 0.1)
    ax.set_ylim(lo - pad, hi + pad * 2.2)
    ax.set_xlim(0, float(cg.distance.max()) * 1.05)
    ax.set_xlabel("Distance")
    ax.set_ylabel("Moran's I")
    ax.set_title("Correlogram (Moran's I)", fontsize=11)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [Line2D([], [], color=INK, ls="--", lw=1.2)]
    labels = [f"E[I] = {cg.expected:.3g}"]
    if cg.envelope is not None:
        handles.insert(0, Patch(color=INK_2, alpha=0.18, lw=0))
        labels.insert(0, "permutation envelope")
    if sig.any():
        handles.append(Line2D([], [], ls="", marker="o", ms=5, color=ALERT))
        labels.append("p < 0.05")
    ax.legend(handles, labels, loc="upper right", fontsize=8, frameon=False)


def model_plot(fit, figsize=(10.5, 7.8), id_n: int = 3, title=None,
               qq_line: str = "quartiles", linetype: str = "dashed",
               ylim=3, cook_ylim="auto", smooth: str | None = "robust",
               X=None, y=None, weights=None):
    """Classic diagnostic plots for a fitted model in one 2x3 figure.

    For autocorrelation checks (ACF, PACF, variograms) see
    :func:`autocorr_plot`.

    Panels, as in R's ``plot()`` for ``lm`` / ``glm``:

    Top row:

    1. Residuals vs fitted values: raw model residuals (deviance residuals
       for GLMs), automatic y-axis, red LOWESS smoother
    2. Normal Q-Q plot of the standardized residuals
    3. Scale-Location: ``sqrt(|standardized residuals|)`` vs fitted values,
       with a red LOWESS smoother

    Bottom row:

    4. Studentized residuals vs fitted values, with a dashed line at 0 and
       blue dashed lines at -2 and +2. Values outside -2 and +2 are not
       outliers; they are observations with unusually large residuals
       relative to their estimated standard deviation (> +2: observed much
       higher than predicted; < -2: observed much lower than predicted).
       The y-axis runs from -3 to 3 (ticks -2 to 2).
    5. Standardized residuals (Pearson-based for GLMs) vs leverage, with a LOWESS smoother
    6. Cook's distance vs observation index (vertical bars) on a 0 to 0.4
       axis, with a dashed line at the common 4 / n rule of thumb. Bars
       above 0.4 end in a red triangle labelled with their value.

    For GLMs, the x-axis is the linear predictor and the residuals are
    deviance residuals, as in R. The ``id_n`` most extreme observations are
    labelled in each panel (by DataFrame index when the model was fitted
    from a formula or DataFrame).

    Parameters
    ----------
    fit : fitted statsmodels OLS, WLS, GLM or discrete model
    figsize : (width, height) in inches
    id_n : int
        Number of points to label in each panel.
    title : str, optional
        Figure title. Defaults to the model type.
    qq_line : {"quartiles", "45"}
        Reference line of the Q-Q plot. ``"quartiles"`` (default) goes
        through the first and third quartiles, like R's ``qqline()``;
        ``"45"`` is the identity line y = x.
    linetype : {"dashed", "solid"}
        Line style of the Q-Q reference line.
    ylim : float or None
        Y-axis range of the Q-Q, studentized and leverage panels (default 3). The Q-Q and leverage panels
        show -ylim..ylim including the end tick labels; the studentized panel
        shows ticks strictly inside (e.g. -2..2). Points beyond the range are
        drawn as triangles on the edge, labelled with their value. None
        widens the axes to show every point.

    Colours: red points are influential (Cook's distance above
    F(0.5; p, n - p)); orange points are outliers that are not influential
    (Bonferroni outlier test on the studentized residuals at 0.05, as R's
    ``car::outlierTest()``); all others are blue.
    cook_ylim : "auto", float or None
        Upper y-axis limit of the Cook's distance panel. ``"auto"`` (default):
        the largest Cook's distance among the non-influential observations
        plus 0.05; bars of influential observations above it end in a red
        triangle labelled with their value. A number sets the limit; None
        widens it to the largest Cook's distance.
    smooth : {"robust", "lowess", None}
        Red smoother in the Residuals vs Fitted, Scale-Location and
        Residuals vs Leverage panels. All are LOWESS with span 2/3 and three
        robustness iterations, as R's ``lowess()``. ``"lowess"`` fits it to
        every observation, as R's ``plot.lm``. ``"robust"`` (default) leaves
        out influential observations, those with Cook's distance above
        R's rule F(0.5; p, n - p): robustness iterations downweight large
        residuals, but they cannot stop a single high-leverage point from
        pulling the line, because it dominates its own neighbourhood. Those
        observations stay in the plots, drawn in red and labelled; unless
        ``ylim=None``, the panels with fitted values or leverage on the x-axis
        zoom to the other observations and show them as red edge markers
        labelled with their values. ``None`` draws no smoother.

    Returns
    -------
    matplotlib Figure. ``fig.flagged`` holds the table from
    :func:`flagged_points`: observations with ``|studentized residual| > 2``,
    leverage > 2p/n or Cook's distance > 4/n. ``fig.smooth_excluded`` lists
    the observations left out of the smoother (empty unless
    ``smooth="robust"``).
    """
    import matplotlib.pyplot as plt

    if qq_line not in ("quartiles", "45"):
        raise ValueError('qq_line must be "quartiles" or "45"')
    if linetype not in ("dashed", "solid"):
        raise ValueError('linetype must be "dashed" or "solid"')
    if smooth not in ("robust", "lowess", None):
        raise ValueError('smooth must be "robust", "lowess" or None')
    fit = _as_fit(fit, X, y, weights)
    d = model_diagnostics(fit)
    infl = _smooth_excluded(d, smooth)
    keep = ~infl
    # influential (red) independent of the smoother choice; outliers (orange)
    infl_c = np.nan_to_num(d.cooks_distance) > _cook_cut(d)
    outl = _outlier_mask(fit, d) & ~infl_c
    col = np.full(d.cooks_distance.shape[0], POINT, dtype=object)
    col[outl] = OUTLIER
    col[infl_c] = ALERT

    def smoother(ax, x, y):
        if smooth is not None:
            _lowess(ax, x, y, keep)

    # With smooth="robust" the panels with a smoother (and the studentized
    # panel) zoom to the other observations; influential points outside the
    # zoomed axes are drawn as red markers on the edge, labelled with their
    # values. ylim=None keeps every point inside the axes.
    zoom = bool(infl.any()) and ylim is not None
    show = keep if zoom else np.ones_like(keep)
    lab_inf = d.labels[infl]

    def _span(v, pad=0.05, lo=None):
        v = np.asarray(v, float)[show]
        v = v[np.isfinite(v)]
        a, b = float(v.min()), float(v.max())
        w = (b - a) or 1.0
        return (a - pad * w if lo is None else lo), b + pad * w

    def mark(ax, x, y, box=None, legend=False):
        # influential points: red, labelled, never hidden
        if not infl.any():
            return
        x, y = np.asarray(x, float)[infl], np.asarray(y, float)[infl]
        lbl = None
        for xi, yi, lab in zip(x, y, lab_inf):
            if box is None:
                ax.scatter([xi], [yi], s=22, color=ALERT, zorder=4, label=lbl)
                ax.annotate(str(lab), (xi, yi), xytext=(4, 2), textcoords="offset points",
                            fontsize=8, color=INK)
                lbl = None
                continue
            x0, x1, y0, y1 = box
            cx, cy = min(max(xi, x0), x1), min(max(yi, y0), y1)
            if (cx, cy) == (xi, yi):
                ax.scatter([xi], [yi], s=22, color=ALERT, zorder=4, label=lbl)
                ax.annotate(str(lab), (xi, yi), xytext=(4, 2), textcoords="offset points",
                            fontsize=8, color=INK)
            else:
                marker = (">" if xi > x1 else "<" if xi < x0 else "^" if yi > y1 else "v")
                ax.scatter([cx], [cy], marker=marker, s=40, color=ALERT, zorder=4,
                           clip_on=False, label=lbl)
                ax.annotate(f"{lab} ({xi:.3g}, {yi:.3g})", (cx, cy),
                            xytext=(-4, 6 if cy < (y0 + y1) / 2 else -12),
                            textcoords="offset points", fontsize=8, color=INK, ha="right", zorder=5)
            lbl = None

    fig, axes = plt.subplots(2, 3, figsize=figsize)
    axes = list(axes.ravel())
    ax1, ax2, ax_sl, ax3, ax4, ax_ck = axes
    # one point style and one reference-line style for all panels
    pt = dict(s=16, color=POINT, zorder=2)
    ref = dict(color=INK, ls="--", lw=1.2, zorder=1)
    fx = _span(d.fitted) if zoom else None

    # 1. raw residuals vs fitted (automatic axis)
    ax1.scatter(d.fitted[keep], d.residuals[keep], s=16, c=list(col[keep]), zorder=2)
    ax1.axhline(0, **ref)
    smoother(ax1, d.fitted, d.residuals)
    _label_top(ax1, d.fitted, d.residuals, np.where(infl, 0.0, d.residuals), d.labels, id_n)
    if zoom:
        ry = _span(d.residuals, pad=0.08)
        ax1.set_xlim(*fx)
        ax1.set_ylim(*ry)
        mark(ax1, d.fitted, d.residuals, (*fx, *ry), legend=True)
    else:
        mark(ax1, d.fitted, d.residuals, legend=True)
    ax1.set_xlabel(d.fitted_label)
    ax1.set_ylabel(d.resid_label)
    ax1.set_title("Residuals vs Fitted", fontsize=11)

    # 2. normal Q-Q
    std = d.std_residuals
    ok = np.isfinite(std)
    order = np.argsort(std[ok])
    n = ok.sum()
    theo = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)
    ss = std[ok][order]
    if qq_line == "quartiles":
        q_s = np.quantile(ss, [0.25, 0.75])
        q_t = stats.norm.ppf([0.25, 0.75])
        slope = (q_s[1] - q_s[0]) / (q_t[1] - q_t[0])
        inter = q_s[0] - slope * q_t[0]
    else:
        slope, inter = 1.0, 0.0
    xx = np.array([theo.min(), theo.max()])
    ax2.plot(xx, inter + slope * xx, color=INK,
             ls="--" if linetype == "dashed" else "-", lw=1.2, zorder=1)
    lim2 = None if ylim is None else float(ylim) * 1.1
    lim2 = _limited_scatter(ax2, theo, ss, lim2, d.labels[ok][order], id_n,
                            ss, pt, colors=col[ok][order])
    ax2.set_ylim(-lim2, lim2)
    if ylim is not None:
        ax2.set_yticks(np.arange(-int(ylim), int(ylim) + 1))
    ax2.set_xlabel("Theoretical quantiles")
    ax2.set_ylabel(d.std_label)
    ax2.set_title("Q-Q Residuals", fontsize=11)

    # 3. scale-location
    sl = np.sqrt(np.abs(d.std_residuals))
    ax_sl.scatter(d.fitted[keep], sl[keep], s=16, c=list(col[keep]), zorder=2)
    smoother(ax_sl, d.fitted, sl)
    _label_top(ax_sl, d.fitted, sl, np.where(infl, 0.0, sl), d.labels, id_n)
    sly = (0.0, max(float(np.nanmax(sl[show])) * 1.08, 1.0))
    ax_sl.set_ylim(*sly)
    if zoom:
        ax_sl.set_xlim(*fx)
        mark(ax_sl, d.fitted, sl, (*fx, *sly))
    else:
        mark(ax_sl, d.fitted, sl)
    ax_sl.set_xlabel(d.fitted_label)
    ax_sl.set_ylabel(r"$\sqrt{|\mathrm{" + d.std_label.replace(" ", r"\ ") + "}|}$")
    ax_sl.set_title("Scale-Location", fontsize=11)

    # 4. studentized residuals vs fitted: dashed 0 line, blue dashed +-2,
    #    y-axis zoomed to [-ylim, ylim], ticks strictly inside
    st = d.studentized
    ax3.axhline(0, **ref)
    for yv in (-2, 2):
        ax3.axhline(yv, **{**ref, "color": CURVE_OK})
    lim = _limited_scatter(ax3, d.fitted[show], st[show],
                           None if ylim is None else float(ylim),
                           d.labels[show], id_n, st[show], pt, colors=col[show])
    if ylim is None:
        lim = max(3.0, float(np.ceil(lim)))
    ax3.set_ylim(-lim, lim)
    if zoom:
        ax3.set_xlim(*fx)
        mark(ax3, d.fitted, st, (*fx, -lim * 0.97, lim * 0.97))
    ticks = np.arange(-int(np.floor(lim)) + 1, int(np.floor(lim)))
    if ticks.size > 9:
        ticks = ticks[ticks % 2 == 0]
    ax3.set_yticks(ticks)
    ax3.set_xlabel("Fitted Values" if d.fitted_label == "Fitted values"
                   else "Fitted Values (linear predictor)")
    ax3.set_ylabel("Studentized Residuals")
    ax3.set_title("Studentized Residuals vs Fitted Values", fontsize=11)

    # 5. residuals vs leverage (Cook's distance has its own panel)
    h, sp = d.leverage, d.std_pearson
    lim4 = None if ylim is None else float(ylim) * 1.1
    lim4 = _limited_scatter(ax4, h[show], sp[show], lim4, d.labels[show], id_n,
                            np.where(infl, 0.0, d.cooks_distance)[show], pt,
                            colors=col[show])
    ax4.axhline(0, **ref)
    smoother(ax4, h, sp)
    ax4.set_ylim(-lim4, lim4)
    if ylim is not None:
        ax4.set_yticks(np.arange(-int(ylim), int(ylim) + 1))
    hmax = max(float(np.nanmax(h[show])) * 1.05, 1e-3)
    ax4.set_xlim(0, hmax)
    if zoom:
        mark(ax4, h, sp, (0.0, hmax, -lim4 * 0.97, lim4 * 0.97))
    else:
        vis = infl & (np.abs(sp) <= lim4 * 0.97)   # beyond the axis: edge triangles
        mark4 = np.flatnonzero(vis)
        for i in mark4:
            ax4.scatter([h[i]], [sp[i]], s=22, color=ALERT, zorder=4)
            ax4.annotate(str(d.labels[i]), (h[i], sp[i]), xytext=(4, 2),
                         textcoords="offset points", fontsize=8, color=INK)
    ax4.set_xlabel("Leverage")
    ax4.set_ylabel("Standardized residuals")
    ax4.set_title("Residuals vs Leverage", fontsize=11)

    # 6. Cook's distance vs observation index, y-axis 0..cook_ylim
    ck = d.cooks_distance
    idx = np.arange(1, ck.shape[0] + 1)
    thr = 4.0 / ck.shape[0]
    if cook_ylim is None:
        top = max(float(np.nanmax(ck)) * 1.1, thr * 1.5)
    elif isinstance(cook_ylim, str):
        if cook_ylim != "auto":
            raise ValueError('cook_ylim must be "auto", a number or None')
        rest = ck[~infl_c & np.isfinite(ck)]
        top = (float(rest.max()) if rest.size else 0.0) + 0.05
        top = max(top, thr * 1.5)
    else:
        top = float(cook_ylim)
    over = ck > top
    ax_ck.vlines(idx, 0, np.minimum(ck, top), colors=list(col), lw=1.4)
    ax_ck.axhline(thr, **ref, label=f"4/n = {thr:.3g}")
    if over.any():
        ax_ck.scatter(idx[over], np.full(over.sum(), top), marker="^", s=40,
                      c=list(col[over]), zorder=3, clip_on=False)
        for i in np.flatnonzero(over):
            ax_ck.annotate(f"{d.labels[i]} ({ck[i]:.2g})", (idx[i], top),
                           xytext=(-6, -12), textcoords="offset points",
                           fontsize=8, color=INK, ha="right")
    ax_ck.legend(loc="center", fontsize=8, frameon=False)
    _label_top(ax_ck, idx, np.minimum(ck, top), np.where(over, 0.0, ck),
               d.labels, id_n)
    ax_ck.set_ylim(0, top)
    ax_ck.set_xlabel("Observation index")
    ax_ck.set_ylabel("Cook's distance")
    ax_ck.set_title("Cook's Distance", fontsize=11)

    for ax in axes:
        _style(ax)
    fig.suptitle(title if title is not None else _model_title(fit),
                 fontsize=12, color=INK)
    rect = None
    handles, texts = [], []
    from matplotlib.lines import Line2D
    if infl_c.any():
        handles.append(Line2D([], [], ls="", marker="o", ms=5, color=ALERT))
        texts.append(f"influential (Cook's distance > {_cook_cut(d):.2g})"
                     + (", left out of the red lines" if infl.any() else ""))
    if outl.any():
        handles.append(Line2D([], [], ls="", marker="o", ms=5, color=OUTLIER))
        texts.append("outlier, not influential (Bonferroni test)")
    if handles:
        fig.legend(handles=handles, labels=texts, loc="upper center",
                   bbox_to_anchor=(0.5, 0.955), ncol=len(handles), fontsize=8,
                   frameon=False, handletextpad=0.3, columnspacing=1.5)
        rect = (0, 0, 1, 0.95)
    for ax in axes:
        ax.set_box_aspect(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig.tight_layout(rect=rect, h_pad=1.6)
    fig.flagged = flagged_points(fit)  # table of flagged observations
    fig.smooth_excluded = list(d.labels[infl])
    fig.influential = list(d.labels[infl_c])
    fig.outliers = list(d.labels[outl])
    return fig


def _model_title(fit):
    model = fit.model
    title = type(model).__name__
    fam = getattr(model, "family", None)
    if fam is not None:
        title += f" ({type(fam).__name__}, {type(fam.link).__name__} link)"
    return title


def _autocorr_residuals(fit, normalise=True):
    """Residuals of the fitted model for the ACF / variogram."""
    d = model_diagnostics(fit)
    if d.acf_residuals is not None:
        if normalise:
            return np.asarray(d.acf_residuals, float), d.acf_label
        return (np.asarray(d.residuals, float) / np.sqrt(d.scale),
                "Raw residuals / sigma")
    return np.asarray(d.std_residuals, float), d.std_label


def _fit_title(fit):
    return _model_title(fit)


def autocorr_plot(fit, time=None, nlags=None, normalise: bool = True,
                  variogram: bool = False, method=None, coords=None,
                  envelope: bool = True, n_perm: int = 99, seed=0,
                  figsize=None, title=None, correlogram: bool = False):
    """Residual autocorrelation checks: ACF, PACF and, optionally, variograms.

    Panels, side by side:

    1. ACF and PACF of the residuals, in data order (or sorted by
       ``time``), with blue dashed +-1.96/sqrt(n) bands. Bars outside the
       band are red. A linear model fitted to a time series, where neither
       a GAM (mean structure) nor a GLS (covariance structure) handles the
       dependence, shows large low-lag spikes. For AR(p) errors the PACF
       cuts off after lag p.
    2. With ``variogram=True``: the empirical semivariogram of the
       residuals against distance (needs ``coords``), for spatial
       autocorrelation, with a fitted spherical and/or exponential model
       and its nugget, sill and range. If ``method`` is omitted, both are
       drawn side by side. Without spatial autocorrelation the points
       scatter around the dashed residual-variance line.
    3. With ``correlogram=True``: Moran's I of the residuals per distance
       class (needs ``coords``), with a permutation envelope; classes with
       a permutation p < 0.05 are red. Without spatial autocorrelation the
       points stay near the dashed line ``E[I] = -1/(n-1)``.

    Parameters
    ----------
    fit : fitted statsmodels OLS, WLS, GLS, GLSAR, GLM or discrete model.
    time : array-like, optional
        Time stamp of each observation; residuals are sorted by it.
    nlags : int, optional
        Number of lags (default ``min(10 * log10(n), n - 1)``, as in R).
    normalise : bool
        GLS/GLSAR only (default True): use the normalized residuals
        L^-1 e / sigma, like R's ``resid(fit, type = "normalized")``, so the
        panels show whether the fitted correlation structure removed the
        autocorrelation. False uses the raw residuals / sigma, which still
        carry the modelled correlation. Ignored for other models, which use
        standardized residuals.
    variogram : bool
        Add the residual semivariogram (default False). Needs ``coords``.
    method : {"spherical", "exponential"}, optional
        Variogram model; only valid with ``variogram=True``. Omitted: both.
    coords : array (n, 2) or tuple ``(x, y)``, optional
        Projected spatial coordinates of the observations. Distances are
        Euclidean, so use linear units such as metres, not longitude and
        latitude in degrees.
    envelope : bool
        Shade a permutation envelope on the variogram (default True): the
        residuals are shuffled over the locations ``n_perm`` times and the
        band holds the central 95 % of the permuted semivariances. Points
        below it at short distances point to positive spatial
        autocorrelation (nearby residuals are more alike than chance).
    n_perm : int
        Number of permutations for the envelope (default 99).
    seed : seed of the permutations
    figsize : (width, height), optional
        Default (9, 3.4) for ACF + PACF, (9, 6.8) with a second row
        (variograms and/or correlogram), (12, 6.8) with three panels there.
    correlogram : bool
        Add the spatial correlogram (default False). Needs ``coords``.
        Uses ``n_perm`` permutations for its p-values and envelope.

    Layout: ACF and PACF on the top row; the variogram(s) and the
    correlogram on the bottom row (one panel is centred, two or three fill
    the row).
    title : str, optional

    Returns
    -------
    matplotlib Figure. ``fig.variogram`` holds the
    :class:`VariogramResult` (None without ``variogram=True``) and
    ``fig.correlogram`` the :class:`CorrelogramResult` (None without
    ``correlogram=True``).
    """
    import matplotlib.pyplot as plt

    if method is not None and not variogram:
        raise ValueError("method= only applies with variogram=True")
    vg_methods = _variogram_methods(method) if variogram else []
    if variogram and coords is None:
        raise ValueError("variogram=True needs coords=(x, y) or an (n, 2) "
                         "array of spatial coordinates")
    if correlogram and coords is None:
        raise ValueError("correlogram=True needs coords=(x, y) or an (n, 2) "
                         "array of spatial coordinates")
    from ._style import _align_rows

    time = _align_rows(fit, time, "time")
    if isinstance(coords, (tuple, list)) and len(coords) == 2:
        coords = tuple(_align_rows(fit, c, "coords") for c in coords)
    elif coords is not None:
        coords = _align_rows(fit, coords, "coords")
    ar, label = _autocorr_residuals(fit, normalise)
    n_obs = ar.shape[0]
    vg = (residual_variogram(ar, coords, vg_methods,
                             n_perm=n_perm if envelope else 0, seed=seed)
          if variogram else None)
    cg = (residual_correlogram(ar, coords, n_perm=n_perm if envelope else 0,
                               seed=seed)
          if correlogram else None)

    r = ar
    if time is not None:
        t = np.asarray(time).ravel()
        if t.shape[0] != n_obs:
            raise ValueError(f"time has {t.shape[0]} values but the model has "
                             f"{n_obs} observations")
        r = r[np.argsort(t, kind="stable")]
    r = r[np.isfinite(r)]
    nl = nlags if nlags is not None else int(
        min(np.floor(10 * np.log10(r.shape[0])), r.shape[0] - 1))

    # layout: ACF + PACF on the top row; variogram(s) on a second row
    # (2x2 with both models, one centred panel with a single model)
    bottom = vg_methods + (["correlogram"] if correlogram else [])
    kinds = ["acf", "pacf"] + bottom
    if figsize is None:
        figsize = ((12, 6.8) if len(bottom) == 3 else (9, 6.8)) if bottom else (9, 3.4)
    fig = plt.figure(figsize=figsize)
    if len(bottom) == 3:
        gs = fig.add_gridspec(2, 6)
        slots = [gs[0, 0:3], gs[0, 3:6], gs[1, 0:2], gs[1, 2:4], gs[1, 4:6]]
    else:
        gs = fig.add_gridspec(2 if bottom else 1, 4)
        slots = [gs[0, 0:2], gs[0, 2:4]]
        if len(bottom) == 2:
            slots += [gs[1, 0:2], gs[1, 2:4]]
        elif bottom:
            slots += [gs[1, 1:3]]
    axes = [fig.add_subplot(sl) for sl in slots]
    for ax, kind in zip(axes, kinds):
        if kind in ("acf", "pacf"):
            _plot_acf(ax, r, nl, kind == "pacf", POINT)
            ax.set_title(("Partial ACF" if kind == "pacf" else "ACF")
                         + f" of {label.lower()}",
                         fontsize=11)
        elif kind == "correlogram":
            _plot_correlogram(ax, cg, dict(s=22, color=POINT))
            ax.set_box_aspect(1)
        else:
            _plot_variogram(ax, vg, kind, dict(s=22, color=POINT, zorder=2))
            ax.set_box_aspect(1)
        _style(ax)
    fig.suptitle(title if title is not None else _fit_title(fit),
                 fontsize=12, color=INK)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig.tight_layout()
    fig.variogram = vg
    fig.correlogram = cg
    return fig


def flagged_points(fit, all_rows: bool = False, X=None, y=None, weights=None):
    """Table of observations that the diagnostic panels draw attention to.

    Flags, with the usual rules of thumb:

    * ``large_residual``: ``|studentized residual| > 2``. These are not
      outliers; they are observations with unusually large residuals
      relative to their estimated standard deviation (``direction`` says
      whether the observed value is above or below the prediction).
    * ``high_leverage``: leverage > 2 p / n (p = number of mean parameters)
    * ``influential``: Cook's distance > 4 / n

    Returns a pandas DataFrame indexed like the data (DataFrame index for
    formula fits, row numbers from 0 for arrays), sorted by Cook's
    distance. Only flagged rows are kept unless ``all_rows=True``.
    """
    import pandas as pd

    d = model_diagnostics(fit, X, y, weights)
    n = d.leverage.shape[0]
    p = d.n_params
    df = pd.DataFrame({
        "fitted": d.fitted,
        "residual": d.residuals,
        "studentized": d.studentized,
        "leverage": d.leverage,
        "cooks_distance": d.cooks_distance,
    }, index=pd.Index(d.labels, name="observation"))
    df["large_residual"] = np.abs(df["studentized"]) > 2
    df["high_leverage"] = df["leverage"] > 2 * p / n
    df["influential"] = df["cooks_distance"] > 4 / n
    df["direction"] = np.where(df["studentized"] > 2, "above prediction",
                               np.where(df["studentized"] < -2,
                                        "below prediction", ""))
    if not all_rows:
        keep = df[["large_residual", "high_leverage", "influential"]].any(axis=1)
        df = df[keep]
    return df.sort_values("cooks_distance", ascending=False)
