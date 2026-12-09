"""Formal tests of model assumptions, as in R's lmtest, and numerical checks."""

from __future__ import annotations

import warnings

import numpy as np
from scipy import stats

_LINEAR = {"OLS", "WLS", "GLS", "GLSAR"}


# ---------------------------------------------------------------------------
# Durbin-Watson with the exact (Imhof) p-value, as lmtest::dwtest
# ---------------------------------------------------------------------------
def _imhof_cdf0(lam: np.ndarray) -> float:
    """P(sum_j lam_j * z_j^2 < 0) for independent standard normal z (Imhof 1961)."""
    from scipy.integrate import quad

    lam = lam[np.abs(lam) > 1e-12]

    def integrand(u):
        theta = 0.5 * np.sum(np.arctan(lam * u))
        rho = np.prod((1.0 + (lam * u) ** 2) ** 0.25)
        return np.sin(theta) / (u * rho)

    val, _ = quad(integrand, 0, np.inf, limit=500, epsabs=1e-10, epsrel=1e-8)
    return float(0.5 - val / np.pi)


def durbin_watson_test(resid, X, alternative: str = "greater", exact=None):
    """Durbin-Watson test of regression residuals, following ``lmtest::dwtest``.

    How the p-value is computed. Under the null hypothesis of independent
    normal errors, DW = e'Ae / e'e is a ratio of quadratic forms whose
    distribution depends on the design matrix X (not only on n and the
    number of regressors, which is why the classical tables only give
    bounds). It equals the distribution of sum_j (lambda_j - d) z_j^2 < 0,
    where lambda_j are the non-zero eigenvalues of M A, M = I - X(X'X)^-1 X',
    A the first-difference matrix and z_j independent standard normals.

    * ``exact=True`` (the default for n < 100, as in R): this probability
      is computed for the actual X by numerical integration of the
      characteristic function (Imhof 1961). The result is exact for the
      model up to the accuracy of the numerical integration (about 1e-8 in
      absolute terms). lmtest uses Farebrother's algorithm for the same
      quantity; the two agree to about 1e-6.
    * ``exact=False`` (the default for n >= 100): a normal approximation
      using the exact mean and variance of DW for this X.

    The test is valid for linear models with normal errors and fixed
    regressors (no lagged response among the predictors).
    ``alternative="greater"`` (the default, as in R) tests for positive
    autocorrelation, ``"less"`` for negative, ``"two-sided"`` for either.

    Returns (DW, p-value).
    """
    e = np.asarray(resid, float)
    X = np.asarray(X, float)
    n, k = X.shape
    dw = float(np.sum(np.diff(e) ** 2) / np.sum(e**2))
    A = np.diag(np.r_[1.0, np.full(n - 2, 2.0), 1.0])
    idx = np.arange(n - 1)
    A[idx, idx + 1] = A[idx + 1, idx] = -1.0
    Q1 = np.linalg.pinv(X.T @ X)
    if exact is None:
        exact = n < 100
    pval = None
    if exact:
        M = np.eye(n) - X @ Q1 @ X.T
        ev = np.sort(np.real(np.linalg.eigvals(M @ A)))[::-1][: n - k]
        ev = ev[ev > np.sqrt(np.finfo(float).eps)]
        p_low = _imhof_cdf0(ev - dw)          # P(DW < dw)
        pval = {"two-sided": 2 * min(p_low, 1 - p_low), "less": 1 - p_low,
                "greater": p_low}[alternative]
        if not (0 <= pval <= 1):
            pval = None
    if pval is None:
        AX = A @ X
        XAXQ = X.T @ AX @ Q1
        P = 2 * (n - 1) - np.trace(XAXQ)
        Qv = 2 * (3 * n - 4) - 2 * np.trace(AX.T @ AX @ Q1) + np.trace(XAXQ @ XAXQ)
        dmean = P / (n - k)
        dvar = 2.0 / ((n - k) * (n - k + 2)) * (Qv - P * dmean)
        sd = np.sqrt(dvar)
        pval = {"two-sided": 2 * stats.norm.sf(abs(dw - dmean), scale=sd),
                "less": stats.norm.sf(dw, loc=dmean, scale=sd),
                "greater": stats.norm.cdf(dw, loc=dmean, scale=sd)}[alternative]
    return dw, float(min(max(pval, 0.0), 1.0))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _ols(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta, X @ beta


def _r2_lm(target, Z):
    """n * R^2 of the regression of target on Z (Z includes a constant)."""
    res, _ = _ols(target, Z)
    tss = np.sum((target - target.mean()) ** 2)
    return target.shape[0] * (1 - np.sum(res**2) / tss)


def _whitened(fit):
    """y and X on the scale where the model is ordinary least squares:
    weighted by sqrt(w) for WLS, whitened by the fitted covariance for
    GLS/GLSAR (so the residuals are the normalized residuals)."""
    model = fit.model
    if type(model).__name__ in {"GLS", "GLSAR"}:
        # R-style whitening with the lower Cholesky factor L of the fitted
        # covariance (S = L L'): L^-1 e are the normalized residuals of
        # nlme::gls, in the original time order
        from scipy.linalg import solve_triangular

        from ._gls import _gls_covariance

        L = np.linalg.cholesky(_gls_covariance(fit) / float(fit.scale))
        y = np.asarray(model.endog, float)
        X = np.asarray(model.exog, float)
        return (solve_triangular(L, y, lower=True),
                solve_triangular(L, X, lower=True))
    y = np.asarray(model.endog, float)
    X = np.asarray(model.exog, float)
    w = np.broadcast_to(np.asarray(getattr(model, "weights", 1.0), float), y.shape)
    sw = np.sqrt(w)
    return y * sw, X * sw[:, None]


def _const_col(X):
    return [j for j in range(X.shape[1]) if np.ptp(X[:, j]) == 0 and X[0, j] != 0]


def _with_const(Z):
    if _const_col(Z):
        return Z
    return np.column_stack([np.ones(Z.shape[0]), Z])


def _glm_residuals(fit):
    """Deviance residuals, also for discrete models (e.g. NegativeBinomial),
    which statsmodels does not provide them for."""
    from .model_plot import model_diagnostics

    try:
        d = model_diagnostics(fit)
        if d.resid_label.startswith("Deviance"):
            return np.asarray(d.residuals, float)
    except Exception:
        pass
    r = getattr(fit, "resid_deviance", None)
    if r is None:
        r = getattr(fit, "resid_dev", None)
    if r is None:
        r = fit.resid_pearson
    return np.asarray(r, float)


# ---------------------------------------------------------------------------
# public
# ---------------------------------------------------------------------------
def model_tests(fit, time=None, order_by=None, lags: int | None = None,
                alpha: float = 0.05):
    """Formal tests of the usual regression assumptions, in one table.

    For linear models (OLS, WLS) the tests follow R's ``lmtest`` defaults:

    ========================  ================================  ====================
    Test                      Checks                            R equivalent
    ========================  ================================  ====================
    Breusch-Pagan             non-constant variance             ``bptest(fit)``
    White                     non-constant variance (with       ``bptest(fit, ~ x*z
                              squares and cross products)       + I(x^2) + ...)``
    Goldfeld-Quandt           variance rises along ``order_by`` ``gqtest(fit)``
    RESET                     wrong functional form             ``resettest(fit)``
    Shapiro-Wilk              normal residuals                  ``shapiro.test()``
    Durbin-Watson             lag-1 autocorrelation             ``dwtest(fit)``
    Breusch-Godfrey           autocorrelation up to ``lags``    ``bgtest(fit, order)``
    Ljung-Box                 autocorrelation up to ``lags``    ``Box.test(type =
                                                                "Ljung-Box")``
    Runs                      non-random order of the residual  ``tseries::
                              signs                             runs.test()``
    ========================  ================================  ====================

    Which tests are run depends on the model, because the tests check the
    assumptions *of that model*:

    * Linear models assume normal errors with constant variance, so all the
      tests above apply: for OLS to the residuals, for WLS to the weighted
      residuals sqrt(w) * e, and for GLS/GLSAR to the normalized residuals
      (whitened with the fitted covariance, as R's
      ``resid(fit, type = "normalized")``). For GLS/GLSAR the tests therefore
      check whether the fitted correlation structure left anything
      unexplained. The observations must already be in time order in the
      data, as the fitted correlation structure assumes; ``time`` is not used.
    * GLMs and the discrete models (Poisson, logistic, ...) do not assume
      either: the variance is meant to change with the mean, and the
      residuals are not meant to be normal. Breusch-Pagan, White,
      Goldfeld-Quandt and Shapiro-Wilk would therefore flag a correctly
      specified GLM, and RESET, Durbin-Watson and Breusch-Godfrey are
      derived for least squares. For these models only the tests that make
      no distributional assumption about the residuals are run: Ljung-Box
      and the runs test, on the deviance residuals. Check the variance
      assumption of a GLM with :func:`model_plot` (scale-location panel) or
      simulation-based residuals instead.

    All models also get a **runs test** (Wald-Wolfowitz) of the signs of the
    residuals in ``time`` order: too few runs (long stretches of positive or
    negative residuals) point to positive autocorrelation or a missed trend,
    too many to alternation. It assumes that, under the null hypothesis,
    the signs are in random order; it uses the normal approximation for the
    number of runs (as ``tseries::runs.test``), which needs roughly 10 or
    more residuals of each sign, and ignores residuals exactly 0. It only
    uses the signs, so it is robust but less powerful than Durbin-Watson or
    Ljung-Box when those apply.

    Parameters
    ----------
    fit : fitted statsmodels model.
    time : array-like, optional
        Order of the observations for the autocorrelation tests (default:
        data order), like ``order.by`` in lmtest.
    order_by : array-like, optional
        Variable to sort by for Goldfeld-Quandt (default: data order, as R).
    lags : int, optional
        Lags for Breusch-Godfrey and Ljung-Box. Default 1 for
        Breusch-Godfrey (as R) and ``min(10, n // 5)`` for Ljung-Box.
    alpha : float
        Level for the ``significant`` column.

    Returns
    -------
    pandas.DataFrame indexed by test, with columns ``checks``, ``statistic``,
    ``df``, ``p_value`` and ``significant``. Numerical problems found by
    :func:`numerical_checks` are raised as warnings.
    """
    import pandas as pd

    model = fit.model
    name = type(model).__name__
    rows = []
    nc_tab = numerical_checks(fit)
    for msg in nc_tab.loc[~nc_tab["ok"].astype(bool), "detail"]:
        warnings.warn(msg, stacklevel=2)

    from ._style import _align_rows

    time = _align_rows(fit, time, "time")
    order_by = _align_rows(fit, order_by, "order_by")
    order = None if time is None else np.argsort(np.asarray(time), kind="stable")
    if name in {"GLS", "GLSAR"}:
        order = None   # whitening already follows the data order the covariance assumes

    if name in _LINEAR:
        y, X = _whitened(fit)
        n, k = X.shape
        e, yhat = _ols(y, X)
        if not _const_col(np.asarray(model.exog, float)):
            warnings.warn("the model has no intercept; Breusch-Pagan, White and "
                          "RESET assume one", stacklevel=2)
        Z = _with_const(X)
        nc = [j for j in range(Z.shape[1]) if j not in _const_col(Z)]

        # Breusch-Pagan, studentized (Koenker), as lmtest::bptest's default
        bp = _r2_lm(e**2, Z)
        df_bp = len(nc)
        rows.append(("Breusch-Pagan", "non-constant variance", bp, df_bp,
                     stats.chi2.sf(bp, df_bp)))

        # White: squares and cross products of the regressors
        cols = [Z[:, j] for j in nc]
        extra = [cols[i] * cols[j] for i in range(len(cols)) for j in range(i, len(cols))]
        W = np.column_stack([np.ones(n)] + cols + extra)
        _, keep = np.unique(np.round(W, 12), axis=1, return_index=True)
        W = W[:, np.sort(keep)]
        W = W[:, [j for j in range(W.shape[1]) if j == 0 or np.ptp(W[:, j]) > 0]]
        rank = np.linalg.matrix_rank(W)
        wh = _r2_lm(e**2, W)
        rows.append(("White", "non-constant variance (squares, cross products)",
                     wh, rank - 1, stats.chi2.sf(wh, rank - 1)))

        # Goldfeld-Quandt: split in half (after sorting), F of the two RSS
        o = np.arange(n) if order_by is None else np.argsort(np.asarray(order_by),
                                                             kind="stable")
        half = n // 2
        i1, i2 = o[:half], o[n - (n - half):]
        r1, _ = _ols(y[i1], X[i1])
        r2, _ = _ols(y[i2], X[i2])
        d1, d2 = len(i1) - k, len(i2) - k
        gq = (np.sum(r2**2) / d2) / (np.sum(r1**2) / d1)
        rows.append(("Goldfeld-Quandt", "variance increases (2nd half vs 1st)",
                     gq, f"{d2}, {d1}", stats.f.sf(gq, d2, d1)))

        # RESET: add fitted^2 and fitted^3
        Xr = np.column_stack([X, yhat**2, yhat**3])
        er, _ = _ols(y, Xr)
        rss0, rss1 = np.sum(e**2), np.sum(er**2)
        df2 = n - np.linalg.matrix_rank(Xr)
        reset = ((rss0 - rss1) / 2) / (rss1 / df2)
        rows.append(("RESET", "wrong functional form (fitted^2, fitted^3)",
                     reset, f"2, {df2}", stats.f.sf(reset, 2, df2)))

        # Shapiro-Wilk on the residuals (up to 5000, as R)
        if 3 <= n <= 5000:
            sw, p_sw = stats.shapiro(e)
            rows.append(("Shapiro-Wilk", "normal residuals", sw, np.nan, p_sw))

        # autocorrelation tests, in time order
        eo, Xo = (e, X) if order is None else (e[order], X[order])
        dw, p_dw = durbin_watson_test(eo, Xo)
        how = "p for this design, Imhof" if n < 100 else "p by normal approximation"
        rows.append(("Durbin-Watson", f"positive lag-1 autocorrelation; {how}", dw,
                     np.nan, p_dw))
        bg_lags = 1 if lags is None else int(lags)
        lagged = np.column_stack([np.r_[np.zeros(j), eo[:-j]]
                                  for j in range(1, bg_lags + 1)])
        _, fit_bg = _ols(eo, np.column_stack([Xo, lagged]))
        bg = n * np.sum(fit_bg**2) / np.sum(eo**2)          # as lmtest::bgtest
        rows.append(("Breusch-Godfrey", f"autocorrelation up to lag {bg_lags}",
                     bg, bg_lags, stats.chi2.sf(bg, bg_lags)))
        resid_lb = eo
    else:
        r = _glm_residuals(fit)
        resid_lb = r if order is None else r[order]

    n = resid_lb.shape[0]
    lb_lags = int(lags) if lags is not None else max(1, min(10, n // 5))
    rc = resid_lb - resid_lb.mean()
    acf = np.array([np.sum(rc[j:] * rc[:-j]) for j in range(1, lb_lags + 1)]) / np.sum(rc**2)
    q = n * (n + 2) * np.sum(acf**2 / (n - np.arange(1, lb_lags + 1)))
    rows.append(("Ljung-Box", f"autocorrelation up to lag {lb_lags}", q, lb_lags,
                 stats.chi2.sf(q, lb_lags)))

    z_runs, p_runs, n_runs = runs_test(resid_lb)
    rows.append(("Runs", f"non-random order of residual signs ({n_runs} runs)",
                 z_runs, np.nan, p_runs))

    out = pd.DataFrame(rows, columns=["test", "checks", "statistic", "df", "p_value"])
    out["significant"] = out["p_value"] < alpha
    return out.set_index("test")


def runs_test(resid, alternative: str = "two-sided"):
    """Wald-Wolfowitz runs test of the signs of ``resid`` (in the given order).

    Residuals above 0 and below 0 form two groups; zeros are dropped. With
    n1 and n2 residuals of each sign, the number of runs R has mean
    1 + 2 n1 n2 / n and variance 2 n1 n2 (2 n1 n2 - n) / (n^2 (n - 1)) if
    the signs are in random order; the statistic is the standardized R and
    the p-value from the normal distribution, as ``tseries::runs.test``.
    ``alternative="less"`` tests for too few runs (positive
    autocorrelation, trends), ``"greater"`` for too many.

    Returns (z, p-value, number of runs).
    """
    r = np.asarray(resid, float)
    sgn = np.sign(r[r != 0])
    n1, n2 = int(np.sum(sgn > 0)), int(np.sum(sgn < 0))
    n = n1 + n2
    runs = int(1 + np.sum(sgn[1:] != sgn[:-1])) if n else 0
    if n1 == 0 or n2 == 0:
        return np.nan, np.nan, runs
    m = 1 + 2 * n1 * n2 / n
    v = 2 * n1 * n2 * (2 * n1 * n2 - n) / (n**2 * (n - 1))
    z = (runs - m) / np.sqrt(v)
    p = {"two-sided": 2 * stats.norm.sf(abs(z)), "less": stats.norm.cdf(z),
         "greater": stats.norm.sf(z)}[alternative]
    return float(z), float(p), runs


def numerical_checks(fit):
    """Convergence, rank deficiency and conditioning of the design matrix.

    Returns a pandas.DataFrame with one row per check and columns ``ok``,
    ``value`` and ``detail``:

    * ``converged``: the fitting algorithm reports convergence (GLM IRLS or
      the optimizer of discrete models; linear models always converge).
    * ``full_rank``: the design matrix has full column rank. If not, some
      coefficients are not identified (R would show them as ``NA``).
    * ``condition_number``: of the design matrix with columns scaled to unit
      length (as in Belsley et al. 1980). Above 30 the estimates are
      sensitive to small changes in the data; see :func:`condition_indices`.
    * ``separation`` (binary models): fitted probabilities numerically 0 or 1,
      a sign of complete or quasi-complete separation.
    """
    import pandas as pd

    model = fit.model
    X = np.asarray(model.exog, float)
    rows = []

    conv = True
    detail = "converged"
    mle = getattr(fit, "mle_retvals", None)
    if isinstance(mle, dict) and "converged" in mle:
        conv = bool(mle["converged"])
    hist = getattr(fit, "fit_history", None)
    if isinstance(hist, dict) and "iteration" in hist:
        it = hist["iteration"]
        detail = f"converged in {it} iterations"
    conv = conv and bool(getattr(fit, "converged", True))
    if not conv:
        detail = "the fit did not converge: estimates are unreliable"
    rows.append(("converged", conv, np.nan, detail))

    k = X.shape[1]
    rank = int(np.linalg.matrix_rank(X))
    rows.append(("full_rank", rank == k, rank,
                 f"rank {rank} of {k} columns" if rank == k else
                 f"design matrix has rank {rank} < {k} columns: some coefficients "
                 "are not identified (aliased)"))

    Xs = X / np.linalg.norm(X, axis=0)
    sv = np.linalg.svd(Xs, compute_uv=False)
    cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else np.inf
    rows.append(("condition_number", cond < 30, cond,
                 f"{cond:.1f} (scaled design); below 30 is fine" if cond < 30 else
                 f"condition number {cond:.1f} > 30: strong collinearity, "
                 "estimates are numerically unstable"))

    fam = getattr(model, "family", None)
    binary = type(model).__name__ in {"Logit", "Probit"} or \
        (fam is not None and type(fam).__name__ == "Binomial")
    if binary:
        p = np.asarray(fit.predict(), float)
        eps = 1e-8
        m = int(np.sum((p < eps) | (p > 1 - eps)))
        rows.append(("separation", m == 0, m,
                     "no fitted probabilities at 0 or 1" if m == 0 else
                     f"{m} fitted probabilities are 0 or 1: complete or "
                     "quasi-complete separation, coefficients may be infinite"))

    return pd.DataFrame(rows, columns=["check", "ok", "value", "detail"]).set_index("check")
