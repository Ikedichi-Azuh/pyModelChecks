"""Parametric simulation from fitted statsmodels models.

Each supported model type has a *simulator*: a function
``f(result, n_sim, rng, **kwargs) -> SimulationOutput``. New model types can be
added with :func:`register_simulator`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ._core import SimulatedResiduals, _as_rng, rotate, scaled_residuals


def _gamma_shape_ml(y, mu, A, df_resid, it_lim=10):
    """ML estimate of the Gamma shape, as ``MASS::gamma.shape()``, which R's
    ``simulate()`` (and so DHARMa) uses for Gamma GLMs."""
    from scipy.special import digamma, polygamma

    y = np.asarray(y, float)
    mu = np.asarray(mu, float)
    A = np.asarray(A, float)
    yy = np.where(y == 0, 1.0, y)
    dev = float(np.sum(2 * A * (-np.log(yy / mu) + (y - mu) / mu)))
    dbar = dev / df_resid
    alpha = (6 + 2 * dbar) / (dbar * (6 + dbar))
    fixed = -y / mu - np.log(mu) + np.log(A) + 1 + np.log(y + (y == 0))
    eps_max = np.finfo(float).eps ** 0.25
    eps, itr = 1.0, 0
    while abs(eps) > eps_max and itr < it_lim:
        itr += 1
        sc = np.sum(A * (fixed + np.log(alpha) - digamma(A * alpha)))
        inf = np.sum(A * (A * polygamma(1, A * alpha) - 1 / alpha))
        eps = sc / inf
        alpha = alpha + eps
    return float(alpha)


@dataclass
class SimulationOutput:
    simulated: np.ndarray  # (n, n_sim)
    observed: np.ndarray  # (n,)
    fitted: np.ndarray  # (n,)
    integer_response: bool
    info: dict


_REGISTRY: List[Tuple[Callable[[object], bool], Callable]] = []


def register_simulator(matcher: Callable[[object], bool], simulator: Callable):
    """Register a simulator for a model type.

    Parameters
    ----------
    matcher : callable
        ``matcher(fitted_result) -> bool``; True if ``simulator`` handles it.
    simulator : callable
        ``simulator(fitted_result, n_sim, rng, **kwargs)`` returning a
        :class:`SimulationOutput`.

    Simulators registered later take precedence over the built-in ones.
    """
    _REGISTRY.insert(0, (matcher, simulator))


def _unwrap(result):
    return getattr(result, "_results", result)


def _cls_name(obj) -> str:
    return type(_unwrap(obj)).__name__


def _model_name(result) -> str:
    return type(result.model).__name__


# ---------------------------------------------------------------------------
# helpers for drawing from distributions
# ---------------------------------------------------------------------------


def _draw_nb(mu, n_param, n_sim, rng):
    """Negative binomial with mean mu and size n_param (var = mu + mu^2/n)."""
    mu = np.asarray(mu, float)[:, None]
    size = np.broadcast_to(np.asarray(n_param, float), mu.shape[:1])[:, None]
    # gamma-Poisson mixture handles non-integer size robustly
    lam = rng.gamma(shape=size, scale=mu / size, size=(mu.shape[0], n_sim))
    return rng.poisson(lam).astype(float)


def _draw_tweedie(mu, phi, power, n_sim, rng):
    """Compound Poisson-gamma Tweedie draws for 1 < power < 2."""
    mu = np.asarray(mu, float)[:, None] * np.ones((1, n_sim))
    phi = np.broadcast_to(np.asarray(phi, float), mu.shape[:1])[:, None]
    lam = mu ** (2 - power) / (phi * (2 - power))
    alpha = (2 - power) / (power - 1)
    gam_scale = phi * (power - 1) * mu ** (power - 1)
    counts = rng.poisson(lam)
    out = np.zeros_like(mu)
    pos = counts > 0
    out[pos] = rng.gamma(shape=alpha * counts[pos], scale=gam_scale[pos])
    return out


# ---------------------------------------------------------------------------
# GLM
# ---------------------------------------------------------------------------


def _is_glm(res) -> bool:
    # GLM and subclasses such as statsmodels' GLMGam (penalized GAM)
    return any(c.__name__ == "GLM" for c in type(res.model).__mro__)


def _simulate_glm(res, n_sim, rng, **kwargs):
    from statsmodels.genmod import families as F

    model = res.model
    fam = model.family
    mu = np.asarray(res.mu, float)
    n = mu.shape[0]
    scale = float(res.scale)
    var_w = np.asarray(getattr(model, "var_weights", np.ones(n)), float)
    if var_w.ndim == 0:
        var_w = np.full(n, float(var_w))
    endog = np.asarray(model.endog, float)
    integer = False
    info = {"family": type(fam).__name__}

    if isinstance(fam, F.Binomial):
        n_trials = np.asarray(getattr(model, "n_trials", np.ones(n)), float)
        if n_trials.ndim == 0:
            n_trials = np.full(n, float(n_trials))
        # proportions with var_weights = number of trials is also common
        if np.all(n_trials == 1) and np.any(var_w != 1) and np.all(
            np.mod(var_w, 1) == 0
        ):
            n_trials = var_w
        trials = n_trials.astype(int)
        sims = rng.binomial(trials[:, None], mu[:, None], size=(n, n_sim))
        observed = np.round(endog * n_trials)
        fitted = mu
        integer = True
        sims = sims.astype(float)
    elif isinstance(fam, F.Poisson):
        sims = rng.poisson(mu[:, None], size=(n, n_sim)).astype(float)
        observed, fitted, integer = endog, mu, True
    elif isinstance(fam, F.NegativeBinomial):
        alpha = float(fam.alpha)
        sims = _draw_nb(mu, 1.0 / alpha, n_sim, rng)
        observed, fitted, integer = endog, mu, True
        info["alpha"] = alpha
    elif isinstance(fam, F.Gaussian):
        sd = np.sqrt(scale / var_w)
        sims = rng.normal(mu[:, None], sd[:, None], size=(n, n_sim))
        observed, fitted = endog, mu
    elif isinstance(fam, F.Gamma):
        # R: shape = MASS::gamma.shape(fit)$alpha * prior weights
        shape = _gamma_shape_ml(endog, mu, var_w, float(res.df_resid)) * var_w
        info["shape"] = float(shape[0] / var_w[0])
        sims = rng.gamma(shape[:, None], (mu / shape)[:, None], size=(n, n_sim))
        observed, fitted = endog, mu
    elif isinstance(fam, F.InverseGaussian):
        lam = var_w / scale
        sims = rng.wald(mu[:, None], lam[:, None], size=(n, n_sim))
        observed, fitted = endog, mu
    elif isinstance(fam, F.Tweedie):
        power = float(fam.var_power)
        if not 1 < power < 2:
            raise NotImplementedError(
                "Tweedie simulation is implemented for 1 < var_power < 2"
            )
        sims = _draw_tweedie(mu, scale / var_w, power, n_sim, rng)
        observed, fitted = endog, mu
    else:
        raise NotImplementedError(
            f"GLM family {type(fam).__name__} is not supported. Simulate the "
            "response yourself and use create_simulated_residuals()."
        )
    if getattr(model, "freq_weights", None) is not None and np.any(
        np.asarray(model.freq_weights) != 1
    ):
        info["warning"] = (
            "freq_weights are ignored: each row is treated as one observation"
        )
    return SimulationOutput(sims, observed, fitted, integer, info)


# ---------------------------------------------------------------------------
# OLS / WLS / GLS (linear models)
# ---------------------------------------------------------------------------


def _is_linear(res) -> bool:
    return _model_name(res) in {"OLS", "WLS"}


def _simulate_linear(res, n_sim, rng, **kwargs):
    model = res.model
    fitted = np.asarray(res.fittedvalues, float)
    n = fitted.shape[0]
    w = np.asarray(getattr(model, "weights", 1.0), float)
    w = np.broadcast_to(w, (n,))
    sd = np.sqrt(float(res.scale) / w)
    sims = rng.normal(fitted[:, None], sd[:, None], size=(n, n_sim))
    return SimulationOutput(
        sims, np.asarray(model.endog, float), fitted, False,
        {"family": "Gaussian"},
    )


# ---------------------------------------------------------------------------
# GLS / GLSAR (linear models with correlated errors)
# ---------------------------------------------------------------------------


def _is_gls(res) -> bool:
    return (_model_name(res) in {"GLS", "GLSAR"}
            and type(res.model).__module__.startswith("statsmodels"))


def _gls_covariance(res) -> np.ndarray:
    """Fitted error covariance (n x n) of a GLS or GLSAR fit."""
    model = res.model
    n = int(np.asarray(model.endog).shape[0])
    scale = float(res.scale)
    if _model_name(res) == "GLSAR":
        from scipy.linalg import toeplitz
        from statsmodels.tsa.arima_process import arma_acovf

        rho = np.atleast_1d(np.asarray(model.rho, float))
        acov = arma_acovf(np.r_[1.0, -rho], np.array([1.0]), nobs=n, sigma2=1.0)
        return scale * toeplitz(acov)
    sigma = getattr(model, "sigma", None)
    if sigma is None:
        return scale * np.eye(n)
    sigma = np.asarray(sigma, float)
    if sigma.ndim == 0:
        return scale * sigma * np.eye(n)
    if sigma.ndim == 1:
        return scale * np.diag(sigma)
    return scale * sigma


def _simulate_gls(res, n_sim, rng, **kwargs):
    """Simulate from GLS / GLSAR with the fitted error covariance.

    For GLS the covariance is ``scale * sigma``; for GLSAR it is the
    stationary AR(p) covariance implied by the fitted ``rho`` and the
    innovation variance ``scale``.
    """
    model = res.model
    X = np.asarray(model.exog, float)
    mean = X @ np.asarray(res.params, float)
    cov = _gls_covariance(res)
    L = np.linalg.cholesky(cov)
    sims = mean[:, None] + L @ rng.standard_normal((mean.shape[0], n_sim))
    return SimulationOutput(
        sims, np.asarray(model.endog, float), mean, False,
        {"family": "Gaussian", "covariance": cov},
    )


# ---------------------------------------------------------------------------
# python-gls (GLS with nlme-style correlation and variance structures)
# ---------------------------------------------------------------------------


def _is_python_gls(res) -> bool:
    return type(res).__module__.startswith("python_gls") and hasattr(res, "sigma2")


def _python_gls_covariance(res) -> np.ndarray:
    """Fitted error covariance sigma2 * W R W (block diagonal by group) of a
    python-gls fit, as nlme::gls: R the correlation matrix, W the variance
    weights."""
    model = res.model
    _, _, idx_groups = model._split_by_groups()
    sizes = [len(i) for i in idx_groups]
    corr = model._get_corr_matrices(sizes)
    weights = model._get_var_weights(idx_groups)
    n = sum(sizes)
    cov = np.zeros((n, n))
    for idx, R, w in zip(idx_groups, corr, weights):
        w = np.asarray(w, float)
        cov[np.ix_(idx, idx)] = float(res.sigma2) * (w[:, None] * np.asarray(R, float) * w[None, :])
    return cov


def _simulate_python_gls(res, n_sim, rng, **kwargs):
    """Simulate from a python-gls ``GLS`` fit with its fitted error covariance
    (correlation structure, variance function and sigma2)."""
    model = res.model
    X = np.asarray(model._X, float)
    y = np.asarray(model._y, float)
    mean = X @ np.asarray(res.params, float)
    cov = _python_gls_covariance(res)
    L = np.linalg.cholesky(cov)
    sims = mean[:, None] + L @ rng.standard_normal((mean.shape[0], n_sim))
    return SimulationOutput(sims, y, mean, False,
                            {"family": "Gaussian", "covariance": cov})


# ---------------------------------------------------------------------------
# Beta regression (statsmodels.othermod.betareg.BetaModel)
# ---------------------------------------------------------------------------


def _is_beta(res) -> bool:
    return _model_name(res) == "BetaModel"


def _simulate_beta(res, n_sim, rng, **kwargs):
    """Simulate from a beta regression: y ~ Beta(mu * phi, (1 - mu) * phi).

    ``mu`` and the precision ``phi`` come from the fitted mean and precision
    submodels (the precision may depend on covariates via
    ``exog_precision``).
    """
    mu = np.asarray(res.predict(which="mean"), float)
    phi = np.asarray(res.predict(which="precision"), float)
    phi = np.broadcast_to(phi, mu.shape)
    n = mu.shape[0]
    sims = rng.beta((mu * phi)[:, None], ((1 - mu) * phi)[:, None], (n, n_sim))
    return SimulationOutput(
        sims, np.asarray(res.model.endog, float), mu, False,
        {"family": "Beta"},
    )


# ---------------------------------------------------------------------------
# statsmodels.discrete count / binary models
# ---------------------------------------------------------------------------

_DISCRETE = {
    "Poisson", "NegativeBinomial", "NegativeBinomialP", "Logit", "Probit",
    "ZeroInflatedPoisson", "ZeroInflatedNegativeBinomialP",
    "GeneralizedPoisson",
}


def _is_discrete(res) -> bool:
    return _model_name(res) in _DISCRETE


def _simulate_discrete(res, n_sim, rng, **kwargs):
    model = res.model
    name = _model_name(res)
    endog = np.asarray(model.endog, float)
    n = endog.shape[0]
    info = {"family": name}
    if name in {"Logit", "Probit"}:
        p = np.asarray(res.predict(), float)
        sims = (rng.uniform(size=(n, n_sim)) < p[:, None]).astype(float)
        return SimulationOutput(sims, endog, p, True, info)
    if name == "Poisson":
        mu = np.asarray(res.predict(), float)
        sims = rng.poisson(mu[:, None], size=(n, n_sim)).astype(float)
        return SimulationOutput(sims, endog, mu, True, info)
    if name in {"NegativeBinomial", "NegativeBinomialP"}:
        mu = np.asarray(res.predict(), float)
        alpha = float(np.asarray(res.params)[-1])
        if name == "NegativeBinomial":
            method = model.loglike_method
            power = {"nb2": 2.0, "nb1": 1.0, "geometric": None}[method]
            if power is None:
                size = np.ones(n)
            else:
                size = mu ** (2 - power) / alpha
        else:
            size = mu ** (2 - float(model.parameterization)) / alpha
        sims = _draw_nb(mu, size, n_sim, rng)
        info["alpha"] = alpha
        return SimulationOutput(sims, endog, mu, True, info)
    if name in {"ZeroInflatedPoisson", "ZeroInflatedNegativeBinomialP"}:
        mu_main = np.asarray(res.predict(which="mean-main"), float)
        p_main = np.asarray(res.predict(which="prob-main"), float)
        mean = np.asarray(res.predict(which="mean"), float)
        if name == "ZeroInflatedPoisson":
            counts = rng.poisson(mu_main[:, None], size=(n, n_sim)).astype(float)
        else:
            alpha = float(np.asarray(res.params)[-1])
            power = float(model.model_main.parameterization)
            counts = _draw_nb(mu_main, mu_main ** (2 - power) / alpha, n_sim, rng)
        keep = rng.uniform(size=(n, n_sim)) < p_main[:, None]
        return SimulationOutput(counts * keep, endog, mean, True, info)
    raise NotImplementedError(f"{name} simulation is not implemented")


# ---------------------------------------------------------------------------
# Linear mixed models (statsmodels MixedLM)
# ---------------------------------------------------------------------------


def _is_mixedlm(res) -> bool:
    return _model_name(res) == "MixedLM"


def _simulate_mixedlm(res, n_sim, rng, conditional: bool = True, **kwargs):
    """Simulate from a fitted MixedLM.

    ``conditional=True`` (default, as DHARMa >= 0.5.0) keeps the predicted
    random effects (BLUPs) fixed and only re-draws the residual error.
    ``conditional=False`` re-draws all random effects, i.e. the simulations
    are unconditional on the fitted group effects (DHARMa's
    ``simulateREs = "unconditional"``).
    """
    model = res.model
    endog = np.asarray(model.endog, float)
    n = endog.shape[0]
    scale = float(res.scale)
    fitted = np.asarray(res.fittedvalues, float)  # includes BLUPs
    if conditional:
        mean = fitted[:, None] * np.ones((1, n_sim))
    else:
        mean = (np.asarray(model.exog, float) @ np.asarray(res.fe_params))[
            :, None
        ] * np.ones((1, n_sim))
        cov_re = np.asarray(res.cov_re, float)
        k_re = cov_re.shape[0]
        vcomp = np.asarray(getattr(res, "vcomp", []), float)
        exog_re = (
            np.asarray(model.exog_re, float) if model.k_re > 0 else None
        )
        for lab in model.group_labels:
            idx = model.row_indices[lab]
            if k_re > 0 and exog_re is not None:
                b = rng.multivariate_normal(
                    np.zeros(k_re), cov_re, size=n_sim, method="eigh"
                )  # (n_sim, k_re)
                mean[idx] += exog_re[idx] @ b.T
            if model.k_vc > 0:
                gi = model.group_labels.index(lab)
                for j, mats in enumerate(model.exog_vc.mats):
                    Z = np.asarray(mats[gi], float)
                    b = rng.normal(
                        0.0, np.sqrt(vcomp[j]), size=(Z.shape[1], n_sim)
                    )
                    mean[idx] += Z @ b
    sims = mean + rng.normal(0.0, np.sqrt(scale), size=(n, n_sim))
    if not conditional:
        # Plot unconditional residuals against fixed-effect predictions: the
        # conditional fit contains the BLUPs, which correlate with the
        # residuals by construction and would create a spurious trend.
        fitted = np.asarray(model.exog, float) @ np.asarray(res.fe_params)
    info = {"family": "Gaussian", "conditional": conditional}
    return SimulationOutput(sims, endog, fitted, False, info)


# ---------------------------------------------------------------------------
# Bayesian mixed GLMs (statsmodels BinomialBayesMixedGLM / PoissonBayesMixedGLM)
# ---------------------------------------------------------------------------


def _is_bayes_mixed(res) -> bool:
    return _model_name(res) in {"BinomialBayesMixedGLM", "PoissonBayesMixedGLM"}


def _simulate_bayes_mixed(res, n_sim, rng, conditional: bool = True, **kwargs):
    """Simulate from a variational/Laplace BayesMixedGLM fit.

    Uses posterior means of the fixed effects and variance parameters.
    Conditional on the fitted random effects by default, as DHARMa >= 0.5.0;
    ``conditional=False`` re-draws them.
    """
    model = res.model
    endog = np.asarray(model.endog, float)
    n = endog.shape[0]
    X = np.asarray(model.exog, float)
    Z = model.exog_vc
    Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z, float)
    fe = np.asarray(res.fe_mean, float)
    lin_fixed = X @ fe
    if conditional:
        lin = (lin_fixed + Z @ np.asarray(res.vc_mean, float))[:, None] * np.ones(
            (1, n_sim)
        )
    else:
        sd = np.exp(np.asarray(res.vcp_mean, float))[np.asarray(model.ident)]
        b = rng.normal(0.0, sd[:, None], size=(Z.shape[1], n_sim))
        lin = lin_fixed[:, None] + Z @ b
    mu = model.family.link.inverse(lin)
    if conditional:
        fitted = model.family.link.inverse(lin_fixed + Z @ np.asarray(res.vc_mean))
    else:  # see note in _simulate_mixedlm
        fitted = model.family.link.inverse(lin_fixed)
    if _model_name(res) == "BinomialBayesMixedGLM":
        sims = (rng.uniform(size=(n, n_sim)) < mu).astype(float)
    else:
        sims = rng.poisson(mu).astype(float)
    return SimulationOutput(
        sims, endog, np.asarray(fitted, float), True,
        {"family": _model_name(res), "conditional": conditional},
    )


# ---------------------------------------------------------------------------
# pyGAM (LinearGAM, PoissonGAM, LogisticGAM, GammaGAM, InvGaussGAM, GAM)
# ---------------------------------------------------------------------------


def _is_pygam(res) -> bool:
    return type(res).__module__.split(".")[0] == "pygam"


def _simulate_pygam(res, n_sim, rng, X=None, y=None, weights=None, **kwargs):
    """Simulate from a fitted pyGAM model.

    pyGAM models do not store their data, so pass the data used for fitting:
    ``simulate_residuals(gam, X=X, y=y)`` (and ``weights=`` if used).
    """
    if X is None or y is None:
        raise ValueError(
            "pyGAM models do not keep their data: call "
            "simulate_residuals(gam, X=X, y=y) with the fitting data"
        )
    if not getattr(res, "_is_fitted", True):
        raise ValueError("the pyGAM model is not fitted")
    y = np.asarray(y, float).ravel()
    mu = np.asarray(res.predict_mu(X), float).ravel()
    n = mu.shape[0]
    w = np.ones(n) if weights is None else np.asarray(weights, float).ravel()
    dist = res.distribution
    dname = type(dist).__name__
    scale = float(dist.scale) if dist.scale is not None else 1.0
    integer = False
    observed = y
    if dname == "NormalDist":
        # pyGAM's NormalDist.scale is the residual standard deviation
        sims = rng.normal(mu[:, None], (scale / np.sqrt(w))[:, None], (n, n_sim))
    elif dname == "PoissonDist":
        sims = rng.poisson(mu[:, None], (n, n_sim)).astype(float)
        integer = True
    elif dname == "BinomialDist":
        levels = np.broadcast_to(np.asarray(dist.levels, float), (n,))
        p = np.clip(mu / levels, 0.0, 1.0)
        sims = rng.binomial(levels.astype(int)[:, None], p[:, None],
                            (n, n_sim)).astype(float)
        integer = True
    elif dname == "GammaDist":
        # ML shape as MASS::gamma.shape() on mgcv's gam, residual df = n - edof
        edof = float(res.statistics_.get("edof", 0.0))
        shape = _gamma_shape_ml(y, mu, w, max(n - edof, 1.0)) * w
        sims = rng.gamma(shape[:, None], (mu / shape)[:, None], (n, n_sim))
    elif dname == "InvGaussDist":
        # Dispersion phi (Var = phi * mu^3) -> Wald shape lambda = 1 / phi.
        # pyGAM's own scale estimate for this family is unreliable, so use
        # the Pearson estimate unless the user fixed the scale.
        if not getattr(dist, "_known_scale", False):
            edof = float(res.statistics_.get("edof", 0.0))
            scale = float(np.sum(w * (y - mu) ** 2 / mu**3) / max(n - edof, 1.0))
        sims = rng.wald(mu[:, None], (w / scale)[:, None], (n, n_sim))
    else:
        raise NotImplementedError(f"pyGAM distribution {dname} not supported")
    return SimulationOutput(sims, observed, mu, integer, {"family": dname})


# built-ins: order does not matter, matchers are disjoint
for _m, _s in [
    (_is_glm, _simulate_glm),
    (_is_linear, _simulate_linear),
    (_is_gls, _simulate_gls),
    (_is_python_gls, _simulate_python_gls),
    (_is_beta, _simulate_beta),
    (_is_pygam, _simulate_pygam),
    (_is_discrete, _simulate_discrete),
    (_is_mixedlm, _simulate_mixedlm),
    (_is_bayes_mixed, _simulate_bayes_mixed),
]:
    _REGISTRY.append((_m, _s))


def _find_simulator(result):
    for matcher, sim in _REGISTRY:
        try:
            ok = matcher(result)
        except Exception:
            ok = False
        if ok:
            return sim
    raise NotImplementedError(
        f"No simulator registered for {_cls_name(result)} "
        f"(model {type(getattr(result, 'model', None)).__name__}). "
        "Supported: statsmodels GLM, GLMGam, OLS/WLS, GLS, GLSAR, BetaModel, "
        "python-gls GLS, "
        "Poisson, "
        "NegativeBinomial(P), Logit, Probit, ZeroInflatedPoisson/"
        "NegativeBinomialP, MixedLM, Binomial/PoissonBayesMixedGLM, and pyGAM "
        "models. For other models, simulate the "
        "response yourself and call create_simulated_residuals(), or register_simulator()."
    )


def simulate_residuals(
    fitted_model,
    n_sim: int = 250,
    seed=None,
    integer_response: Optional[bool] = None,
    plot: bool = False,
    rotation="auto",
    **kwargs,
) -> SimulatedResiduals:
    """Simulate from a fitted model and compute scaled (quantile) residuals.

    Parameters
    ----------
    fitted_model : fitted statsmodels results object
    n_sim : int
        Number of simulations. 250 is a good default; use more (e.g. 1000)
        for small data sets or when looking at outliers.
    seed : int or numpy Generator, optional
        For reproducibility.
    integer_response : bool, optional
        Override the automatic choice of randomized PIT for discrete data.
    plot : bool
        If True, draw the main diagnostic plot.
    rotation : "auto", None, "model", "empirical" or array (n, n)
        Decorrelate residuals of models with correlated errors before
        computing them (see :func:`create_simulated_residuals`). ``"auto"`` (default) uses
        the fitted error covariance for GLS / GLSAR and no rotation for
        other models. ``"model"`` uses the fitted covariance (GLS / GLSAR
        only), ``"empirical"`` estimates it from the simulations, an array
        is used as the covariance matrix, and None turns rotation off.
    **kwargs
        Passed to the simulator, e.g. ``conditional=True`` for mixed models,
        or ``X=..., y=...`` for pyGAM models.

    Returns
    -------
    SimulatedResiduals
    """
    if n_sim < 2:
        raise ValueError("n_sim must be at least 2")
    rng = _as_rng(seed)
    sim = _find_simulator(fitted_model)
    out: SimulationOutput = sim(fitted_model, n_sim, rng, **kwargs)
    integer = out.integer_response if integer_response is None else integer_response
    model_cov = out.info.pop("covariance", None)
    if isinstance(rotation, str) and rotation == "auto":
        rotation = "model" if model_cov is not None else None
    if isinstance(rotation, str) and rotation == "model":
        if model_cov is None:
            raise ValueError(
                "rotation='model' needs a model with a fitted error "
                "covariance (GLS, GLSAR); use 'empirical' or a matrix"
            )
        rotation = model_cov
    observed, simulated = np.asarray(out.observed, float), out.simulated
    if rotation is not None:
        observed, simulated = rotate(observed, simulated, rotation)
        out.info["rotation"] = True
    res = scaled_residuals(observed, simulated, integer, rng)
    result = SimulatedResiduals(
        scaled_residuals=res,
        simulated_response=simulated,
        observed_response=observed,
        fitted_predicted_response=np.asarray(out.fitted, float),
        integer_response=integer,
        n_sim=n_sim,
        model=fitted_model,
        method="PIT",
        seed=seed,
        info=out.info,
    )
    if "warning" in out.info:
        import warnings

        warnings.warn(out.info["warning"], stacklevel=2)
    if plot:
        result.plot()
    return result
