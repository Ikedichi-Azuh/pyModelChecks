"""Compare the performance of several fitted models in one table.

:func:`compare_performance` follows ``performance::compare_performance()``
from the R package *performance* (Lüdecke et al., 2021): one row per model,
information criteria with their Akaike weights, R² measures, RMSE, Sigma and
family-specific scores. Models do not need to be of the same kind: metrics a
model does not have are left empty (``NaN``). ``rank=True`` adds a
``Performance_Score`` and sorts the models by it.

Supported models
----------------
* statsmodels linear models (OLS, WLS, GLS),
* statsmodels GLMs (any family),
* statsmodels discrete models (Logit, Probit, MNLogit, Poisson, NegativeBinomial),
* statsmodels ``MixedLM``,
* GAMs: statsmodels ``GLMGam`` and pyGAM models (pass ``X=`` and ``y=``
  for pyGAM). As for mgcv's ``gam`` in R, the degrees of freedom are the
  effective degrees of freedom (+1 for an estimated scale) and ``R2`` is
  mgcv's adjusted R² (``summary(gam)$r.sq``),
* Bayesian models through their pointwise log-likelihood: an ArviZ
  ``InferenceData`` or ``DataTree`` with a ``log_likelihood`` group, an
  xarray object, or an array of shape (draws, observations) or
  (chains, draws, observations). These give ELPD, LOOIC (PSIS-LOO) and WAIC.

Reference
---------
Lüdecke, D., Ben-Shachar, M. S., Patil, I., Waggoner, P. & Makowski, D.
(2021). performance: An R package for assessment, comparison and testing of
statistical models. *Journal of Open Source Software*, 6(60), 3139.
"""

from __future__ import annotations

import inspect
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

__all__ = ["compare_performance", "model_performance", "psis_loo", "waic"]

_ALL_METRICS = (
    "AIC", "AICc", "BIC", "R2", "R2_adj", "ICC", "RMSE", "Sigma", "Log_loss",
    "PCP", "Score", "Accuracy", "AUC", "Dispersion", "ELPD", "LOOIC", "WAIC",
)
_COMMON = ("AIC", "BIC", "R2", "R2_adj", "ICC", "RMSE", "LOOIC", "WAIC")
_CANON = {m.lower(): m for m in _ALL_METRICS}
_CANON.update({"r2_adjusted": "R2_adj", "logloss": "Log_loss", "scores": "Score"})

# Columns where a lower value is better: ranked as 1 - normalized value.
_LOWER_IS_BETTER = ("RMSE", "Sigma", "Log_loss", "Dispersion")
# Columns left out of the ranking, as in R (raw ICs are replaced by their weights).
_NOT_RANKED = ("AIC", "AICc", "BIC", "LOOIC", "WAIC", "ELPD", "ELPD_SE", "LOOIC_SE")


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def model_performance(model, metrics="all", estimator: str = "ML",
                      verbose: bool = True, X=None, y=None, weights=None) -> pd.DataFrame:
    """Performance metrics of one fitted model, as a one-row DataFrame.

    Parameters
    ----------
    model
        A fitted statsmodels result (OLS/WLS/GLS, GLM, Logit, Probit,
        Poisson, NegativeBinomial, MixedLM) or the pointwise log-likelihood
        of a Bayesian model (see the module docstring).
    metrics : "all", "common" or list of str
        Which metrics to compute. Names (case does not matter): ``AIC``,
        ``AICc``, ``BIC``, ``R2``, ``R2_adj``, ``ICC``, ``RMSE``, ``Sigma``,
        ``Log_loss``, ``PCP``, ``Score``, ``Accuracy``, ``AUC``,
        ``Dispersion``, ``ELPD``, ``LOOIC``, ``WAIC``. A metric that does not
        apply to the model is skipped.
    estimator : {"ML", "REML"}
        Likelihood used for the information criteria of mixed models. With
        ``"ML"`` (the default, as in R's ``compare_performance``) a model fit
        by REML is evaluated with the ML log-likelihood at its REML estimates,
        like ``logLik(fit, REML = FALSE)`` in lme4.
    verbose : bool
        Warn when the model is not supported.

    Returns
    -------
    pandas.DataFrame
        One row; the columns depend on the model (see :func:`compare_performance`).
    """
    model = _wrap_pygam(model, X, y, weights)
    out, _ = _performance(model, _parse_metrics(metrics), _parse_estimator(estimator))
    if out is None:
        if verbose:
            warnings.warn(f"Models of class `{type(model).__name__}` are not supported.",
                          stacklevel=2)
        return pd.DataFrame()
    return pd.DataFrame([out])


def compare_performance(*models, names=None, metrics="all", rank: bool = False,
                        estimator: str = "ML", verbose: bool = True,
                        X=None, y=None, weights=None,
                        **named_models) -> pd.DataFrame:
    """Compare several fitted models in one table.

    Python counterpart of R's ``performance::compare_performance()``. The
    models can be of the same kind (several OLS fits) or of different kinds
    (an OLS, a logistic GLM and a mixed model); metrics that a model does not
    have are ``NaN``.

    Parameters
    ----------
    *models
        Fitted models (see :func:`model_performance` for the supported kinds).
        A single dict ``{name: model}`` is also accepted.
    names : list of str, optional
        Names for the models. By default the names of the variables passed in
        are used when they can be found (``compare_performance(lm1, lm2)``
        gives ``lm1`` and ``lm2``), otherwise ``Model 1``, ``Model 2``, ...
    metrics : "all", "common" or list of str
        Which metrics to compute (see :func:`model_performance`).
    rank : bool
        Add a ``Performance_Score`` and sort the models by it, best first.
        Every numeric column without missing values is rescaled to 0-1 (best
        = 1), and the score is the mean of these. Raw AIC, AICc, BIC, WAIC and
        LOOIC are left out; their weights are used instead. RMSE, Sigma and
        Log_loss count lower as better, and Dispersion counts closest to 1 as
        best.
    estimator : {"ML", "REML"}
        Likelihood used for the information criteria of mixed models.
    X, y, weights
        The data pyGAM models were fitted to (pyGAM does not keep it). One
        value is used for every pyGAM model; when the models use different
        data, pass a dict keyed by model name, e.g.
        ``X={"gam1": X1, "gam2": X2}``.
    verbose : bool
        Show alerts (models fit to different data, models of different
        types when ranking, columns dropped from the ranking).
    **named_models
        Models passed by keyword; the keyword becomes the name.

    Returns
    -------
    pandas.DataFrame
        One row per model, with the columns ``Name`` and ``Model`` (the model
        class) followed by the metrics:

        * ``AIC``, ``AICc``, ``BIC`` and their weights ``AIC_wt``,
          ``AICc_wt``, ``BIC_wt``: ``exp(-Δ/2)`` normalized to sum to one,
          where Δ is the difference to the smallest value. The weight is the
          probability that the model is the best of the set.
        * ``R2`` and ``R2_adjusted`` (linear models), ``R2`` (Gaussian GLM),
          ``R2_Tjur`` (logistic), ``R2_Nagelkerke`` (other GLMs),
          ``R2_conditional`` and ``R2_marginal`` (mixed models, Nakagawa),
        * ``RMSE`` (root mean squared response residual), ``Sigma``
          (residual standard deviation),
        * ``ICC`` (mixed models),
        * multinomial (MNLogit, 3+ classes): McFadden ``R2`` and
          ``R2_adjusted``, ``Log_loss``, ``Accuracy`` (most probable class)
          and ``AUC`` (Hand & Till multi-class AUC),
        * binary outcomes: ``Log_loss``, ``Score_log``, ``Score_spherical``,
          ``PCP`` (percentage correctly predicted, Herron), ``Accuracy``
          (share classified correctly at a cut-off of 0.5) and ``AUC``,
        * count outcomes: ``Score_log``, ``Score_spherical`` and
          ``Dispersion`` (Pearson χ² / residual df; about 1 when the
          variance matches the model),
        * Bayesian models: ``ELPD``, ``ELPD_SE``, ``LOOIC``, ``LOOIC_SE``,
          ``LOOIC_wt`` (stacking weights), ``WAIC``, ``WAIC_wt``.

    Examples
    --------
    >>> import statsmodels.formula.api as smf
    >>> lm1 = smf.ols("Sepal_Length ~ Species", data=iris).fit()
    >>> lm2 = smf.ols("Sepal_Length ~ Species + Petal_Length", data=iris).fit()
    >>> compare_performance(lm1, lm2)                # doctest: +SKIP
    >>> compare_performance(lm1, lm2, rank=True)     # doctest: +SKIP
    """
    est = _parse_estimator(estimator)
    mets = _parse_metrics(metrics)
    if len(models) == 1 and isinstance(models[0], dict):
        named_models = {**models[0], **named_models}
        models = ()
    objs = list(models) + list(named_models.values())
    if len(objs) == 0:
        raise ValueError("Pass at least one model.")
    if names is not None:
        names = [str(n) for n in names]
        if len(names) != len(objs):
            raise ValueError("`names` must have one entry per model.")
    else:
        names = _guess_names(models, inspect.currentframe().f_back) + [str(k) for k in named_models]
    if len(set(names)) < len(names):
        raise ValueError(f"Model names must be unique, got {names}.")

    def _pick(v, nm):
        return v.get(nm) if isinstance(v, dict) else v

    objs = [_wrap_pygam(o, _pick(X, nm), _pick(y, nm), _pick(weights, nm))
            for nm, o in zip(names, objs)]
    rows, extras, kept = [], [], []
    unsupported = []
    for nm, obj in zip(names, objs):
        out, extra = _performance(obj, mets, est)
        if out is None:
            unsupported.append(nm)
            continue
        rows.append({"Name": nm, "Model": _model_label(obj), **out})
        extras.append(extra)
        kept.append(obj)
    if unsupported and verbose:
        warnings.warn("Following objects are not supported: " + ", ".join(f"`{u}`" for u in unsupported),
                      stacklevel=2)
    if not rows:
        return pd.DataFrame()

    df = _merge_rows(rows)

    if any(c in df.columns for c in ("AIC", "AICc", "BIC", "WAIC")):
        for ic in ("AIC", "AICc", "BIC", "WAIC"):
            if ic in df.columns:
                df[ic + "_wt"] = _ic_weight(df[ic].to_numpy(float))
    if "LOOIC" in df.columns:
        df["LOOIC_wt"] = _looic_weights(extras)

    if verbose and not _same_response(kept):
        warnings.warn("When comparing models, please note that probably not all models were fit "
                      "from same data.", stacklevel=2)

    if rank:
        df = _rank(df, verbose)

    for ic in ("AIC", "BIC", "AICc", "WAIC", "LOOIC"):  # same moves, same order as R
        if ic in df.columns and ic + "_wt" in df.columns:
            cols = [c for c in df.columns if c != ic + "_wt"]
            i = cols.index(ic)
            df = df[cols[: i + 1] + [ic + "_wt"] + cols[i + 1:]]

    if (verbose and est == "REML" and any(_is_mixed(o) for o in kept)
            and any(c in df.columns for c in ("AIC", "BIC", "AICc"))):
        warnings.warn('Information criteria (like AIC) are based on REML fits (i.e. estimator="REML"). '
                      "Please note that information criteria are probably not directly comparable and "
                      "that it is not recommended comparing models with different fixed effects in "
                      "such cases.", stacklevel=2)
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# argument handling
# --------------------------------------------------------------------------
def _parse_metrics(metrics) -> set:
    if isinstance(metrics, str):
        if metrics.lower() == "all":
            return set(_ALL_METRICS)
        if metrics.lower() == "common":
            return set(_COMMON)
        metrics = [metrics]
    out = set()
    bad = []
    for m in metrics:
        c = _CANON.get(str(m).lower())
        if c is None:
            bad.append(m)
        else:
            out.add(c)
    if bad:
        raise ValueError(f"Unknown metric(s) {bad}. Choose from {list(_ALL_METRICS)}, "
                         "'all' or 'common'.")
    return out


def _parse_estimator(estimator: str) -> str:
    est = str(estimator).upper()
    if est not in ("ML", "REML"):
        raise ValueError("`estimator` must be 'ML' or 'REML'.")
    return est


def _guess_names(models, frame) -> list:
    """Names of the variables holding the models in the caller, like R's deparse."""
    names = []
    try:
        scopes = [frame.f_locals, frame.f_globals] if frame is not None else []
        for i, m in enumerate(models, 1):
            found = None
            for scope in scopes:
                for k, v in list(scope.items()):
                    if v is m and not k.startswith("_"):
                        found = k
                        break
                if found:
                    break
            names.append(found if found and found not in names else f"Model {i}")
    finally:
        del frame
    return names


def _model_label(obj) -> str:
    if hasattr(obj, "gam") and type(obj).__name__ == "_PyGAMFit":
        return type(obj.gam).__name__
    if _loglik_matrix(obj) is not None:
        return type(obj).__name__ if not isinstance(obj, np.ndarray) else "log-likelihood"
    model = getattr(obj, "model", None)
    return type(model).__name__ if model is not None else type(obj).__name__


def _merge_rows(rows) -> pd.DataFrame:
    """Combine rows like R's ``Reduce(merge(all = TRUE))``: shared columns
    first (in the order of the left table), then the left-only columns, then
    the new ones."""
    cols = list(rows[0])
    for r in rows[1:]:
        common = [c for c in cols if c in r]
        left = [c for c in cols if c not in r]
        right = [c for c in r if c not in cols]
        cols = common + left + right
    return pd.DataFrame([{c: r.get(c, np.nan) for c in cols} for r in rows], columns=cols)


# --------------------------------------------------------------------------
# weights, ranking, data check
# --------------------------------------------------------------------------
def _ic_weight(ic: np.ndarray) -> np.ndarray:
    if np.any(np.isnan(ic)):
        return np.full(ic.shape, np.nan)
    f = np.exp(-0.5 * (ic - ic.min()))
    return f / f.sum()


def _looic_weights(extras) -> np.ndarray:
    pts = [e.get("elpd_loo_i") if e else None for e in extras]
    w = np.full(len(pts), np.nan)
    idx = [i for i, p in enumerate(pts) if p is not None]
    if len(idx) == 1:
        w[idx[0]] = 1.0
    elif len(idx) > 1:
        lens = {len(pts[i]) for i in idx}
        if len(lens) == 1:
            w[idx] = stacking_weights(np.column_stack([pts[i] for i in idx]))
    return w


def stacking_weights(lpd_point: np.ndarray) -> np.ndarray:
    """Stacking weights from pointwise LOO log predictive densities
    (observations × models), as ``loo::stacking_weights``."""
    lpd = np.asarray(lpd_point, float)
    K = lpd.shape[1]
    shift = lpd.max(axis=1, keepdims=True)
    e = np.exp(lpd - shift)

    def nll(z):  # softmax parameterization keeps the weights on the simplex
        w = special.softmax(np.append(z, 0.0))
        return -np.sum(np.log(e @ w))

    res = optimize.minimize(nll, np.zeros(K - 1), method="BFGS", options={"gtol": 1e-10})
    return special.softmax(np.append(res.x, 0.0))


def _normalize(x: np.ndarray) -> np.ndarray:
    if np.all(np.isnan(x)) or np.all(np.isinf(x)):
        return x
    rng = np.nanmax(x) - np.nanmin(x)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (x - np.nanmin(x)) / rng  # nan when all values are equal, as in R


def _rank(df: pd.DataFrame, verbose: bool) -> pd.DataFrame:
    if df["Model"].nunique() > 1 and verbose:
        warnings.warn("Models are not of same type. Comparison of indices might be not meaningful.",
                      stacklevel=3)
    x = df.drop(columns=[c for c in _NOT_RANKED if c in df.columns])
    num = {}
    for c in x.columns:
        if c in ("Name", "Model"):
            continue
        v = x[c].to_numpy(float)
        if c == "Dispersion":  # best is 1, so rank by the distance from 1 on the log scale
            v = -np.abs(np.log(v))
            num[c] = _normalize(v)
            continue
        v = _normalize(v)
        num[c] = 1 - v if c in _LOWER_IS_BETTER else v
    missing = [c for c, v in num.items() if np.any(np.isnan(v))]
    if missing and verbose:
        warnings.warn("Following indices with missing values are not used for ranking: "
                      + ", ".join(missing), stacklevel=3)
    used = [v for c, v in num.items() if c not in missing]
    score = np.mean(np.column_stack(used), axis=1) if used else np.full(len(x), np.nan)
    x = x.assign(Performance_Score=score)
    order = np.argsort(-score, kind="stable")
    return x.iloc[order].reset_index(drop=True)


def _response(obj):
    if _loglik_matrix(obj) is not None:
        return None
    model = getattr(obj, "model", None)
    y = getattr(model, "endog", None)
    if y is None:
        return None
    y = np.asarray(y, float)
    return y


def _same_response(objs) -> bool:
    """True when all models (with a known response) were fit to the same response."""
    known = [(o, _response(o)) for o in objs]
    known = [(getattr(o.model, "endog_names", None), y) for o, y in known if y is not None]
    if len(known) < 2:
        return True
    name0, y0 = known[0]
    return all(n == name0 and y.shape == y0.shape and np.allclose(y, y0, equal_nan=True)
               for n, y in known[1:])


# --------------------------------------------------------------------------
# per-model metrics
# --------------------------------------------------------------------------
def _is_mixed(obj) -> bool:
    model = getattr(obj, "model", None)
    return type(model).__name__ == "MixedLM"


def _performance(obj, mets: set, est: str):
    """Return (dict of metrics, extra info) or (None, None) if unsupported."""
    ll = _loglik_matrix(obj)
    if ll is not None:
        return _perf_loglik(ll, mets)
    model = getattr(obj, "model", None)
    if model is None:
        return None, None
    from statsmodels.genmod.generalized_linear_model import GLM
    from statsmodels.regression.linear_model import RegressionModel
    from statsmodels.regression.mixed_linear_model import MixedLM
    from statsmodels.discrete import discrete_model as dm

    if type(obj).__name__ == "_PyGAMFit":
        return _perf_pygam(obj, mets), None
    if isinstance(model, MixedLM):
        return _perf_mixed(obj, mets, est), None
    if type(model).__name__ == "GLMGam":
        return _perf_glmgam(obj, mets), None
    if isinstance(model, GLM):
        return _perf_glm(obj, mets), None
    if isinstance(model, RegressionModel):
        return _perf_linear(obj, mets), None
    if isinstance(model, dm.MNLogit):
        return _perf_multinomial(obj, mets), None
    if isinstance(model, (dm.Logit, dm.Probit)):
        return _perf_discrete_binary(obj, mets), None
    if isinstance(model, (dm.Poisson, dm.NegativeBinomial)):
        if isinstance(model, dm.NegativeBinomial) and getattr(model, "loglike_method", "nb2") != "nb2":
            return None, None
        return _perf_discrete_count(obj, mets), None
    return None, None


def _ics(out, mets, llf, k, n):
    if "AIC" in mets:
        out["AIC"] = -2 * llf + 2 * k
    if "AICc" in mets:
        out["AICc"] = -2 * llf + 2 * k * n / (n - k - 1)
    if "BIC" in mets:
        out["BIC"] = -2 * llf + np.log(n) * k


def _perf_linear(res, mets):
    out = {}
    n = float(res.nobs)
    _ics(out, mets, float(res.llf), len(res.params) + 1, n)
    if "R2" in mets:
        out["R2"] = float(res.rsquared)
    if "R2_adj" in mets:
        out["R2_adjusted"] = float(res.rsquared_adj)
    if "RMSE" in mets:
        out["RMSE"] = float(np.sqrt(np.mean(np.asarray(res.resid) ** 2)))
    if "Sigma" in mets:
        out["Sigma"] = float(np.sqrt(res.scale))
    return out


def _glm_kind(res):
    from statsmodels.genmod import families as fam
    f = res.model.family
    if isinstance(f, fam.Binomial):
        return "binomial"
    if isinstance(f, fam.Poisson):
        return "poisson"
    if isinstance(f, fam.NegativeBinomial):
        return "negbin"
    if isinstance(f, fam.Gaussian):
        return "gaussian"
    if isinstance(f, fam.Gamma):
        return "gamma"
    if isinstance(f, fam.InverseGaussian):
        return "inverse_gaussian"
    return "other"


def _is_bernoulli(y, n_trials=None) -> bool:
    if n_trials is not None and np.any(np.asarray(n_trials) != 1):
        return False
    return bool(np.all(np.isin(y, (0.0, 1.0))))


def _glm_llf_r(res, kind):
    """Log-likelihood as R's ``family$aic`` defines it (dispersion = deviance/n)."""
    y = np.asarray(res.model.endog, float)
    mu = np.asarray(res.fittedvalues, float)
    wt = np.asarray(res.model.var_weights, float) * np.asarray(res.model.freq_weights, float)
    n = wt.sum()
    dev = float(res.deviance)
    if kind == "gamma":
        disp = dev / n
        return float(np.sum(wt * stats.gamma.logpdf(y, a=1 / disp, scale=mu * disp)))
    if kind == "inverse_gaussian":
        disp = dev / n
        return float(-0.5 * (n * (np.log(disp * 2 * np.pi) + 1) + 3 * np.sum(np.log(y) * wt)))
    return float(res.llf)


def _perf_glm(res, mets):
    kind = _glm_kind(res)
    model = res.model
    y = np.asarray(model.endog, float)
    mu = np.asarray(res.fittedvalues, float)
    n = float(res.nobs)
    p = len(res.params)
    k = p + (1 if kind in ("gaussian", "gamma", "inverse_gaussian", "other") else 0)
    out = {}
    _ics(out, mets, _glm_llf_r(res, kind), k, n)

    trials = getattr(model, "n_trials", None)
    bern = kind == "binomial" and _is_bernoulli(y, trials)
    if "R2" in mets:
        if kind == "gaussian":
            out["R2"] = float(1 - np.sum((y - mu) ** 2) / np.sum((y - y.mean()) ** 2))
        elif kind == "binomial" and bern and _is_logit(model.family.link):
            out["R2_Tjur"] = _tjur(y, mu)
        elif kind == "binomial" and not bern:
            pass  # no accurate R2 for binomial models with several trials (as in R)
        else:
            out["R2_Nagelkerke"] = _nagelkerke(float(res.deviance), float(res.null_deviance), n)
    if "RMSE" in mets:
        out["RMSE"] = float(np.sqrt(np.mean((y - mu) ** 2)))
    if "Sigma" in mets:
        out["Sigma"] = float(np.sqrt(res.scale))
    if kind == "binomial" and bern:
        _binary_metrics(out, mets, y, mu)
    if kind in ("poisson", "negbin"):
        alpha = float(model.family.alpha) if kind == "negbin" else None
        _count_metrics(out, mets, y, mu, alpha, float(res.pearson_chi2), float(res.df_resid))
    return out


def _is_logit(link) -> bool:
    # statsmodels' Probit and other CDF links subclass Logit, so check the exact type.
    return type(link).__name__.lower() == "logit"


def _tjur(y, p) -> float:
    return float(abs(np.mean(p[y == 1]) - np.mean(p[y == 0])))


def _nagelkerke(dev, null_dev, n) -> float:
    cox_snell = 1 - np.exp((dev - null_dev) / n)
    return float(cox_snell / (1 - np.exp(-null_dev / n)))


def _binary_metrics(out, mets, y, p):
    if "Log_loss" in mets:
        out["Log_loss"] = float(np.mean(-np.log(1 - np.abs(y - p))))
    if "Score" in mets:
        # Bernoulli probability of each observation. (R's performance 0.10.8
        # passes size = sum(y) to dbinom here, which makes its scores depend
        # on the number of events; we use the Bernoulli size of 1.)
        _scores(out, np.where(y == 1, p, 1 - p))
    if "PCP" in mets:
        out["PCP"] = float((np.sum(1 - p[y == 0]) + np.sum(p[y == 1])) / len(y))
    if "Accuracy" in mets:
        out["Accuracy"] = float(np.mean((p > 0.5) == (y == 1)))
    if "AUC" in mets:
        out["AUC"] = _auc(y, p)


def _auc(y, p) -> float:
    """Area under the ROC curve (Mann-Whitney form; ties count one half)."""
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = stats.rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _scores(out, p_y):
    out["Score_log"] = float(np.mean(np.log(p_y)))
    out["Score_spherical"] = float(np.mean(p_y / np.sqrt(np.sum(p_y ** 2))))


def _count_metrics(out, mets, y, mu, alpha, pearson_chi2, df_resid):
    if "Score" in mets:
        if alpha is None:
            p_y = stats.poisson.pmf(y, mu)
        else:
            size = 1 / alpha
            p_y = stats.nbinom.pmf(y, size, size / (size + mu))
        _scores(out, p_y)
    if "Dispersion" in mets:
        out["Dispersion"] = pearson_chi2 / df_resid


def _perf_discrete_binary(res, mets):
    from statsmodels.discrete.discrete_model import Logit
    y = np.asarray(res.model.endog, float)
    p = np.asarray(res.predict(), float)
    n = float(res.nobs)
    out = {}
    _ics(out, mets, float(res.llf), len(res.params), n)
    if "R2" in mets:
        if isinstance(res.model, Logit):
            out["R2_Tjur"] = _tjur(y, p)
        else:
            out["R2_Nagelkerke"] = _nagelkerke(-2 * float(res.llf), -2 * float(res.llnull), n)
    if "RMSE" in mets:
        out["RMSE"] = float(np.sqrt(np.mean((y - p) ** 2)))
    if "Sigma" in mets:
        out["Sigma"] = 1.0
    _binary_metrics(out, mets, y, p)
    return out


def _perf_discrete_count(res, mets):
    from statsmodels.discrete.discrete_model import NegativeBinomial
    model = res.model
    y = np.asarray(model.endog, float)
    mu = np.asarray(res.predict(), float)
    n = float(res.nobs)
    p_mean = len(res.params)
    out = {}
    _ics(out, mets, float(res.llf), p_mean, n)
    is_nb = isinstance(model, NegativeBinomial)
    alpha = float(np.asarray(res.params)[-1]) if is_nb else None

    if "R2" in mets:
        # Deviance-based Nagelkerke R2, as R computes it for glm / glm.nb.
        def ll(m):
            if is_nb:
                size = 1 / alpha
                return stats.nbinom.logpmf(y, size, size / (size + m)).sum()
            return stats.poisson.logpmf(y, m).sum()

        ll_sat = ll(np.where(y > 0, y, 1e-300) if not is_nb else np.maximum(y, 1e-300))
        offset = getattr(model, "offset", None)
        exposure = getattr(model, "exposure", None)
        if (offset is None or np.all(offset == 0)) and exposure is None:
            ll_null = ll(np.full_like(y, y.mean()))
        else:
            ll_null = float(res.llnull)
        dev = 2 * (ll_sat - ll(mu))
        null_dev = 2 * (ll_sat - ll_null)
        out["R2_Nagelkerke"] = _nagelkerke(dev, null_dev, n)
    if "RMSE" in mets:
        out["RMSE"] = float(np.sqrt(np.mean((y - mu) ** 2)))
    if "Sigma" in mets:
        out["Sigma"] = 1.0
    var = mu + alpha * mu ** 2 if is_nb else mu
    df_resid = n - (p_mean - (1 if is_nb else 0))
    _count_metrics(out, mets, y, mu, alpha, float(np.sum((y - mu) ** 2 / var)), df_resid)
    return out


def _perf_multinomial(res, mets):
    """Multinomial logit (MNLogit): a classification model with K > 2 classes."""
    model = res.model
    Y = np.asarray(model.wendog, float)          # n x K indicator matrix
    P = np.asarray(res.predict(), float)         # n x K class probabilities
    n = float(res.nobs)
    k = int(np.asarray(res.params).size)
    llf, llnull = float(res.llf), float(res.llnull)
    out = {}
    _ics(out, mets, llf, k, n)
    if "R2" in mets:
        out["R2"] = 1 - llf / llnull                     # McFadden
    if "R2_adj" in mets:
        out["R2_adjusted"] = 1 - (llf - k) / llnull      # adjusted McFadden
    if "RMSE" in mets:
        out["RMSE"] = float(np.sqrt(np.mean((Y - P) ** 2)))
    if "Sigma" in mets:
        out["Sigma"] = float(np.sqrt(-2 * llf / (n - k)))
    p_obs = np.sum(Y * P, axis=1)
    if "Log_loss" in mets:
        out["Log_loss"] = float(-np.mean(np.log(p_obs)))
    if "Accuracy" in mets:
        out["Accuracy"] = float(np.mean(P.argmax(axis=1) == Y.argmax(axis=1)))
    if "AUC" in mets:
        out["AUC"] = _auc_multiclass(Y.argmax(axis=1), P)
    return out


def _auc_multiclass(y, P) -> float:
    """Hand & Till (2001) multi-class AUC: the mean over all pairs of classes
    of the two one-against-the-other AUCs. Equals the usual AUC for two classes."""
    K = P.shape[1]
    aucs = []
    for i in range(K):
        for j in range(i + 1, K):
            sel = (y == i) | (y == j)
            a_ij = _auc((y[sel] == i).astype(float), P[sel, i])
            a_ji = _auc((y[sel] == j).astype(float), P[sel, j])
            aucs.append((a_ij + a_ji) / 2)
    return float(np.nanmean(aucs))


def _wrap_pygam(obj, X, y, weights):
    """pyGAM models do not keep their data: wrap them with it."""
    if type(obj).__module__.split(".")[0] != "pygam":
        return obj
    from .model_plot import _PyGAMFit

    f = _PyGAMFit(obj, X, y, weights)
    f.model.endog = f.y
    f.model.endog_names = getattr(y, "name", None)
    return f


def _family_llf(kind, y, mu, wt, dev):
    """Log-likelihood as R's ``family$aic`` defines it (as mgcv uses it):
    dispersion deviance / n for the Gaussian, Gamma and inverse Gaussian."""
    n = wt.sum()
    if kind == "gaussian":
        return float(-0.5 * (n * (np.log(2 * np.pi * dev / n) + 1) - np.sum(np.log(wt))))
    if kind == "poisson":
        return float(np.sum(wt * stats.poisson.logpmf(y, mu)))
    if kind == "binomial":
        return float(np.sum(wt * stats.binom.logpmf(np.round(y), 1, mu)))
    if kind == "gamma":
        disp = dev / n
        return float(np.sum(wt * stats.gamma.logpdf(y, a=1 / disp, scale=mu * disp)))
    if kind == "inverse_gaussian":
        disp = dev / n
        return float(-0.5 * (n * (np.log(disp * 2 * np.pi) + 1) + 3 * np.sum(np.log(y) * wt)))
    return float("nan")


def _perf_gam_common(mets, kind, y, mu, wt, dev, edf, pearson_chi2):
    """Metrics of a penalized GAM, as R's performance does for mgcv::gam."""
    n = float(len(y))
    scale_free = kind in ("poisson", "binomial")
    k = edf + (0 if scale_free else 1)
    out = {}
    _ics(out, mets, _family_llf(kind, y, mu, wt, dev), k, n)
    if mets & {"R2", "R2_adj"}:
        # mgcv's summary(gam)$r.sq: adjusted R2 on the response scale
        sw = np.sqrt(wt)
        out["R2"] = float(1 - np.var(sw * (y - mu), ddof=1) * (n - 1)
                          / (np.var(sw * y, ddof=1) * (n - edf)))
    if "RMSE" in mets:
        out["RMSE"] = float(np.sqrt(np.mean((y - mu) ** 2)))
    scale = 1.0 if scale_free else pearson_chi2 / (n - edf)
    if "Sigma" in mets:
        out["Sigma"] = float(np.sqrt(scale))
    if kind == "binomial" and _is_bernoulli(y):
        _binary_metrics(out, mets, y, mu)
    if kind == "poisson":
        _count_metrics(out, mets, y, mu, None, pearson_chi2, n - edf)
    return out


def _perf_glmgam(res, mets):
    kind = _glm_kind(res)
    model = res.model
    y = np.asarray(model.endog, float)
    mu = np.asarray(res.fittedvalues, float)
    wt = np.asarray(model.var_weights, float) * np.asarray(model.freq_weights, float)
    edf = float(np.sum(res.edf))
    return _perf_gam_common(mets, kind, y, mu, wt, float(res.deviance), edf,
                            float(res.pearson_chi2))


_PYGAM_KIND = {"NormalDist": "gaussian", "PoissonDist": "poisson", "BinomialDist": "binomial",
               "GammaDist": "gamma", "InvGaussDist": "inverse_gaussian"}


def _perf_pygam(f, mets):
    gam = f.gam
    dist = gam.distribution
    kind = _PYGAM_KIND.get(type(dist).__name__, "other")
    y, wt = f.y, f.weights
    mu = np.asarray(gam.predict_mu(f.X), float).ravel()
    from .model_plot import _pygam_diagnostics

    edf = float(_pygam_diagnostics(f).n_params)
    dev = float(np.sum(wt * np.asarray(dist.deviance(y=y, mu=mu, scaled=False), float)))
    V = np.asarray(dist.V(mu), float)
    pearson = float(np.sum(wt * (y - mu) ** 2 / V))
    return _perf_gam_common(mets, kind, y, mu, wt, dev, edf, pearson)


def _mixed_llf(res, reml: bool) -> float:
    model = res.model
    if bool(model.reml) == reml:
        return float(res.llf)
    old = model.reml
    try:
        model.reml = reml
        return float(model.loglike(res.params_object, profile_fe=False))
    finally:
        model.reml = old


def _perf_mixed(res, mets, est):
    model = res.model
    n = float(res.nobs)
    k = len(res.fe_params) + model.k_re2 + model.k_vc + 1
    out = {}
    if mets & {"AIC", "AICc", "BIC"}:
        _ics(out, mets, _mixed_llf(res, est == "REML"), k, n)
    if mets & {"R2", "ICC"}:
        vf, vr, ve = _nakagawa_parts(res)
        if "R2" in mets:
            out["R2_conditional"] = (vf + vr) / (vf + vr + ve)
            out["R2_marginal"] = vf / (vf + vr + ve)
        if "ICC" in mets:
            out["ICC"] = vr / (vr + ve)
    if "RMSE" in mets:
        out["RMSE"] = float(np.sqrt(np.mean(np.asarray(res.resid) ** 2)))
    if "Sigma" in mets:
        out["Sigma"] = float(np.sqrt(res.scale))
    return out


def _nakagawa_parts(res):
    """Fixed, random and residual variance (Nakagawa, Johnson & Schielzeth 2017)."""
    model = res.model
    fixed = np.asarray(model.exog, float) @ np.asarray(res.fe_params, float)
    vf = float(np.var(fixed, ddof=1))
    per_obs = np.zeros(int(res.nobs))
    if model.k_re > 0:
        Z = np.asarray(model.exog_re, float)
        S = np.asarray(res.cov_re, float)
        per_obs += np.sum((Z @ S) * Z, axis=1)
    if model.k_vc > 0:
        vcomp = np.asarray(res.vcomp, float)
        for j, mats in enumerate(model.exog_vc.mats):
            for g, rows in enumerate(model.row_indices.values()):
                m = np.asarray(mats[g], float)
                per_obs[rows] += vcomp[j] * np.sum(m ** 2, axis=1)
    vr = float(np.mean(per_obs))
    return vf, vr, float(res.scale)


# --------------------------------------------------------------------------
# Bayesian models: pointwise log-likelihood, PSIS-LOO and WAIC
# --------------------------------------------------------------------------
def _loglik_matrix(obj) -> np.ndarray | None:
    """(draws, observations) log-likelihood, or None if obj isn't one."""
    if isinstance(obj, np.ndarray):
        a = np.asarray(obj, float)
        if a.ndim == 2:
            return a
        if a.ndim >= 3:
            return a.reshape(a.shape[0] * a.shape[1], -1)
        return None
    node = None
    if hasattr(obj, "log_likelihood"):  # InferenceData
        node = obj.log_likelihood
    else:
        try:
            if hasattr(obj, "children") and "log_likelihood" in obj.children:  # DataTree
                node = obj["log_likelihood"]
        except Exception:  # pragma: no cover
            node = None
    if node is None and type(obj).__name__ in ("Dataset", "DataArray"):
        node = obj
    if node is None:
        return None
    if hasattr(node, "to_dataset") and type(node).__name__ == "DataTree":
        node = node.to_dataset()
    if type(node).__name__ == "Dataset":
        vars_ = list(node.data_vars)
        if len(vars_) != 1:
            raise ValueError("The log_likelihood group has several variables "
                             f"({vars_}); pass the one to use, e.g. idata.log_likelihood['y'].")
        node = node[vars_[0]]
    dims = list(node.dims)
    sample = [d for d in ("chain", "draw") if d in dims]
    other = [d for d in dims if d not in sample]
    arr = np.asarray(node.transpose(*sample, *other).values, float)
    n_samp = int(np.prod(arr.shape[: len(sample)])) if sample else arr.shape[0]
    return arr.reshape(n_samp, -1)


def psis_loo(log_lik) -> dict:
    """Pareto-smoothed importance-sampling leave-one-out cross-validation.

    Follows ``loo::loo()`` (Vehtari, Gelman & Gabry 2017) with relative
    efficiency 1.

    Parameters
    ----------
    log_lik : array (draws, observations)
        Pointwise log-likelihood draws (or anything :func:`compare_performance`
        accepts for a Bayesian model).

    Returns
    -------
    dict
        ``elpd_loo``, ``se_elpd_loo``, ``p_loo``, ``looic``, ``se_looic``,
        ``elpd_loo_i`` (pointwise) and ``pareto_k`` (per observation; above
        0.7 means the estimate for that observation is unreliable).
    """
    ll = _loglik_matrix(log_lik)
    if ll is None or ll.ndim != 2:
        raise ValueError("log_lik must be a (draws, observations) array.")
    S, n = ll.shape
    tail_len = int(np.ceil(min(0.2 * S, 3 * np.sqrt(S))))
    elpd_i = np.empty(n)
    khat = np.empty(n)
    for i in range(n):
        lw, khat[i] = _psis_i(-ll[:, i], tail_len)
        lw = lw - special.logsumexp(lw)
        elpd_i[i] = special.logsumexp(ll[:, i] + lw)
    lpd = special.logsumexp(ll, axis=0) - np.log(S)
    elpd = elpd_i.sum()
    se = float(np.sqrt(n * np.var(elpd_i, ddof=1)))
    return {"elpd_loo": float(elpd), "se_elpd_loo": se, "p_loo": float(np.sum(lpd - elpd_i)),
            "looic": float(-2 * elpd), "se_looic": 2 * se, "elpd_loo_i": elpd_i, "pareto_k": khat}


def _psis_i(log_ratios, tail_len):
    S = len(log_ratios)
    lw = log_ratios - log_ratios.max()
    khat = np.inf
    if tail_len >= 5:
        order = np.argsort(lw, kind="stable")
        tail_ids = order[S - tail_len:]
        lw_tail = lw[tail_ids]
        if abs(lw_tail.max() - lw_tail.min()) >= np.finfo(float).eps / 100:
            cutoff = lw[order[S - tail_len - 1]]
            exp_cut = np.exp(cutoff)
            k, sigma = _gpdfit(np.exp(lw_tail) - exp_cut)
            khat = k
            if np.isfinite(k):
                pr = (np.arange(1, tail_len + 1) - 0.5) / tail_len
                lw[tail_ids] = np.log(_qgpd(pr, k, sigma) + exp_cut)
    lw[lw > 0] = 0
    return lw + log_ratios.max(), khat


def _gpdfit(x):
    """Generalized Pareto fit of Zhang & Stephens (2009) with the weakly
    informative prior on k used by loo."""
    x = np.sort(x)
    N = len(x)
    prior = 3
    M = 30 + int(np.floor(np.sqrt(N)))
    jj = np.arange(1, M + 1)
    xstar = x[int(np.floor(N / 4 + 0.5)) - 1]
    theta = 1 / x[-1] + (1 - np.sqrt(M / (jj - 0.5))) / prior / xstar
    kk = np.array([np.mean(np.log1p(-t * x)) for t in theta])
    l_theta = N * (np.log(-theta / kk) - kk - 1)
    w = np.exp(l_theta - special.logsumexp(l_theta))
    theta_hat = np.sum(theta * w)
    k = float(np.mean(np.log1p(-theta_hat * x)))
    sigma = -k / theta_hat
    k = k * N / (N + 10) + 10 * 0.5 / (N + 10)
    if np.isnan(k):
        k = np.inf
    return k, sigma


def _qgpd(p, k, sigma):
    if np.isnan(sigma) or sigma <= 0:
        return np.full(len(p), np.nan)
    return sigma * np.expm1(-k * np.log1p(-p)) / k


def waic(log_lik) -> dict:
    """Widely applicable information criterion, as ``loo::waic()``.

    Returns ``elpd_waic``, ``p_waic``, ``waic`` and ``se_waic``.
    """
    ll = _loglik_matrix(log_lik)
    S = ll.shape[0]
    lpd = special.logsumexp(ll, axis=0) - np.log(S)
    p_i = np.var(ll, axis=0, ddof=1)
    elpd_i = lpd - p_i
    n = ll.shape[1]
    return {"elpd_waic": float(elpd_i.sum()), "p_waic": float(p_i.sum()),
            "waic": float(-2 * elpd_i.sum()),
            "se_waic": float(2 * np.sqrt(n * np.var(elpd_i, ddof=1)))}


def _perf_loglik(ll, mets):
    out, extra = {}, {}
    if mets & {"ELPD", "LOOIC"}:
        loo = psis_loo(ll)
        if np.any(loo["pareto_k"] > 0.7):
            warnings.warn(f"{int(np.sum(loo['pareto_k'] > 0.7))} Pareto k estimates are above 0.7; "
                          "LOOIC may be unreliable.", stacklevel=3)
        if "ELPD" in mets:
            out["ELPD"] = loo["elpd_loo"]
            out["ELPD_SE"] = loo["se_elpd_loo"]
        if "LOOIC" in mets:
            out["LOOIC"] = loo["looic"]
            out["LOOIC_SE"] = loo["se_looic"]
            extra["elpd_loo_i"] = loo["elpd_loo_i"]
    if "WAIC" in mets:
        out["WAIC"] = waic(ll)["waic"]
    return out, extra
