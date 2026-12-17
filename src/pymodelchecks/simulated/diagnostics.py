"""Residual tests for :class:`~pymodelchecks.SimulatedResiduals` objects."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Sequence

import numpy as np
from scipy import stats

from ._core import SimulatedResiduals, _as_rng

_ALTERNATIVES = ("two-sided", "greater", "less")


@dataclass
class SimulationTestResult:
    """Result of a residual test."""

    name: str
    statistic: Dict[str, float]
    p_value: float
    alternative: str = "two-sided"
    details: dict = field(default_factory=dict)

    __test__ = False  # keep pytest from collecting this class

    def __repr__(self) -> str:
        stats_txt = ", ".join(f"{k} = {_fmt(v)}" for k, v in self.statistic.items())
        return (
            f"{self.name}\n  {stats_txt}\n  p-value = {_fmt(self.p_value)}"
            f" (alternative: {self.alternative})"
        )

    # allow ``float(test)`` and comparisons in scripts
    def __float__(self) -> float:
        return float(self.p_value)


def _fmt(v) -> str:
    if isinstance(v, (int, np.integer)):
        return str(v)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
        return f"{v:.3g}"
    return f"{v:.4g}"


def _check_alt(alternative: str) -> str:
    if alternative not in _ALTERNATIVES:
        raise ValueError(f"alternative must be one of {_ALTERNATIVES}")
    return alternative


def _sim_p(observed: float, simulated: np.ndarray, alternative: str) -> float:
    """Monte-Carlo p-value, as DHARMa's getP(): the share of simulated
    values at least as extreme as the observed one (0 when none is)."""
    simulated = np.asarray(simulated, float)
    p_greater = np.mean(simulated >= observed)
    p_less = np.mean(simulated <= observed)
    if alternative == "greater":
        return float(p_greater)
    if alternative == "less":
        return float(p_less)
    return float(min(1.0, 2 * min(p_greater, p_less)))


def _plot_or_not(plot, fn, *args, **kwargs):
    if plot:
        from . import plotting

        getattr(plotting, fn)(*args, **kwargs)


# ---------------------------------------------------------------------------
# Distributional tests
# ---------------------------------------------------------------------------


def uniformity_test(
    result: SimulatedResiduals, alternative: str = "two-sided", plot: bool = False
) -> SimulationTestResult:
    """Kolmogorov-Smirnov test of the scaled residuals against Uniform(0, 1).

    A significant result means the overall residual distribution deviates
    from what the model expects.
    """
    _check_alt(alternative)
    ks = stats.kstest(result.scaled_residuals, "uniform", alternative=alternative)
    _plot_or_not(plot, "uniform_qq_plot", result, tests=False)
    return SimulationTestResult(
        "Kolmogorov-Smirnov test for uniformity",
        {"D": float(ks.statistic)},
        float(ks.pvalue),
        alternative,
    )


def generic_test(
    result: SimulatedResiduals,
    summary: Callable[[np.ndarray], float],
    alternative: str = "two-sided",
    name: str = "Simulation-based test",
    plot: bool = False,
) -> SimulationTestResult:
    """Compare any summary statistic of the data with its simulated values.

    ``summary`` is applied to the observed response and to each column of the
    simulated response matrix.
    """
    _check_alt(alternative)
    obs = float(summary(result.observed_response))
    sims = np.array(
        [summary(result.simulated_response[:, j]) for j in range(result.n_sim)],
        dtype=float,
    )
    p = _sim_p(obs, sims, alternative)
    mean_sim = float(np.mean(sims))
    ratio = obs / mean_sim if mean_sim != 0 else np.nan
    _plot_or_not(plot, "simulated_statistic_plot", obs, sims, name,
                 p_value=p, alternative=alternative, n_sim=result.n_sim)
    return SimulationTestResult(
        name,
        {"ratio_obs_sim": ratio, "observed": obs, "mean_simulated": mean_sim},
        p,
        alternative,
        {"simulated": sims},
    )


def dispersion_test(
    result: SimulatedResiduals,
    alternative: str = "two-sided",
    type: str = "simulation",
    plot: bool = False,
) -> SimulationTestResult:
    """Test for over- or underdispersion.

    ``type="simulation"`` (default), as DHARMa: compares the variance of
    the observed data around the fitted values, divided by the variance of
    all simulated responses, with the same quantity for each simulated
    data set. Works for any model, including mixed models. A ratio > 1 means
    overdispersion, < 1 underdispersion.

    ``type="pearson"``: Pearson chi-square test on the model's Pearson
    residuals (only for models that provide ``resid_pearson`` and
    ``df_resid``; analytic, fast, but approximate for mixed models).
    """
    _check_alt(alternative)
    if type == "pearson":
        model = result.model
        if model is None or not hasattr(model, "resid_pearson"):
            raise ValueError("Pearson test needs a model with resid_pearson")
        chisq = float(np.sum(np.asarray(model.resid_pearson) ** 2))
        df = float(model.df_resid)
        ratio = chisq / df
        p_g = stats.chi2.sf(chisq, df)
        p_l = stats.chi2.cdf(chisq, df)
        p = {"greater": p_g, "less": p_l,
             "two-sided": min(1.0, 2 * min(p_g, p_l))}[alternative]
        return SimulationTestResult(
            "Parametric dispersion test via Pearson chi-square",
            {"dispersion": ratio, "pearson_chisq": chisq, "df": df},
            float(p),
            alternative,
        )
    if type != "simulation":
        raise ValueError("type must be 'simulation' or 'pearson'")
    # as DHARMa's testDispersion (refit = FALSE): variance of the residuals
    # around the fitted values, scaled by the variance of all simulated
    # responses, for the observed and each simulated data set
    sims = result.simulated_response
    fitted = np.asarray(result.fitted_predicted_response, float)
    expected_var = float(np.var(sims, ddof=1))
    obs = float(np.var(result.observed_response - fitted, ddof=1)) / expected_var
    sim_stat = np.var(sims - fitted[:, None], axis=0, ddof=1) / expected_var
    p = _sim_p(obs, sim_stat, alternative)
    ratio = obs / float(np.mean(sim_stat))
    method = "Nonparametric dispersion test via sd of residuals fitted vs. simulated"
    _plot_or_not(plot, "simulated_statistic_plot", obs, sim_stat, method,
                 p_value=p, alternative=alternative, n_sim=result.n_sim)
    return SimulationTestResult(
        method,
        {"dispersion": ratio},
        p,
        alternative,
        {"observed": obs, "simulated": sim_stat},
    )


def zero_inflation_test(
    result: SimulatedResiduals, alternative: str = "two-sided", plot: bool = False
) -> SimulationTestResult:
    """Compare the observed number of zeros with the simulated number.

    A ratio > 1 means more zeros than expected (zero-inflation).
    """
    t = generic_test(
        result,
        lambda y: float(np.sum(y == 0)),
        alternative,
        "Zero-inflation test via comparison to expected zeros with "
        "simulation under H0 = fitted model",
        plot,
    )
    return t


def outlier_test(
    result: SimulatedResiduals,
    alternative: str = "two-sided",
    margin: str = "both",
    type: str = "default",
    n_boot: int = 100,
    seed=None,
    plot: bool = False,
) -> SimulationTestResult:
    """Test whether there are more simulation outliers than expected.

    An outlier is an observation outside the range of all its simulated
    values. Under a correct model this happens with probability
    1 / (n_sim + 1) per side.

    ``type="binomial"`` uses an exact binomial test (accurate for continuous
    responses). ``type="bootstrap"`` estimates the expected outlier frequency
    by treating simulated data sets as observed; it is slower, but correct
    for integer data, where ties with the most extreme simulations make
    outliers rarer than 1 / (n_sim + 1) and the binomial test rejects correct
    models. ``type="default"`` uses the bootstrap for integer responses and
    the binomial test otherwise.
    """
    _check_alt(alternative)
    obs = result.observed_response
    sims = result.simulated_response
    lo = obs < sims.min(axis=1)
    hi = obs > sims.max(axis=1)
    if margin == "both":
        out = lo | hi
        sides = 2
    elif margin == "lower":
        out, sides = lo, 1
    elif margin == "upper":
        out, sides = hi, 1
    else:
        raise ValueError("margin must be 'both', 'lower' or 'upper'")
    k = int(out.sum())
    n = result.n
    if type == "default":
        type = "bootstrap" if result.integer_response else "binomial"
    if type == "binomial":
        p_exp = sides / (result.n_sim + 1)
        bt = stats.binomtest(k, n, p_exp, alternative=alternative)
        p = float(bt.pvalue)
        boot = None
    elif type == "bootstrap":
        rng = _as_rng(seed if seed is not None else result.seed)
        n_sim = result.n_sim
        boot = np.empty(n_boot)
        for b in range(n_boot):
            j = rng.integers(n_sim)
            others = np.delete(sims, j, axis=1)
            y = sims[:, j]
            l_ = y < others.min(axis=1)
            h_ = y > others.max(axis=1)
            o = {"both": l_ | h_, "lower": l_, "upper": h_}[margin]
            # n_sim - 1 reference simulations -> rescale to n_sim
            boot[b] = o.mean() * n_sim / (n_sim + 1)
        p_exp = float(boot.mean())
        p = _sim_p(k / n, boot, alternative)
    else:
        raise ValueError("type must be 'default', 'binomial' or 'bootstrap'")
    _plot_or_not(plot, "uniform_qq_plot", result)
    return SimulationTestResult(
        f"Outlier test ({type})",
        {
            "outliers": k,
            "observations": n,
            "outlier_frequency": k / n,
            "expected_frequency": p_exp,
        },
        p,
        alternative,
        {"outlier_index": np.flatnonzero(out), "bootstrap": boot},
    )


# ---------------------------------------------------------------------------
# Residual pattern tests
# ---------------------------------------------------------------------------


def _spline_basis(x: np.ndarray, n_knots: int = 2) -> np.ndarray:
    """Cubic B-spline basis on [0, 1] with ``n_knots`` interior knots.

    B-splines sum to one everywhere, so the fitted curve is constant at q
    exactly when every coefficient equals q.
    """
    from scipy.interpolate import BSpline

    k = 3
    inner = np.linspace(0, 1, n_knots + 2)[1:-1]
    t = np.r_[[0.0] * (k + 1), inner, [1.0] * (k + 1)]
    xx = np.clip(np.asarray(x, float), 0.0, 1.0)
    return BSpline.design_matrix(xx, t, k).toarray()


def _quantreg_fit(r, x, q, n_knots=2):
    from statsmodels.regression.quantile_regression import QuantReg

    B = _spline_basis(x, n_knots)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = QuantReg(r, B).fit(q=q, max_iter=5000)
    return B, fit


def _penalized_quantile_smooth(r, x, q, grid, n_knots=10, level=0.95,
                               lambdas=None, n_iter=60):
    """Penalized B-spline quantile regression of r on x (a P-spline).

    Like the qgam smooths DHARMa draws: a cubic B-spline with a second-order
    difference penalty, fitted by iteratively reweighted least squares on
    the check loss. The penalty is chosen by the Schwarz criterion
    (log mean check loss + log(n) * edf / (2n)); a very large penalty leaves
    only the penalty's null space, a straight line, so the curve is straight
    when the data show no structure and bends when they do.

    Returns the curve on ``grid`` and a pointwise confidence band (sandwich
    covariance with a Hall-Sheather density estimate), clipped to [0, 1].
    """
    r = np.asarray(r, float)
    n = r.shape[0]
    B = _spline_basis(x, n_knots)
    G = _spline_basis(grid, n_knots)
    k = B.shape[1]
    D = np.diff(np.eye(k), 2, axis=0)
    P = D.T @ D
    if lambdas is None:
        lambdas = 10.0 ** np.arange(-4, 7.5, 0.5)

    def check(u):
        return np.sum(u * (q - (u < 0)))

    def fit(lam):
        beta = np.linalg.lstsq(B, r, rcond=None)[0]
        eps = 1e-6
        for _ in range(n_iter):
            u = r - B @ beta
            w = 1.0 / np.maximum(np.abs(u), eps)
            BtW = B.T * w
            A = BtW @ B + 2 * lam * P
            new = np.linalg.solve(A, BtW @ r + (2 * q - 1) * B.sum(axis=0))
            if np.max(np.abs(new - beta)) < 1e-8:
                beta = new
                break
            beta = new
        edf = float(np.trace(np.linalg.solve(A, BtW @ B)))
        return beta, edf, A

    # With few observations the check loss can be driven to ~0 by a curve
    # through the points, and the Schwarz criterion then picks it (its log
    # loss goes to -inf). Allow at most about one degree of freedom per 12
    # observations (at least a straight line), so small data sets give
    # smooth curves, as qgam's smoothness selection does.
    max_edf = max(2.0, n / 12)
    best = fallback = None
    for lam in sorted(lambdas, reverse=True):
        beta, edf, A = fit(lam)
        if fallback is None:
            fallback = (np.inf, lam, beta, edf)
        if edf > max_edf + 1e-6:
            continue
        loss = check(r - B @ beta) / n
        sic = np.log(max(loss, 1e-12)) + np.log(n) * edf / (2 * n)
        if best is None or sic < best[0]:
            best = (sic, lam, beta, edf)
    best = best or fallback
    _, lam, beta, edf = best
    u = r - B @ beta
    # Hall-Sheather bandwidth and a scalar density of the residuals at 0
    z = stats.norm.ppf(0.5 + level / 2)
    h = n ** (-1 / 3) * z ** (2 / 3) * (
        (1.5 * stats.norm.pdf(stats.norm.ppf(q)) ** 2)
        / (2 * stats.norm.ppf(q) ** 2 + 1)) ** (1 / 3)
    h = min(h, q, 1 - q) if 0 < q < 1 else h
    f = max(np.mean(np.abs(u) < h) / (2 * h), 1e-3)
    H = f * (B.T @ B) + lam * P          # Hessian of check loss + (lam / 2) * penalty
    Hinv = np.linalg.pinv(H)
    cov = q * (1 - q) * Hinv @ (B.T @ B) @ Hinv
    yy = G @ beta
    se = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", G, cov, G), 0, None))
    return yy, np.clip(yy - z * se, 0, 1), np.clip(yy + z * se, 0, 1), edf


def quantile_test(
    result: SimulatedResiduals,
    predictor=None,
    quantiles: Sequence[float] = (0.25, 0.5, 0.75),
    n_knots: int = 2,
    plot: bool = False,
) -> SimulationTestResult:
    """Test whether the residual quantiles deviate, overall or along a predictor.

    Follows DHARMa's testQuantiles(): for each quantile q there are two
    tests, combined with a Benjamini-Hochberg correction (DHARMa: the
    intercept and the smooth term of a qgam fit):

    * level: is the share of residuals below q equal to q? (binomial
      score test of the indicator ``residual < q``)
    * shape: does that share change along the (rank-transformed)
      predictor? (score test of the indicator on a centred cubic B-spline
      basis of the predictor)

    Under a correct model the indicator is Bernoulli(q) whatever the
    predictor, so both tests are well calibrated. The per-quantile
    p-values (``statistic``) colour the curves in the residual plot; the
    reported p-value is the smallest BH-adjusted p-value across
    quantiles, as DHARMa's combined quantile test.

    For plotting, a penalized spline quantile regression (straight when
    the residuals show no structure, curved when they do, as DHARMa's qgam
    smooths) is returned in ``details["curves"]`` with its 95% confidence
    band in ``details["bands"]``.

    ``predictor`` defaults to the model predictions.
    """
    r = result.scaled_residuals
    x = result.fitted_predicted_response if predictor is None else predictor
    x = np.asarray(x, float).ravel()
    if x.shape[0] != r.shape[0]:
        raise ValueError("predictor must have one value per residual")
    n = x.shape[0]
    # rank-transform for robustness to skewed predictors
    xr = _rank_transform(x)
    B = _spline_basis(xr, n_knots)
    Bc = B - B.mean(axis=0)                 # centred: the level is tested separately
    pvals, p_level, p_shape, curves, bands = [], [], [], {}, {}
    for q in quantiles:
        e = (r < q).astype(float) - q
        z = e.sum() / np.sqrt(n * q * (1 - q))
        pl = float(2 * stats.norm.sf(abs(z)))
        u = Bc.T @ e
        V = q * (1 - q) * (Bc.T @ Bc)
        df = np.linalg.matrix_rank(V)
        stat = float(u @ np.linalg.pinv(V) @ u)
        ps = float(stats.chi2.sf(stat, df=df)) if df > 0 else 1.0
        p_level.append(pl)
        p_shape.append(ps)
        pvals.append(float(np.min(_bh(np.array([pl, ps])))))
        try:
            grid = np.linspace(0, 1, 101)
            yy, lo, hi, _ = _penalized_quantile_smooth(r, xr, q, grid)
            curves[q] = (grid, yy)
            bands[q] = (lo, hi)
        except Exception as exc:  # pragma: no cover - numerical failure
            warnings.warn(f"Quantile regression failed for q={q}: {exc}")
    pvals = np.array(pvals)
    adj = _bh(pvals)
    p = float(np.nanmin(adj)) if np.any(np.isfinite(adj)) else np.nan
    if plot:
        from .plotting import simulated_residual_vs_plot

        simulated_residual_vs_plot(result, form=predictor)
    return SimulationTestResult(
        "Test for location of quantiles (level and spline score tests)",
        {f"q{q:g}": float(pv) for q, pv in zip(quantiles, pvals)},
        p,
        "two-sided",
        {"p_raw": pvals, "p_adjusted": adj, "p_level": np.array(p_level),
         "p_shape": np.array(p_shape), "curves": curves, "bands": bands,
         "x_rank_grid_note": "curves are on the rank-transformed predictor"},
    )


def _rank_transform(x) -> np.ndarray:
    """As DHARMa's rankTransform(): average ranks divided by the largest rank."""
    rk = stats.rankdata(np.asarray(x, float))
    return rk / rk.max()


def _bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values, as R's p.adjust(method = "BH")."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    m = pv.shape[0]
    if m == 0:
        return out
    order = np.argsort(pv)[::-1]
    ranks = np.arange(m, 0, -1)
    adj = np.minimum.accumulate(np.minimum(1.0, pv[order] * m / ranks))
    res = np.empty(m)
    res[order] = adj
    out[ok] = res
    return out


def _holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    m = pv.shape[0]
    if m == 0:
        return out
    order = np.argsort(pv)
    adj = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, min(1.0, (m - i) * pv[idx]))
        adj[idx] = running
    out[ok] = adj
    return out


def categorical_test(result: SimulatedResiduals, cat_pred) -> SimulationTestResult:
    """Check residuals per level of a categorical predictor.

    Runs a KS uniformity test within each group (Holm-adjusted) and a
    Levene test for equal residual variance across groups.
    """
    cat_pred = np.asarray(cat_pred)
    r = result.scaled_residuals
    levels = np.unique(cat_pred)
    ks_p = np.array(
        [stats.kstest(r[cat_pred == lv], "uniform").pvalue for lv in levels]
    )
    ks_adj = _holm(ks_p)
    groups = [r[cat_pred == lv] for lv in levels]
    lev = stats.levene(*groups) if len(groups) > 1 else None
    p_lev = float(lev.pvalue) if lev is not None else np.nan
    return SimulationTestResult(
        "Test for within-group uniformity and between-group homogeneity",
        {"levene_W": float(lev.statistic) if lev is not None else np.nan},
        p_lev,
        "two-sided",
        {"levels": levels, "uniformity_p_adjusted": ks_adj},
    )


# ---------------------------------------------------------------------------
# Autocorrelation tests
# ---------------------------------------------------------------------------


def morans_i(values: np.ndarray, weights: np.ndarray, alternative="two-sided"):
    """Moran's I as ``ape::Moran.I`` (used by DHARMa).

    Weights are row-standardized; the standard deviation is the
    randomization variance (with the sample kurtosis), and the p-value
    uses the normal approximation. Returns observed I, expected I, its
    standard deviation and the p-value.
    """
    x = np.asarray(values, float)
    W = np.asarray(weights, float)
    n = x.shape[0]
    if W.shape != (n, n):
        raise ValueError("weights must be an n x n matrix")
    W = W.copy()
    np.fill_diagonal(W, 0.0)
    rs = W.sum(axis=1)
    rs[rs == 0] = 1.0
    W = W / rs[:, None]  # row-standardize
    z = x - x.mean()
    S0 = W.sum()
    v = z @ z
    I = (n / S0) * (z @ W @ z) / v
    EI = -1.0 / (n - 1)
    S1 = 0.5 * np.sum((W + W.T) ** 2)
    S2 = np.sum((W.sum(axis=1) + W.sum(axis=0)) ** 2)
    S0sq = S0**2
    k = (np.sum(z**4) / n) / (v / n) ** 2
    var = (
        n * ((n**2 - 3 * n + 3) * S1 - n * S2 + 3 * S0sq)
        - k * (n * (n - 1) * S1 - 2 * n * S2 + 6 * S0sq)
    ) / ((n - 1) * (n - 2) * (n - 3) * S0sq) - 1.0 / (n - 1) ** 2
    sd = float(np.sqrt(max(var, 0.0)))
    pv = stats.norm.cdf(I, loc=EI, scale=sd) if sd > 0 else np.nan
    if alternative == "greater":
        p = 1 - pv
    elif alternative == "less":
        p = pv
    else:
        p = 2 * pv if I <= EI else 2 * (1 - pv)
    return float(I), float(EI), sd, float(p)


def spatial_autocorrelation_test(
    result: SimulatedResiduals,
    x=None,
    y=None,
    distance_matrix=None,
    alternative: str = "two-sided",
    plot: bool = False,
) -> SimulationTestResult:
    """Moran's I test for spatial autocorrelation in the residuals.

    Weights are inverse distances, computed from coordinates ``x``, ``y``
    or given via ``distance_matrix``. Coordinates must be unique; if several
    observations share a location, aggregate first with
    :func:`recalculate_residuals`.
    """
    _check_alt(alternative)
    if distance_matrix is None:
        if x is None:
            raise ValueError("provide coordinates x (and y) or distance_matrix")
        coords = np.column_stack(
            [np.asarray(x, float)] + ([] if y is None else [np.asarray(y, float)])
        )
        diff = coords[:, None, :] - coords[None, :, :]
        D = np.sqrt((diff**2).sum(-1))
    else:
        D = np.asarray(distance_matrix, float)
    off = ~np.eye(D.shape[0], dtype=bool)
    if np.any(D[off] == 0):
        raise ValueError(
            "some locations are identical (distance 0). Aggregate residuals "
            "per location with recalculate_residuals(result, group=location)."
        )
    with np.errstate(divide="ignore"):
        W = np.where(off, 1.0 / D, 0.0)
    I, EI, sd, p = morans_i(result.scaled_residuals, W, alternative)
    out = SimulationTestResult(
        "Moran's I test for distance-based autocorrelation",
        {"observed": I, "expected": EI, "sd": sd},
        p,
        alternative,
    )
    if plot and x is not None and y is not None:
        from .plotting import spatial_residual_plot

        spatial_residual_plot(result, x, y, test=out)
    return out


def phylogenetic_autocorrelation_test(
    result: SimulatedResiduals,
    correlation_matrix=None,
    distance_matrix=None,
    alternative: str = "two-sided",
) -> SimulationTestResult:
    """Moran's I test for phylogenetic signal in the residuals.

    Give either the phylogenetic correlation matrix (e.g. the Brownian-motion
    correlation of species, the shared branch length from the root scaled to
    1 on the diagonal; this matches R's ``ape::vcv(tree, corr=TRUE)``) or a
    patristic distance matrix (weights = 1 / distance). Rows must follow the
    order of the observations.
    """
    _check_alt(alternative)
    if correlation_matrix is not None:
        W = np.asarray(correlation_matrix, float)
    elif distance_matrix is not None:
        D = np.asarray(distance_matrix, float)
        off = ~np.eye(D.shape[0], dtype=bool)
        with np.errstate(divide="ignore"):
            W = np.where(off & (D > 0), 1.0 / np.where(D > 0, D, 1), 0.0)
    else:
        raise ValueError("provide correlation_matrix or distance_matrix")
    I, EI, sd, p = morans_i(result.scaled_residuals, W, alternative)
    return SimulationTestResult(
        "Moran's I test for phylogenetic autocorrelation",
        {"observed": I, "expected": EI, "sd": sd},
        p,
        alternative,
    )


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


def _dwtest(e: np.ndarray, alternative: str, exact=None):
    """Durbin-Watson test of residuals ``e`` of an intercept-only regression.

    Follows ``lmtest::dwtest(e ~ 1)``: exact p-value (eigenvalues of M A,
    Imhof integration) for n < 100, otherwise the normal approximation.
    ``alternative`` is "greater" (positive autocorrelation, DW small),
    "less" or "two-sided".
    """
    n = e.shape[0]
    X = np.ones((n, 1))
    res = e - e.mean()
    dw = float(np.sum(np.diff(res) ** 2) / np.sum(res**2))
    A = np.diag(np.r_[1.0, np.full(n - 2, 2.0), 1.0])
    idx = np.arange(n - 1)
    A[idx, idx + 1] = A[idx + 1, idx] = -1.0
    Q1 = np.linalg.inv(X.T @ X)
    k = X.shape[1]
    if exact is None:
        exact = n < 100
    pval = None
    if exact:
        M = np.eye(n) - X @ Q1 @ X.T
        ev = np.linalg.eigvals(M @ A)
        ev = np.sort(np.real(ev))[::-1][: n - k]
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


def temporal_autocorrelation_test(
    result: SimulatedResiduals,
    time,
    alternative: str = "two-sided",
    plot: bool = False,
) -> SimulationTestResult:
    """Durbin-Watson test for temporal autocorrelation, as DHARMa's
    ``testTemporalAutocorrelation()``.

    The scaled residuals are ordered by ``time`` and tested with the
    Durbin-Watson test of ``lmtest::dwtest(residuals ~ 1, order.by = time)``:
    an exact p-value for n < 100, otherwise the normal approximation.
    DW < 2 means positive autocorrelation; ``alternative="greater"`` tests for
    positive autocorrelation only, ``"less"`` for negative.

    Times must be unique. With several observations per time step, first
    aggregate with :func:`recalculate_residuals`.
    """
    _check_alt(alternative)
    time = np.asarray(time)
    if time.shape[0] != result.n:
        raise ValueError("time must have one value per residual")
    if np.unique(time).shape[0] != time.shape[0]:
        raise ValueError(
            "time values are not unique. Aggregate residuals per time step "
            "with recalculate_residuals(result, group=time) first."
        )
    order = np.argsort(time, kind="stable")
    r = np.asarray(result.scaled_residuals, float)[order]
    dw, p = _dwtest(r, alternative)
    out = SimulationTestResult("Durbin-Watson test", {"DW": dw}, p, alternative)
    if plot:
        from .plotting import temporal_residual_plot

        temporal_residual_plot(result, time, test=out)
    return out


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------


def residual_tests(result: SimulatedResiduals, plot: bool = True) -> Dict[str, SimulationTestResult]:
    """Run the standard tests: uniformity, dispersion and outliers.

    Returns a dict of :class:`SimulationTestResult`; prints a short summary.
    """
    out = {
        "uniformity": uniformity_test(result),
        "dispersion": dispersion_test(result),
        "outliers": outlier_test(result),
    }
    if result.integer_response:
        out["zero_inflation"] = zero_inflation_test(result)
    for t in out.values():
        print(t, end="\n\n")
    if plot:
        from .plotting import simulated_residual_plot

        simulated_residual_plot(result)
    return out
