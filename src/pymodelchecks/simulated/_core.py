"""Core object and scaled-residual computation.

Scaled (quantile) residuals are computed with the probability integral
transform (PIT) using the empirical distribution of simulated responses:

* continuous response: r_i = P_sim(Y < y_i)
* integer response (randomized PIT): r_i = P_sim(Y < y_i) + U * P_sim(Y = y_i),
  with U ~ Uniform(0, 1)

If the model is correctly specified, the residuals are i.i.d. Uniform(0, 1),
regardless of the response distribution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


def _as_rng(seed) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def scaled_residuals(
    observed: np.ndarray,
    simulated: np.ndarray,
    integer_response: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Compute PIT residuals.

    Parameters
    ----------
    observed : (n,) array
    simulated : (n, n_sim) array
    integer_response : bool
        If True, use the randomized PIT for discrete data.
    rng : numpy Generator
    """
    observed = np.asarray(observed, dtype=float)
    simulated = np.asarray(simulated, dtype=float)
    below = (simulated < observed[:, None]).mean(axis=1)
    if integer_response:
        equal = (simulated == observed[:, None]).mean(axis=1)
        return below + rng.uniform(size=observed.shape[0]) * equal
    # Continuous: ties have probability zero, but simulated values can still
    # tie exactly (e.g. point masses); treat ties like the discrete case.
    equal = (simulated == observed[:, None]).mean(axis=1)
    if np.any(equal > 0):
        below = below + rng.uniform(size=observed.shape[0]) * equal
    return below


def rotate(observed, simulated, rotation):
    """Decorrelate observed and simulated responses.

    With error covariance ``S = L L'`` (Cholesky), multiplying the responses
    by ``L^-1`` turns correlated errors into independent ones. Residuals
    computed afterwards are independent under the model, so the usual tests
    apply. ``rotation`` is ``"empirical"`` (covariance estimated from the
    simulations) or an (n, n) covariance matrix.
    """
    from scipy.linalg import solve_triangular

    observed = np.asarray(observed, float)
    simulated = np.asarray(simulated, float)
    n = observed.shape[0]
    if isinstance(rotation, str):
        if rotation != "empirical":
            raise ValueError("rotation must be 'empirical' or a matrix")
        if simulated.shape[1] <= n:
            import warnings

            warnings.warn(
                "rotation='empirical' with n_sim <= n gives a poor covariance "
                "estimate; increase n_sim or pass the covariance matrix",
                stacklevel=3,
            )
        cov = np.cov(simulated) + 1e-10 * np.eye(n)
    else:
        cov = np.asarray(rotation, float)
        if cov.shape != (n, n):
            raise ValueError("rotation matrix must be n x n")
    L = np.linalg.cholesky(cov)
    obs_r = solve_triangular(L, observed, lower=True)
    sim_r = solve_triangular(L, simulated, lower=True)
    return obs_r, sim_r


@dataclass
class SimulatedResiduals:
    """Container for simulated, scaled residuals.

    Attributes
    ----------
    scaled_residuals : (n,) array of residuals in [0, 1]
    simulated_response : (n, n_sim) array of simulated responses
    observed_response : (n,) array
    fitted_predicted_response : (n,) array of model predictions (mean scale)
    integer_response : bool
    n_sim : int
    model : the fitted model object (None for external simulations)
    method : str
    """

    scaled_residuals: np.ndarray
    simulated_response: np.ndarray
    observed_response: np.ndarray
    fitted_predicted_response: np.ndarray
    integer_response: bool
    n_sim: int
    model: Any = None
    method: str = "PIT"
    seed: Any = None
    group: Optional[np.ndarray] = None
    info: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.observed_response.shape[0])

    def residuals(self, quantile_function=None) -> np.ndarray:
        """Return scaled residuals, optionally transformed.

        ``quantile_function`` may be ``"norm"`` (standard normal quantiles,
        with values at 0/1 clipped to the most extreme possible value given
        ``n_sim``) or any callable applied to the residuals.
        """
        r = self.scaled_residuals
        if quantile_function is None:
            return r.copy()
        if quantile_function == "norm":
            from scipy import stats

            eps = 1.0 / (self.n_sim + 1)
            return stats.norm.ppf(np.clip(r, eps / 2, 1 - eps / 2))
        return quantile_function(r)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        r = self.scaled_residuals
        head = ", ".join(f"{v:.3f}" for v in r[:8])
        more = " ..." if r.shape[0] > 8 else ""
        return (
            f"SimulatedResiduals(n={self.n}, n_sim={self.n_sim}, "
            f"integer_response={self.integer_response})\n"
            f"Scaled residual values: [{head}{more}]"
        )

    # convenience shortcuts ------------------------------------------------
    def plot(self, **kwargs):
        from .plotting import simulated_residual_plot

        return simulated_residual_plot(self, **kwargs)

    def summary(self, **kwargs):
        from .diagnostics import residual_tests

        return residual_tests(self, plot=False, **kwargs)


def create_simulated_residuals(
    simulated_response,
    observed_response,
    fitted_predicted_response=None,
    integer_response: Optional[bool] = None,
    seed=None,
    method: str = "PIT",
    rotation=None,
) -> SimulatedResiduals:
    """Create scaled residuals from externally simulated data.

    Use this for posterior predictive simulations from PyMC, Stan, NumPyro,
    or any other software.

    Parameters
    ----------
    simulated_response : array (n, n_sim)
        Simulated responses, one row per observation. An array of shape
        (n_sim, n) is accepted too and transposed when the shape makes that
        unambiguous (for example ``idata.posterior_predictive["y"]`` stacked
        over chains and draws).
    observed_response : array (n,)
    fitted_predicted_response : array (n,), optional
        Model predictions used for the x-axis of residual plots. Defaults to
        the row-wise median of the simulations.
    integer_response : bool, optional
        Use the randomized PIT for discrete data. Auto-detected if None.
    seed : int or Generator, optional
    rotation : None, "empirical" or array (n, n), optional
        For models with correlated errors (e.g. GLS, autoregressive or
        spatial models): decorrelate observed and simulated responses with
        the Cholesky factor of this covariance (``"empirical"`` estimates it
        from the simulations) before computing residuals. Only for
        continuous responses.
    """
    y = np.asarray(observed_response, dtype=float).ravel()
    sims = np.asarray(simulated_response, dtype=float)
    if sims.ndim != 2:
        raise ValueError("simulated_response must be a 2-D array")
    if sims.shape[0] != y.shape[0]:
        if sims.shape[1] == y.shape[0]:
            sims = sims.T
        else:
            raise ValueError(
                "simulated_response must have shape (n_obs, n_sim); got "
                f"{sims.shape} for {y.shape[0]} observations"
            )
    if np.any(~np.isfinite(sims)) or np.any(~np.isfinite(y)):
        raise ValueError("observed and simulated responses must be finite")
    if integer_response is None:
        integer_response = bool(
            np.all(np.mod(y, 1) == 0) and np.all(np.mod(sims, 1) == 0)
        )
    if fitted_predicted_response is None:
        fitted = np.median(sims, axis=1)
    else:
        fitted = np.asarray(fitted_predicted_response, dtype=float).ravel()
        if fitted.shape[0] != y.shape[0]:
            raise ValueError("fitted_predicted_response has wrong length")
    rng = _as_rng(seed)
    info = {}
    if rotation is not None:
        y, sims = rotate(y, sims, rotation)
        info["rotation"] = True
    res = scaled_residuals(y, sims, integer_response, rng)
    return SimulatedResiduals(
        scaled_residuals=res,
        simulated_response=sims,
        observed_response=y,
        fitted_predicted_response=fitted,
        integer_response=integer_response,
        n_sim=sims.shape[1],
        model=None,
        method=method,
        seed=seed,
        info=info,
    )


def recalculate_residuals(
    result: SimulatedResiduals, group, aggregate=np.sum, seed=None
) -> SimulatedResiduals:
    """Aggregate residuals by group (e.g. per site, per time step).

    Observed and simulated responses are aggregated within each group with
    ``aggregate`` (sum by default) and residuals are recomputed. This is the
    usual way to test for temporal autocorrelation when there are several
    observations per time point, or to check group-level misfit.
    """
    group = np.asarray(group)
    if group.shape[0] != result.n:
        raise ValueError("group must have one entry per observation")
    labels, inv = np.unique(group, return_inverse=True)
    k = labels.shape[0]
    obs = np.empty(k)
    sims = np.empty((k, result.n_sim))
    fit = np.empty(k)
    for j in range(k):
        m = inv == j
        obs[j] = aggregate(result.observed_response[m])
        sims[j] = aggregate(result.simulated_response[m], axis=0)
        fit[j] = aggregate(result.fitted_predicted_response[m])
    rng = _as_rng(seed if seed is not None else result.seed)
    res = scaled_residuals(obs, sims, result.integer_response, rng)
    return SimulatedResiduals(
        scaled_residuals=res,
        simulated_response=sims,
        observed_response=obs,
        fitted_predicted_response=fit,
        integer_response=result.integer_response,
        n_sim=result.n_sim,
        model=result.model,
        method=result.method,
        seed=result.seed,
        group=labels,
        info={**result.info, "aggregated": True},
    )
