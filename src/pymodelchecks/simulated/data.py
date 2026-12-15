"""Simulated example data for trying out residual diagnostics."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ._core import _as_rng


def example_data(
    sample_size: int = 100,
    intercept: float = 0.0,
    fixed_effects: Sequence[float] = (1.0,),
    quadratic_fixed_effects=None,
    num_groups: int = 10,
    random_effect_variance: float = 1.0,
    overdispersion: float = 0.0,
    family: str = "poisson",
    scale: float = 1.0,
    binomial_trials: int = 1,
    zero_inflation: float = 0.0,
    seed=None,
):
    """Simulate a data set from a generalized linear mixed model.

    Use it to see what the diagnostics look like for known problems such as
    overdispersion, a missing random effect, a missing quadratic term or
    zero-inflation.

    The linear predictor is::

        eta = intercept + sum(b_k * Environment_k) + sum(q_k * Environment_k**2)
              + group effect + observation-level noise

    where ``Environment_k ~ Uniform(-1, 1)``, the group effect is
    ``Normal(0, random_effect_variance)`` across ``num_groups`` groups, and the
    observation-level noise ``Normal(0, overdispersion)`` creates
    overdispersion (for Poisson and binomial data).

    Parameters
    ----------
    sample_size : int
    intercept : float
    fixed_effects : sequence of float
        One slope per environmental predictor.
    quadratic_fixed_effects : sequence of float, optional
        Quadratic effects, one per predictor.
    num_groups : int
        Number of levels of the random grouping factor.
    random_effect_variance : float
    overdispersion : float
        Standard deviation of the observation-level random effect on the
        linear predictor, as in DHARMa's createData: 0 (default) gives no
        overdispersion, larger values more. Must not be negative;
        example_data cannot produce underdispersion.
    family : {"poisson", "binomial", "gaussian"}
        The link is log, logit or identity.
    scale : float
        Residual standard deviation for the Gaussian family.
    binomial_trials : int
    zero_inflation : float
        Probability that an observation is set to zero.
    seed : int or numpy Generator, optional

    Returns
    -------
    pandas.DataFrame
        Columns ``ID``, ``observedResponse``, ``Environment1``, ...,
        ``group``, ``time``, ``x``, ``y`` (random coordinates).
    """
    import pandas as pd

    rng = _as_rng(seed)
    n = int(sample_size)
    fixed_effects = list(np.atleast_1d(fixed_effects))
    k = len(fixed_effects)
    env = rng.uniform(-1, 1, size=(n, k))
    eta = intercept + env @ np.asarray(fixed_effects, float)
    if quadratic_fixed_effects is not None:
        q = np.atleast_1d(np.asarray(quadratic_fixed_effects, float))
        if q.shape[0] != k:
            raise ValueError("need one quadratic effect per fixed effect")
        eta = eta + (env**2) @ q
    group = rng.integers(0, num_groups, size=n)
    group_effect = rng.normal(0, np.sqrt(random_effect_variance), num_groups)
    eta = eta + group_effect[group]
    if overdispersion < 0:
        raise ValueError("overdispersion is a standard deviation and cannot be negative")
    if overdispersion > 0:
        eta = eta + rng.normal(0, overdispersion, n)

    family = family.lower()
    if family == "poisson":
        y = rng.poisson(np.exp(eta)).astype(float)
    elif family == "binomial":
        p = 1.0 / (1.0 + np.exp(-eta))
        y = rng.binomial(binomial_trials, p).astype(float)
    elif family == "gaussian":
        y = eta + rng.normal(0, scale, n)
    else:
        raise ValueError("family must be 'poisson', 'binomial' or 'gaussian'")
    if zero_inflation > 0:
        y[rng.uniform(size=n) < zero_inflation] = 0.0

    data = {"ID": np.arange(1, n + 1), "observedResponse": y}
    for j in range(k):
        data[f"Environment{j + 1}"] = env[:, j]
    data["group"] = pd.Categorical(group)   # a factor, as in DHARMa
    data["time"] = np.arange(1, n + 1)
    data["x"] = rng.uniform(size=n)
    data["y"] = rng.uniform(size=n)
    df = pd.DataFrame(data)
    if family == "binomial" and binomial_trials > 1:
        df["trials"] = binomial_trials
    return df
