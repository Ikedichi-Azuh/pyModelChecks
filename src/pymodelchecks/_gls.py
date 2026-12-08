"""Fitted error covariance of statsmodels GLS / GLSAR fits."""

import numpy as np


def _gls_covariance(res) -> np.ndarray:
    """Fitted error covariance (n x n) of a GLS or GLSAR fit."""
    model = res.model
    n = int(np.asarray(model.endog).shape[0])
    scale = float(res.scale)
    if type(model).__name__ == "GLSAR":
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
