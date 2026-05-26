"""Error and eigenvalue metrics for DMD experiments."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def relative_frobenius_error(X_true: ArrayLike, X_pred: ArrayLike) -> float:
    """Return ||X_true - X_pred||_F / ||X_true||_F."""

    true = np.asarray(X_true)
    pred = np.asarray(X_pred)
    if true.shape != pred.shape:
        raise ValueError(f"Shape mismatch: true {true.shape}, predicted {pred.shape}.")
    denom = np.linalg.norm(true)
    if denom == 0:
        return float(np.linalg.norm(true - pred))
    return float(np.linalg.norm(true - pred) / denom)


def relative_error_over_time(X_true: ArrayLike, X_pred: ArrayLike) -> NDArray[np.float64]:
    """Return columnwise relative 2-norm errors."""

    true = np.asarray(X_true)
    pred = np.asarray(X_pred)
    if true.shape != pred.shape:
        raise ValueError(f"Shape mismatch: true {true.shape}, predicted {pred.shape}.")
    numer = np.linalg.norm(true - pred, axis=0)
    denom = np.linalg.norm(true, axis=0)
    return np.divide(numer, denom, out=np.zeros_like(numer, dtype=float), where=denom > 0)


def prediction_horizon(times: ArrayLike, errors: ArrayLike, threshold: float = 0.1) -> float:
    """Return the first time whose relative error exceeds ``threshold``.

    If the threshold is never exceeded, the last supplied time is returned.
    """

    t = np.asarray(times, dtype=float)
    e = np.asarray(errors, dtype=float)
    if t.ndim != 1 or e.ndim != 1 or t.size != e.size:
        raise ValueError("times and errors must be one-dimensional arrays of the same length.")
    idx = np.flatnonzero(e > threshold)
    return float(t[idx[0]] if idx.size else t[-1])


def eigenvalue_summary(mu: ArrayLike, tol: float = 1e-3) -> dict[str, float | int]:
    """Summarize discrete DMD eigenvalue magnitudes relative to the unit circle."""

    eigvals = np.asarray(mu)
    if eigvals.ndim != 1:
        raise ValueError("mu must be one-dimensional.")
    mag = np.abs(eigvals)
    return {
        "max_abs_mu": float(np.max(mag)) if mag.size else 0.0,
        "min_abs_mu": float(np.min(mag)) if mag.size else 0.0,
        "num_outside_unit": int(np.sum(mag > 1.0 + tol)),
        "num_inside_unit": int(np.sum(mag < 1.0 - tol)),
        "num_near_unit": int(np.sum(np.abs(mag - 1.0) <= tol)),
    }

