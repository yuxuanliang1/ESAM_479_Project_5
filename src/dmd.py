"""Transparent Dynamic Mode Decomposition implementation.

The routines in this module follow the standard reduced DMD algorithm:
split a snapshot matrix into two time-shifted blocks, compute a reduced SVD,
form the small projected Koopman operator, solve its eigenvalue problem, and
use the resulting modes for reconstruction or prediction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


ComplexArray = NDArray[np.complex128]


@dataclass(frozen=True)
class DMDResult:
    """Container for a fitted DMD model."""

    eigvals_mu: ComplexArray
    eigvals_omega: ComplexArray
    modes: ComplexArray
    amplitudes: ComplexArray
    singular_values: NDArray[np.float64]
    rank: int
    dt: float

    def reconstruction(self, times: ArrayLike) -> ComplexArray:
        """Evaluate the fitted DMD expansion at the requested times."""

        return reconstruct_dmd(self, times)


def choose_rank_from_energy(singular_values: ArrayLike, threshold: float) -> int:
    """Choose the smallest rank whose cumulative squared singular value energy exceeds threshold."""

    s = np.asarray(singular_values, dtype=float)
    if s.ndim != 1 or s.size == 0:
        raise ValueError("singular_values must be a nonempty one-dimensional array.")
    if not (0.0 < threshold <= 1.0):
        raise ValueError("energy_threshold must lie in (0, 1].")

    energy = np.cumsum(s**2)
    total = energy[-1]
    if total <= 0:
        return 1
    return int(np.searchsorted(energy / total, threshold) + 1)


def _resolve_rank(
    singular_values: NDArray[np.float64],
    max_rank: int,
    rank: int | None,
    energy_threshold: float | None,
) -> int:
    if rank is not None and energy_threshold is not None:
        raise ValueError("Specify either rank or energy_threshold, not both.")
    if energy_threshold is not None:
        rank = choose_rank_from_energy(singular_values, energy_threshold)
    if rank is None:
        rank = max_rank
    if rank < 1:
        raise ValueError("rank must be at least 1.")
    if rank > max_rank:
        raise ValueError(f"rank={rank} exceeds the maximum possible rank {max_rank}.")
    return int(rank)


def fit_dmd(
    X: ArrayLike,
    dt: float,
    rank: int | None = None,
    energy_threshold: float | None = None,
    exact_modes: bool = False,
) -> DMDResult:
    """Fit projected or exact DMD to a snapshot matrix.

    Parameters
    ----------
    X:
        Snapshot matrix with shape ``(N, M)``. Columns are snapshots.
    dt:
        Time between consecutive snapshots.
    rank:
        Optional SVD truncation rank.
    energy_threshold:
        Optional cumulative energy threshold for rank selection.
    exact_modes:
        If false, use Kutz projected DMD modes ``Phi = U W``. If true, use
        exact DMD modes ``Phi = X2 V Sigma^{-1} W``.
    """

    X_arr = np.asarray(X, dtype=np.complex128)
    if X_arr.ndim != 2:
        raise ValueError("X must be a two-dimensional snapshot matrix.")
    if X_arr.shape[1] < 2:
        raise ValueError("X must contain at least two snapshots.")
    if dt <= 0:
        raise ValueError("dt must be positive.")

    X1 = X_arr[:, :-1]
    X2 = X_arr[:, 1:]

    U, s, Vh = np.linalg.svd(X1, full_matrices=False)
    sv_tol = np.finfo(float).eps * max(X1.shape) * (s[0] if s.size else 0.0)
    max_rank = int(np.sum(s > sv_tol))
    if max_rank < 1:
        raise ValueError("X1 has no nonzero singular values; DMD cannot be fit.")
    r = _resolve_rank(s, max_rank=max_rank, rank=rank, energy_threshold=energy_threshold)

    U_r = U[:, :r]
    s_r = s[:r]
    V_r = Vh.conj().T[:, :r]

    inv_sigma = np.diag(1.0 / s_r)
    A_tilde = U_r.conj().T @ X2 @ V_r @ inv_sigma
    eigvals_mu, W = np.linalg.eig(A_tilde)

    if exact_modes:
        modes = X2 @ V_r @ inv_sigma @ W
    else:
        modes = U_r @ W

    eigvals_omega = np.log(eigvals_mu) / dt
    amplitudes = np.linalg.pinv(modes) @ X_arr[:, 0]

    return DMDResult(
        eigvals_mu=eigvals_mu,
        eigvals_omega=eigvals_omega,
        modes=modes,
        amplitudes=amplitudes,
        singular_values=s,
        rank=r,
        dt=float(dt),
    )


def reconstruct_dmd(result: DMDResult, times: ArrayLike) -> ComplexArray:
    """Reconstruct or predict snapshots at times measured from the first snapshot."""

    t = np.asarray(times, dtype=float)
    if t.ndim != 1:
        raise ValueError("times must be one-dimensional.")

    time_dynamics = np.exp(np.outer(result.eigvals_omega, t)) * result.amplitudes[:, None]
    return result.modes @ time_dynamics
