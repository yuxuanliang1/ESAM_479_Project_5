"""Fourier spectral generator for the focusing nonlinear Schrodinger equation."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp


def sech(x: ArrayLike) -> NDArray[np.float64]:
    """Return hyperbolic secant of ``x``."""

    return 1.0 / np.cosh(np.asarray(x, dtype=float))


def nls_rhs(t: float, ut: NDArray[np.complex128], k: NDArray[np.float64]) -> NDArray[np.complex128]:
    """Fourier-space RHS for i u_t + 0.5 u_xx + |u|^2 u = 0.

    The state ``ut`` stores Fourier coefficients of ``u``. With
    ``u_t = 0.5 i u_xx + i |u|^2 u`` and ``u_xx = ifft(-k^2 * fft(u))``,
    the transformed RHS is ``0.5 i (-k^2) ut + i fft(|u|^2 u)``.
    """

    del t
    u = np.fft.ifft(ut)
    nonlinear = np.abs(u) ** 2 * u
    return 0.5j * (-(k**2)) * ut + 1j * np.fft.fft(nonlinear)


def generate_nls_data(
    L: float = 40.0,
    n: int = 512,
    t_eval: ArrayLike | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.complex128]]:
    """Generate NLS snapshots with Kutz Chapter 20-style discretization.

    Returns ``(x, t, X)`` where ``X`` has shape ``(n, M)`` and columns are
    complex-valued physical-space snapshots ``u(x, t_j)``.
    """

    if n < 2:
        raise ValueError("n must be at least 2.")
    if L <= 0:
        raise ValueError("L must be positive.")

    if t_eval is None:
        t_eval_arr = np.linspace(0.0, 2.0 * np.pi, 21)
    else:
        t_eval_arr = np.asarray(t_eval, dtype=float)
    if t_eval_arr.ndim != 1 or t_eval_arr.size < 2:
        raise ValueError("t_eval must contain at least two time values.")
    if np.any(np.diff(t_eval_arr) < 0):
        raise ValueError("t_eval must be sorted in increasing order.")

    x = np.linspace(-L / 2.0, L / 2.0, n, endpoint=False)
    dx = L / n
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)

    u0 = 2.0 * sech(x).astype(np.complex128)
    u0_hat = np.fft.fft(u0)

    sol = solve_ivp(
        fun=lambda tt, yy: nls_rhs(tt, yy, k),
        t_span=(float(t_eval_arr[0]), float(t_eval_arr[-1])),
        y0=u0_hat,
        t_eval=t_eval_arr,
        rtol=rtol,
        atol=atol,
        method="DOP853",
    )
    if not sol.success:
        raise RuntimeError(f"NLS integration failed: {sol.message}")

    X = np.fft.ifft(sol.y, axis=0)
    return x, t_eval_arr, X.astype(np.complex128)

