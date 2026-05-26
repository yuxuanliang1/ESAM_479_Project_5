"""Matplotlib plotting utilities for the DMD experiments."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("results/matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike

from .cylinder import reshape_cylinder_snapshot


def _prepare_path(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _save(fig: plt.Figure, path: str | Path) -> None:
    fig.tight_layout()
    fig.savefig(_prepare_path(path), dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_eigs(mu: ArrayLike, title: str, path: str | Path) -> None:
    """Plot DMD eigenvalues and the unit circle."""

    eigvals = np.asarray(mu)
    theta = np.linspace(0.0, 2.0 * np.pi, 400)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot(np.cos(theta), np.sin(theta), "k--", linewidth=1.0, label="unit circle")
    ax.scatter(eigvals.real, eigvals.imag, s=28, color="#1f77b4", edgecolor="white", linewidth=0.4)
    ax.axhline(0.0, color="0.7", linewidth=0.8)
    ax.axvline(0.0, color="0.7", linewidth=0.8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    ax.set_xlabel(r"$\operatorname{Re}(\mu)$")
    ax.set_ylabel(r"$\operatorname{Im}(\mu)$")
    ax.legend(loc="best")
    _save(fig, path)


def plot_nls_heatmap(x: ArrayLike, t: ArrayLike, U: ArrayLike, title: str, path: str | Path) -> None:
    """Plot |u(x,t)|^2 for an NLS snapshot matrix."""

    x_arr = np.asarray(x)
    t_arr = np.asarray(t)
    intensity = np.abs(np.asarray(U)) ** 2
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    image = ax.imshow(
        intensity,
        origin="lower",
        aspect="auto",
        extent=[t_arr[0], t_arr[-1], x_arr[0], x_arr[-1]],
        cmap="viridis",
    )
    ax.set_title(title)
    ax.set_xlabel("time")
    ax.set_ylabel("x")
    fig.colorbar(image, ax=ax, label=r"$|u(x,t)|^2$")
    _save(fig, path)


def plot_nls_comparison(
    x: ArrayLike,
    t: ArrayLike,
    U_true: ArrayLike,
    U_dmd: ArrayLike,
    path: str | Path,
) -> None:
    """Plot true NLS intensity, DMD intensity, and absolute intensity error."""

    x_arr = np.asarray(x)
    t_arr = np.asarray(t)
    true_intensity = np.abs(np.asarray(U_true)) ** 2
    dmd_intensity = np.abs(np.asarray(U_dmd)) ** 2
    error = np.abs(true_intensity - dmd_intensity)
    titles = ["true", "DMD", "absolute error"]
    fields = [true_intensity, dmd_intensity, error]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), sharex=True, sharey=True)
    for ax, field, title in zip(axes, fields, titles):
        image = ax.imshow(
            field,
            origin="lower",
            aspect="auto",
            extent=[t_arr[0], t_arr[-1], x_arr[0], x_arr[-1]],
            cmap="viridis" if title != "absolute error" else "magma",
        )
        ax.set_title(title)
        ax.set_xlabel("time")
        ax.set_ylabel("x")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    _save(fig, path)


def plot_error_curve(times: ArrayLike, errors: ArrayLike, title: str, path: str | Path) -> None:
    """Plot relative prediction or reconstruction error over time."""

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(np.asarray(times), np.asarray(errors), marker="o", markersize=3.0, linewidth=1.4)
    ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel("time")
    ax.set_ylabel("relative error")
    ax.grid(True, which="both", linewidth=0.4, alpha=0.5)
    _save(fig, path)


def plot_nls_modes(x: ArrayLike, modes: ArrayLike, path: str | Path, max_modes: int = 6) -> None:
    """Plot magnitudes of leading NLS DMD modes."""

    x_arr = np.asarray(x)
    mode_arr = np.asarray(modes)
    count = min(max_modes, mode_arr.shape[1])
    fig, axes = plt.subplots(count, 1, figsize=(7.0, 1.8 * count), sharex=True)
    axes_arr = np.atleast_1d(axes)
    for j, ax in enumerate(axes_arr):
        ax.plot(x_arr, np.abs(mode_arr[:, j]), color="#1f77b4", linewidth=1.2)
        ax.set_ylabel(fr"$|\phi_{{{j + 1}}}|$")
        ax.grid(True, linewidth=0.3, alpha=0.4)
    axes_arr[0].set_title("NLS DMD mode magnitudes")
    axes_arr[-1].set_xlabel("x")
    _save(fig, path)


def plot_cylinder_snapshot(field: ArrayLike, path: str | Path, title: str) -> None:
    """Plot a cylinder vorticity field."""

    arr = np.real(np.asarray(field))
    fig, ax = plt.subplots(figsize=(4.8, 8.0))
    image = ax.imshow(arr.T, origin="lower", aspect="auto", cmap="RdBu_r")
    ax.set_title(title)
    ax.set_xlabel("x index")
    ax.set_ylabel("y index")
    fig.colorbar(image, ax=ax, label="vorticity")
    _save(fig, path)


def plot_cylinder_comparison(
    true_field: ArrayLike,
    pred_field: ArrayLike,
    error_field: ArrayLike,
    path: str | Path,
    title: str,
) -> None:
    """Plot true, DMD, and error cylinder fields."""

    fields = [np.real(true_field), np.real(pred_field), np.real(error_field)]
    labels = ["true", "DMD", "error"]
    cmaps = ["RdBu_r", "RdBu_r", "magma"]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 6.5), sharex=True, sharey=True)
    for ax, field, label, cmap in zip(axes, fields, labels, cmaps):
        image = ax.imshow(field.T, origin="lower", aspect="auto", cmap=cmap)
        ax.set_title(label)
        ax.set_xlabel("x index")
        ax.set_ylabel("y index")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title)
    _save(fig, path)


def plot_cylinder_modes(
    modes: ArrayLike,
    nx: int,
    ny: int,
    path: str | Path,
    max_modes: int = 6,
) -> None:
    """Plot magnitudes of leading cylinder DMD modes."""

    mode_arr = np.asarray(modes)
    count = min(max_modes, mode_arr.shape[1])
    cols = 3
    rows = int(np.ceil(count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10.5, 3.4 * rows), squeeze=False)
    for idx, ax in enumerate(axes.ravel()):
        if idx >= count:
            ax.axis("off")
            continue
        field = np.abs(reshape_cylinder_snapshot(mode_arr[:, idx], nx=nx, ny=ny))
        image = ax.imshow(field.T, origin="lower", aspect="auto", cmap="viridis")
        ax.set_title(fr"$|\phi_{{{idx + 1}}}|$")
        ax.set_xlabel("x index")
        ax.set_ylabel("y index")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Cylinder DMD mode magnitudes")
    _save(fig, path)
