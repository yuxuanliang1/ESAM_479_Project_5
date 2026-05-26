"""Cylinder wake vorticity data loading and MATLAB-compatible reshaping."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.io import loadmat


COMMON_MAT_KEYS = ("U", "VORTALL", "vort", "vorticity", "Vorticity", "X")


def _validate_cylinder_matrix(A: ArrayLike, nx: int, ny: int) -> NDArray[np.complex128 | np.float64]:
    arr = np.asarray(A)
    expected_rows = nx * ny
    expected_cols = 151
    if arr.ndim != 2:
        raise ValueError(f"Cylinder data must be two-dimensional, got shape {arr.shape}.")
    if arr.shape == (expected_cols, expected_rows):
        arr = arr.T
    if arr.shape != (expected_rows, expected_cols):
        raise ValueError(
            f"Cylinder data must have shape {(expected_rows, expected_cols)} "
            f"or {(expected_cols, expected_rows)}, got {arr.shape}."
        )
    return arr


def _load_mat_array(path: Path, nx: int, ny: int) -> NDArray[np.complex128 | np.float64]:
    data = loadmat(path)
    for key in COMMON_MAT_KEYS:
        value = data.get(key)
        if value is not None and np.asarray(value).ndim == 2:
            try:
                return _validate_cylinder_matrix(value, nx, ny)
            except ValueError:
                pass

    expected_size = nx * ny * 151
    for key, value in data.items():
        if key.startswith("__"):
            continue
        arr = np.asarray(value)
        if arr.ndim == 2 and np.issubdtype(arr.dtype, np.number) and arr.size == expected_size:
            return _validate_cylinder_matrix(arr, nx, ny)

    raise ValueError(
        "Could not find a compatible cylinder matrix in the MAT file. "
        "Expected a numeric 2D array with shape 89351 x 151 or 151 x 89351."
    )


def load_cylinder_data(path: str | Path, nx: int = 199, ny: int = 449) -> NDArray[np.complex128 | np.float64]:
    """Load cylinder wake vorticity snapshots from .mat or .txt.

    Returns an array with shape ``(nx * ny, 151)``. If the input is stored as
    ``151 x 89351`` it is transposed automatically.
    """

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Cylinder data file not found: {p}. Place CYLINDER_ALL.mat, Vorticity.mat, "
            "or Vorticity.txt under data/raw, or pass its path with --data."
        )

    suffix = p.suffix.lower()
    if suffix == ".mat":
        arr = _load_mat_array(p, nx=nx, ny=ny)
    elif suffix in {".txt", ".dat", ".csv"}:
        delimiter = "," if suffix == ".csv" else None
        arr = np.loadtxt(p, delimiter=delimiter)
        arr = _validate_cylinder_matrix(arr, nx, ny)
    else:
        raise ValueError(f"Unsupported cylinder data extension {p.suffix!r}; use .mat, .txt, .dat, or .csv.")

    return arr


def reshape_cylinder_snapshot(
    vec: ArrayLike,
    nx: int = 199,
    ny: int = 449,
) -> NDArray[np.complex128 | np.float64]:
    """Reshape a vectorized snapshot using MATLAB column-major convention."""

    arr = np.asarray(vec)
    if arr.size != nx * ny:
        raise ValueError(f"Snapshot has {arr.size} entries, expected {nx * ny}.")
    return arr.reshape((nx, ny), order="F")

