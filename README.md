# Dynamic Mode Decomposition Course Project

This repository contains a compact Python implementation of Dynamic Mode Decomposition (DMD) and applies it to two benchmark systems:

1. The focusing nonlinear Schrodinger equation (NLS)

   ```text
   i u_t + 1/2 u_xx + |u|^2 u = 0,
   u(x, 0) = 2 sech(x).
   ```

2. Cylinder wake vorticity data at Reynolds number 100.

The goal is to keep the numerical method transparent: the DMD algorithm is implemented directly from the reduced SVD formulation, and the experiment scripts generate figures and summary tables under `results/`.

## Repository Layout

```text
dmd_project/
  README.md
  requirements.txt
  src/
    __init__.py
    dmd.py
    nls.py
    cylinder.py
    plotting.py
    metrics.py
    run_nls.py
    run_cylinder.py
    run_failure_study.py
    run_all.py
  data/
    raw/
      .gitkeep
  results/
    figures/
      .gitkeep
    tables/
      .gitkeep
```

The root directory may also contain the original cylinder files, such as `Vorticity.mat` or `Vorticity.txt`. The scripts can use those files directly when passed with `--data`.

## Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

On macOS/Linux, activate the environment with:

```bash
source .venv/bin/activate
```

## DMD Implementation

For a snapshot matrix `X` with shape `(N, M)`, the code forms

```python
X1 = X[:, :-1]
X2 = X[:, 1:]
```

It computes the reduced SVD

```text
X1 = U Sigma V*
```

and constructs the reduced Koopman approximation

```text
A_tilde = U* X2 V Sigma^{-1}.
```

After solving the reduced eigenvalue problem, the default projected DMD modes are

```text
Phi = U W.
```

Exact DMD modes can be requested with `--exact-modes`. Continuous-time eigenvalues are computed as

```text
omega = log(mu) / dt,
```

and reconstructions use

```text
x_DMD(t) = Phi diag(exp(omega t)) b.
```

Rank truncation is controlled with either `--rank` or `--energy-threshold`.

## NLS Experiment

The NLS script generates complex-valued snapshots using a Fourier spectral spatial discretization and `scipy.integrate.solve_ivp`.

Default settings:

- Domain length: `L = 40`
- Grid points: `n = 512`
- Spatial grid: `[-20, 20)`
- Training interval: `[0, 2*pi]`
- Default snapshots: `M = 21`

Run:

```powershell
python -m src.run_nls
```

Useful variants:

```powershell
python -m src.run_nls --rank 12
python -m src.run_nls --energy-threshold 0.999
python -m src.run_nls --exact-modes
```

Outputs include NLS intensity plots, DMD reconstructions, eigenvalue plots, mode plots, prediction error curves, and summary tables.

## Cylinder Wake Experiment

The cylinder loader supports `.mat`, `.txt`, `.dat`, and `.csv` files. The expected data matrix shape is:

```text
89351 x 151
```

If a file is stored as `151 x 89351`, it is transposed automatically. For `.mat` files, common variable names such as `U`, `VORTALL`, `vort`, `vorticity`, and `Vorticity` are detected.

Each vectorized snapshot is reshaped with MATLAB-compatible column-major ordering:

```python
field = vector.reshape((199, 449), order="F")
```

The script does not download cylinder data. Place the data under `data/raw/` or pass the path explicitly.

Example:

```powershell
python -m src.run_cylinder --data Vorticity.mat --rank 21 --dt 0.2
```

or:

```powershell
python -m src.run_cylinder --data data/raw/CYLINDER_ALL.mat --rank 21 --dt 0.2
```

The default fit trains on the first 100 snapshots and reconstructs or predicts all 151 snapshots.

## Failure Study

The main failure study tests temporal undersampling on the NLS system. It repeats the DMD experiment with different numbers of snapshots over the same interval `[0, 2*pi]`:

```text
M = 16, 21, 31, 41
```

For each case, the script records:

- maximum `|mu|`
- number of eigenvalues outside the unit circle
- relative training error
- prediction horizon

Run:

```powershell
python -m src.run_failure_study
```

To include optional additive Gaussian noise cases:

```powershell
python -m src.run_failure_study --noise
```

## Run Everything

Run all available experiments:

```powershell
python -m src.run_all --cylinder-data Vorticity.mat
```

If cylinder data is unavailable, skip it:

```powershell
python -m src.run_all --skip-cylinder
```

If no cylinder data path is supplied and no known local file is found, `run_all.py` skips the cylinder experiment gracefully and still runs the NLS and failure-study experiments.

## Results

Generated figures are saved in:

```text
results/figures/
```

Generated tables are saved in:

```text
results/tables/
```

Existing result files in this repository include NLS plots, cylinder wake plots, eigenvalue plots, DMD mode plots, prediction error curves, and CSV/LaTeX summary tables.
