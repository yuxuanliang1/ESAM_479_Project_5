"""Run NLS temporal undersampling and optional noise failure studies."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .dmd import fit_dmd
from .metrics import eigenvalue_summary, prediction_horizon, relative_error_over_time, relative_frobenius_error
from .nls import generate_nls_data
from .plotting import plot_eigs, plot_error_curve, plot_nls_comparison


FIG_DIR = Path("results/figures")
TABLE_DIR = Path("results/tables")


def _write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_latex_table(path: Path, rows: list[dict[str, object]], caption: str, label: str) -> None:
    del caption, label
    columns = list(rows[0].keys())
    with path.open("w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{" + "l" * len(columns) + "}\n\\toprule\n")
        f.write(" & ".join(columns).replace("_", "\\_") + " \\\\\n\\midrule\n")
        for row in rows:
            f.write(" & ".join(str(row[c]) for c in columns) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def _add_complex_noise(X: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    scale = float(np.std(np.abs(X)))
    noise = (rng.standard_normal(X.shape) + 1j * rng.standard_normal(X.shape)) / np.sqrt(2.0)
    return X + sigma * scale * noise


def _fit_and_score(
    X_train: np.ndarray,
    X_long: np.ndarray,
    t_train: np.ndarray,
    t_long: np.ndarray,
    rank: int | None,
    energy_threshold: float | None,
    exact_modes: bool,
    horizon_threshold: float,
) -> tuple[object, float, np.ndarray, float]:
    dt = float(t_train[1] - t_train[0])
    result = fit_dmd(
        X_train,
        dt=dt,
        rank=rank,
        energy_threshold=energy_threshold,
        exact_modes=exact_modes,
    )
    X_train_dmd = result.reconstruction(t_train - t_train[0])
    X_long_dmd = result.reconstruction(t_long - t_long[0])
    training_error = relative_frobenius_error(X_train, X_train_dmd)
    long_errors = relative_error_over_time(X_long, X_long_dmd)
    horizon = prediction_horizon(t_long, long_errors, threshold=horizon_threshold)
    return result, training_error, long_errors, horizon


def run(args: argparse.Namespace) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    t_long = np.linspace(0.0, args.t_final, args.long_slices + 1)
    x_long, _, X_long = generate_nls_data(L=args.L, n=args.n, t_eval=t_long, rtol=args.rtol, atol=args.atol)

    rows: list[dict[str, object]] = []
    for M in args.snapshots:
        if M < 2:
            raise ValueError("All snapshot counts must be at least 2.")
        t_train = np.linspace(0.0, 2.0 * np.pi, M)
        x, _, X_train = generate_nls_data(L=args.L, n=args.n, t_eval=t_train, rtol=args.rtol, atol=args.atol)

        result, training_error, long_errors, horizon = _fit_and_score(
            X_train=X_train,
            X_long=X_long,
            t_train=t_train,
            t_long=t_long,
            rank=args.rank,
            energy_threshold=args.energy_threshold,
            exact_modes=args.exact_modes,
            horizon_threshold=args.horizon_threshold,
        )
        X_long_dmd = result.reconstruction(t_long - t_long[0])
        summary = eigenvalue_summary(result.eigvals_mu, tol=args.unit_tol)
        rows.append(
            {
                "case": f"M={M}",
                "M": M,
                "rank": result.rank,
                "max_abs_mu": f"{summary['max_abs_mu']:.6g}",
                "outside_unit": summary["num_outside_unit"],
                "training_error": f"{training_error:.6e}",
                "prediction_horizon": f"{horizon:.6g}",
            }
        )
        plot_eigs(result.eigvals_mu, f"NLS eigenvalues, M={M}", FIG_DIR / f"failure_eigs_M{M}.png")
        plot_error_curve(t_long, long_errors, f"NLS prediction error, M={M}", FIG_DIR / f"failure_error_M{M}.png")
        plot_nls_comparison(x_long, t_long, X_long, X_long_dmd, FIG_DIR / f"failure_prediction_M{M}.png")

    if args.noise:
        rng = np.random.default_rng(args.seed)
        M_noise = args.noise_snapshots
        t_train = np.linspace(0.0, 2.0 * np.pi, M_noise)
        _, _, X_clean = generate_nls_data(L=args.L, n=args.n, t_eval=t_train, rtol=args.rtol, atol=args.atol)
        for sigma in args.noise_sigma:
            X_noisy = _add_complex_noise(X_clean, sigma=sigma, rng=rng)
            result, training_error, long_errors, horizon = _fit_and_score(
                X_train=X_noisy,
                X_long=X_long,
                t_train=t_train,
                t_long=t_long,
                rank=args.rank,
                energy_threshold=args.energy_threshold,
                exact_modes=args.exact_modes,
                horizon_threshold=args.horizon_threshold,
            )
            summary = eigenvalue_summary(result.eigvals_mu, tol=args.unit_tol)
            rows.append(
                {
                    "case": f"noise sigma={sigma:g}",
                    "M": M_noise,
                    "rank": result.rank,
                    "max_abs_mu": f"{summary['max_abs_mu']:.6g}",
                    "outside_unit": summary["num_outside_unit"],
                    "training_error": f"{training_error:.6e}",
                    "prediction_horizon": f"{horizon:.6g}",
                }
            )
            plot_eigs(result.eigvals_mu, f"NLS eigenvalues, noise sigma={sigma:g}", FIG_DIR / f"failure_eigs_noise_{sigma:g}.png")
            plot_error_curve(
                t_long,
                long_errors,
                f"NLS prediction error, noise sigma={sigma:g}",
                FIG_DIR / f"failure_error_noise_{sigma:g}.png",
            )

    _write_summary(TABLE_DIR / "failure_study.csv", rows)
    _write_latex_table(
        TABLE_DIR / "failure_study.tex",
        rows,
        caption="Temporal undersampling and noise failure study for NLS DMD.",
        label="tab:failure-study",
    )
    _write_latex_table(
        TABLE_DIR / "failure_summary.tex",
        rows,
        caption="Temporal undersampling failure study for NLS DMD.",
        label="tab:failure-summary",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=int, nargs="+", default=[16, 21, 31, 41], help="Snapshot counts M.")
    parser.add_argument("--rank", type=int, default=None, help="SVD truncation rank. Default is M-1.")
    parser.add_argument("--energy-threshold", type=float, default=None, help="Rank from cumulative SVD energy.")
    parser.add_argument("--exact-modes", action="store_true", help="Use exact DMD modes instead of projected modes.")
    parser.add_argument("--noise", action="store_true", help="Run additive Gaussian noise experiments.")
    parser.add_argument("--noise-sigma", type=float, nargs="+", default=[0.01, 0.05], help="Noise levels.")
    parser.add_argument("--noise-snapshots", type=int, default=21, help="Snapshot count for noise experiments.")
    parser.add_argument("--seed", type=int, default=479, help="Random seed for noise experiments.")
    parser.add_argument("--t-final", type=float, default=100.0, help="Final time for long prediction comparison.")
    parser.add_argument("--long-slices", type=int, default=200, help="Long prediction slices.")
    parser.add_argument("--horizon-threshold", type=float, default=0.1, help="Relative error threshold for horizon.")
    parser.add_argument("--unit-tol", type=float, default=1e-3, help="Tolerance for counting eigenvalues outside unit circle.")
    parser.add_argument("--L", type=float, default=40.0, help="Spatial domain length.")
    parser.add_argument("--n", type=int, default=512, help="Number of Fourier grid points.")
    parser.add_argument("--rtol", type=float, default=1e-10, help="NLS integrator relative tolerance.")
    parser.add_argument("--atol", type=float, default=1e-12, help="NLS integrator absolute tolerance.")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
