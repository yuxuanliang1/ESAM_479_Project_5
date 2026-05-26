"""Run the NLS DMD experiment."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .dmd import fit_dmd
from .metrics import eigenvalue_summary, prediction_horizon, relative_error_over_time, relative_frobenius_error
from .nls import generate_nls_data
from .plotting import (
    plot_eigs,
    plot_error_curve,
    plot_nls_comparison,
    plot_nls_heatmap,
    plot_nls_modes,
)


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


def run(args: argparse.Namespace) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    t_train = np.linspace(0.0, 2.0 * np.pi, args.slices + 1)
    x, t, X = generate_nls_data(L=args.L, n=args.n, t_eval=t_train, rtol=args.rtol, atol=args.atol)
    dt = float(t[1] - t[0])

    result = fit_dmd(
        X,
        dt=dt,
        rank=args.rank,
        energy_threshold=args.energy_threshold,
        exact_modes=args.exact_modes,
    )
    X_train_dmd = result.reconstruction(t - t[0])
    train_errors = relative_error_over_time(X, X_train_dmd)
    train_error = relative_frobenius_error(X, X_train_dmd)

    t_long = np.linspace(0.0, args.t_final, args.long_slices + 1)
    _, _, X_long = generate_nls_data(L=args.L, n=args.n, t_eval=t_long, rtol=args.rtol, atol=args.atol)
    X_long_dmd = result.reconstruction(t_long - t_long[0])
    long_errors = relative_error_over_time(X_long, X_long_dmd)
    horizon = prediction_horizon(t_long, long_errors, threshold=args.horizon_threshold)

    plot_nls_heatmap(x, t, X, "NLS true training intensity", FIG_DIR / "nls_true_training.png")
    plot_nls_comparison(x, t, X, X_train_dmd, FIG_DIR / "nls_training_comparison.png")
    plot_nls_comparison(x, t_long, X_long, X_long_dmd, FIG_DIR / "nls_long_prediction_comparison.png")
    plot_error_curve(t, train_errors, "NLS training relative error", FIG_DIR / "nls_training_error.png")
    plot_error_curve(t_long, long_errors, "NLS long-time prediction relative error", FIG_DIR / "nls_prediction_error.png")
    plot_eigs(result.eigvals_mu, "NLS DMD eigenvalues", FIG_DIR / "nls_eigenvalues.png")
    plot_nls_modes(x, result.modes, FIG_DIR / "nls_modes.png")

    eig_summary = eigenvalue_summary(result.eigvals_mu)
    rows = [
        {
            "rank": result.rank,
            "dt": f"{dt:.6g}",
            "training_error": f"{train_error:.6e}",
            "prediction_horizon": f"{horizon:.6g}",
            "max_abs_mu": f"{eig_summary['max_abs_mu']:.6g}",
            "outside_unit": eig_summary["num_outside_unit"],
        }
    ]
    _write_summary(TABLE_DIR / "nls_summary.csv", rows)
    _write_latex_table(
        TABLE_DIR / "nls_summary.tex",
        rows,
        caption="Summary of the NLS DMD experiment.",
        label="tab:nls-summary",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, default=None, help="SVD truncation rank. Default is M-1.")
    parser.add_argument("--energy-threshold", type=float, default=None, help="Rank from cumulative SVD energy.")
    parser.add_argument("--exact-modes", action="store_true", help="Use exact DMD modes instead of projected modes.")
    parser.add_argument("--slices", type=int, default=20, help="Training time slices, so M=slices+1 snapshots.")
    parser.add_argument("--long-slices", type=int, default=200, help="Long prediction slices.")
    parser.add_argument("--t-final", type=float, default=100.0, help="Final time for long prediction comparison.")
    parser.add_argument("--horizon-threshold", type=float, default=0.1, help="Relative error threshold for horizon.")
    parser.add_argument("--L", type=float, default=40.0, help="Spatial domain length.")
    parser.add_argument("--n", type=int, default=512, help="Number of Fourier grid points.")
    parser.add_argument("--rtol", type=float, default=1e-10, help="NLS integrator relative tolerance.")
    parser.add_argument("--atol", type=float, default=1e-12, help="NLS integrator absolute tolerance.")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
