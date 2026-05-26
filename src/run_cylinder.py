"""Run the cylinder wake DMD experiment."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .cylinder import load_cylinder_data, reshape_cylinder_snapshot
from .dmd import fit_dmd
from .metrics import eigenvalue_summary, prediction_horizon, relative_error_over_time, relative_frobenius_error
from .plotting import (
    plot_cylinder_comparison,
    plot_cylinder_modes,
    plot_cylinder_snapshot,
    plot_eigs,
    plot_error_curve,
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

    try:
        X = load_cylinder_data(args.data, nx=args.nx, ny=args.ny)
    except FileNotFoundError as exc:
        print(exc)
        return

    if args.train_snapshots < 2 or args.train_snapshots > X.shape[1]:
        raise ValueError(f"--train-snapshots must be between 2 and {X.shape[1]}.")

    X_train = X[:, : args.train_snapshots]
    times = args.dt * np.arange(X.shape[1])
    train_times = times[: args.train_snapshots]

    result = fit_dmd(
        X_train,
        dt=args.dt,
        rank=21 if args.rank is None and args.energy_threshold is None else args.rank,
        energy_threshold=args.energy_threshold,
        exact_modes=args.exact_modes,
    )
    X_dmd = result.reconstruction(times - times[0])
    X_train_dmd = X_dmd[:, : args.train_snapshots]

    all_errors = relative_error_over_time(X, X_dmd)
    train_error = relative_frobenius_error(X_train, X_train_dmd)
    all_error = relative_frobenius_error(X, X_dmd)
    horizon = prediction_horizon(times, all_errors, threshold=args.horizon_threshold)

    plot_error_curve(times, all_errors, "Cylinder relative error over time", FIG_DIR / "cylinder_prediction_error.png")
    plot_eigs(result.eigvals_mu, "Cylinder DMD eigenvalues", FIG_DIR / "cylinder_eigenvalues.png")
    plot_cylinder_modes(result.modes, args.nx, args.ny, FIG_DIR / "cylinder_modes.png")

    for idx in args.snapshot_indices:
        if idx < 0 or idx >= X.shape[1]:
            raise ValueError(f"Snapshot index {idx} is outside 0..{X.shape[1] - 1}.")
        true_field = reshape_cylinder_snapshot(X[:, idx], args.nx, args.ny)
        pred_field = reshape_cylinder_snapshot(X_dmd[:, idx], args.nx, args.ny)
        err_field = true_field - pred_field
        plot_cylinder_snapshot(true_field, FIG_DIR / f"cylinder_true_{idx:03d}.png", f"Cylinder true snapshot {idx}")
        plot_cylinder_comparison(
            true_field,
            pred_field,
            err_field,
            FIG_DIR / f"cylinder_comparison_{idx:03d}.png",
            f"Cylinder snapshot {idx}",
        )

    eig_summary = eigenvalue_summary(result.eigvals_mu)
    rows = [
        {
            "rank": result.rank,
            "dt": f"{args.dt:.6g}",
            "train_snapshots": args.train_snapshots,
            "training_error": f"{train_error:.6e}",
            "all_error": f"{all_error:.6e}",
            "prediction_horizon": f"{horizon:.6g}",
            "max_abs_mu": f"{eig_summary['max_abs_mu']:.6g}",
            "outside_unit": eig_summary["num_outside_unit"],
        }
    ]
    _write_summary(TABLE_DIR / "cylinder_summary.csv", rows)
    _write_latex_table(
        TABLE_DIR / "cylinder_summary.tex",
        rows,
        caption="Summary of the cylinder wake DMD experiment.",
        label="tab:cylinder-summary",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Path to cylinder .mat or .txt data.")
    parser.add_argument("--rank", type=int, default=None, help="SVD truncation rank. Default is 21.")
    parser.add_argument("--energy-threshold", type=float, default=None, help="Rank from cumulative SVD energy.")
    parser.add_argument("--exact-modes", action="store_true", help="Use exact DMD modes instead of projected modes.")
    parser.add_argument("--dt", type=float, default=0.2, help="Time step between snapshots; configure for your data.")
    parser.add_argument("--train-snapshots", type=int, default=100, help="Number of snapshots used for fitting.")
    parser.add_argument("--horizon-threshold", type=float, default=0.1, help="Relative error threshold for horizon.")
    parser.add_argument("--nx", type=int, default=199, help="Cylinder grid points in x.")
    parser.add_argument("--ny", type=int, default=449, help="Cylinder grid points in y.")
    parser.add_argument("--snapshot-indices", type=int, nargs="+", default=[0, 75, 150], help="Snapshots to plot.")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
