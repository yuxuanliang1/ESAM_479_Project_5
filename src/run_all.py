"""Run all available DMD experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import run_cylinder, run_failure_study, run_nls


def _find_cylinder_data(user_path: str | None) -> Path | None:
    if user_path:
        p = Path(user_path)
        return p if p.exists() else None

    candidates = [
        Path("data/raw/CYLINDER_ALL.mat"),
        Path("data/raw/Vorticity.mat"),
        Path("data/raw/Vorticity.txt"),
        Path("Vorticity.mat"),
        Path("Vorticity.txt"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def run(args: argparse.Namespace) -> None:
    print("Running NLS experiment...")
    run_nls.run(
        argparse.Namespace(
            rank=args.nls_rank,
            energy_threshold=args.energy_threshold,
            exact_modes=args.exact_modes,
            slices=20,
            long_slices=args.long_slices,
            t_final=args.t_final,
            horizon_threshold=args.horizon_threshold,
            L=40.0,
            n=args.n,
            rtol=args.rtol,
            atol=args.atol,
        )
    )

    print("Running failure study...")
    run_failure_study.run(
        argparse.Namespace(
            snapshots=[16, 21, 31, 41],
            rank=args.nls_rank,
            energy_threshold=args.energy_threshold,
            exact_modes=args.exact_modes,
            noise=args.noise,
            noise_sigma=[0.01, 0.05],
            noise_snapshots=21,
            seed=479,
            t_final=args.t_final,
            long_slices=args.long_slices,
            horizon_threshold=args.horizon_threshold,
            unit_tol=1e-3,
            L=40.0,
            n=args.n,
            rtol=args.rtol,
            atol=args.atol,
        )
    )

    if args.skip_cylinder:
        print("Skipping cylinder experiment because --skip-cylinder was supplied.")
        return

    data_path = _find_cylinder_data(args.cylinder_data)
    if data_path is None:
        print(
            "Skipping cylinder experiment: no data file found. Place CYLINDER_ALL.mat, "
            "Vorticity.mat, or Vorticity.txt under data/raw, or pass --cylinder-data."
        )
        return

    print(f"Running cylinder experiment with {data_path}...")
    run_cylinder.run(
        argparse.Namespace(
            data=str(data_path),
            rank=args.cylinder_rank,
            energy_threshold=None,
            exact_modes=args.exact_modes,
            dt=args.cylinder_dt,
            train_snapshots=100,
            horizon_threshold=args.horizon_threshold,
            nx=199,
            ny=449,
            snapshot_indices=[0, 75, 150],
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cylinder-data", default=None, help="Optional path to cylinder data.")
    parser.add_argument("--skip-cylinder", action="store_true", help="Run only NLS and failure study.")
    parser.add_argument("--nls-rank", type=int, default=None, help="NLS rank. Default is M-1.")
    parser.add_argument("--cylinder-rank", type=int, default=21, help="Cylinder DMD rank.")
    parser.add_argument("--energy-threshold", type=float, default=None, help="NLS rank from cumulative SVD energy.")
    parser.add_argument("--exact-modes", action="store_true", help="Use exact DMD modes.")
    parser.add_argument("--noise", action="store_true", help="Include optional noise cases in failure study.")
    parser.add_argument("--t-final", type=float, default=100.0, help="NLS long prediction final time.")
    parser.add_argument("--long-slices", type=int, default=200, help="NLS long prediction slices.")
    parser.add_argument("--horizon-threshold", type=float, default=0.1, help="Prediction horizon threshold.")
    parser.add_argument("--cylinder-dt", type=float, default=0.2, help="Cylinder snapshot time step.")
    parser.add_argument("--n", type=int, default=512, help="NLS spatial grid size.")
    parser.add_argument("--rtol", type=float, default=1e-10, help="NLS integrator relative tolerance.")
    parser.add_argument("--atol", type=float, default=1e-12, help="NLS integrator absolute tolerance.")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()

