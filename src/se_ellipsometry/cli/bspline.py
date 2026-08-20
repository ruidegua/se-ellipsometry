"""cli/bspline -- CLI: B-spline inversion of (Psi, Delta) for bare substrate.

v0.2.0: minimal viable CLI. Reads a CSV of (wavelength_nm, aoi_deg,
psi_deg, delta_deg), fits a B-spline model to the bare-substrate
dielectric function, writes JSON results + CSV with the inverted
(eps1, eps2) on the data grid.

Usage:
    python -m se_ellipsometry bspline --data synth.csv \\
        --out result.json --epsout eps.csv \\
        --n-knots 10 --max-nfev 500
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from se_ellipsometry.io.csv_io import read_se_csv
from se_ellipsometry.optics.se_bspline import (
    energy_eV_to_wavelength_nm,
    fit_bspline_epsilon,
    wavelength_nm_to_energy_eV,
)


def bspline_main(argv: list[str]) -> int:
    """CLI entry point for `python -m se_ellipsometry bspline`."""
    parser = argparse.ArgumentParser(
        prog="python -m se_ellipsometry bspline",
        description="B-spline inversion of (Psi, Delta) for a bare substrate.",
    )
    parser.add_argument(
        "--data", required=True, type=Path,
        help="Input CSV with (wavelength_nm, aoi_deg, psi_deg, delta_deg)",
    )
    parser.add_argument(
        "--out", default=None, type=Path,
        help="Optional JSON output path for the BSplineFitResult",
    )
    parser.add_argument(
        "--epsout", default=None, type=Path,
        help="Optional CSV path for the inverted (omega_eV, eps1, eps2) curve",
    )
    parser.add_argument(
        "--n-knots", default=10, type=int,
        help="Number of internal B-spline knots (default 10)",
    )
    parser.add_argument(
        "--degree", default=3, type=int,
        help="Spline degree (default 3, cubic)",
    )
    parser.add_argument(
        "--kk-weight", default=0.0, type=float,
        help="K-K regularization weight (default 0 = unconstrained)",
    )
    parser.add_argument(
        "--max-nfev", default=500, type=int,
        help="Maximum LM iterations (default 500)",
    )
    parser.add_argument(
        "--eps-inf", default=1.0, type=float,
        help="High-frequency dielectric limit (default 1.0)",
    )
    parser.add_argument(
        "--no-seed", action="store_true",
        help="Skip analytical pseudodielectric function as initial guess",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print optimizer progress",
    )
    args = parser.parse_args(argv)

    # Load data
    df = read_se_csv(args.data)
    wl_nm = df["wavelength_nm"].to_numpy() if "wavelength_nm" in df.columns else df.iloc[:, 0].to_numpy()
    aoi = df["aoi_deg"].to_numpy() if "aoi_deg" in df.columns else df.iloc[:, 1].to_numpy()
    psi = df["psi_deg"].to_numpy() if "psi_deg" in df.columns else df.iloc[:, 2].to_numpy()
    delta = df["delta_deg"].to_numpy() if "delta_deg" in df.columns else df.iloc[:, 3].to_numpy()
    omega_eV = wavelength_nm_to_energy_eV(wl_nm)

    result = fit_bspline_epsilon(
        psi, delta, aoi, omega_eV,
        n_internal_knots=args.n_knots,
        degree=args.degree,
        eps_inf=args.eps_inf,
        kk_weight=args.kk_weight,
        max_nfev=args.max_nfev,
        seed_from_inversion=not args.no_seed,
        verbose=args.verbose,
    )

    # Print summary
    print("=== B-spline Inversion Result ===")
    print(f"nfev: {result.nfev}, success: {result.success}")
    print(f"RMSE psi:   {result.rmse_psi:.4e} deg")
    print(f"RMSE delta: {result.rmse_delta:.4e} deg")
    print(f"chi2_red:   {result.chi2_red:.4e}")
    print(f"n_data: {result.n_data}, n_vary: {result.n_vary}, n_coeffs: {result.spline.n_coeffs}")
    if args.kk_weight > 0:
        print(f"K-K residual: {result.kk_residual:.4e}")
    print(f"Optimizer message: {result.message}")

    # Write JSON
    if args.out is not None:
        out = {
            "omega_eV": result.omega_eV.tolist(),
            "eps1_fit": result.eps1_fit.tolist(),
            "eps2_fit": result.eps2_fit.tolist(),
            "psi_fit": result.psi_fit.tolist(),
            "delta_fit": result.delta_fit.tolist(),
            "rmse_psi": result.rmse_psi,
            "rmse_delta": result.rmse_delta,
            "chi2_red": result.chi2_red,
            "n_data": result.n_data,
            "n_vary": result.n_vary,
            "nfev": result.nfev,
            "success": result.success,
            "message": result.message,
            "kk_residual": result.kk_residual,
            "kk_weight": args.kk_weight,
            "n_internal_knots": args.n_knots,
            "degree": args.degree,
            "eps_inf": args.eps_inf,
        }
        args.out.write_text(json.dumps(out, indent=2))
        print(f"Wrote {args.out}")

    # Write eps CSV
    if args.epsout is not None:
        import csv as csv_mod
        with args.epsout.open("w", newline="") as f:
            w = csv_mod.writer(f)
            w.writerow(["wavelength_nm", "omega_eV", "eps1", "eps2"])
            for i in range(len(result.omega_eV)):
                w.writerow([
                    float(energy_eV_to_wavelength_nm(result.omega_eV[i])),
                    float(result.omega_eV[i]),
                    float(result.eps1_fit[i]),
                    float(result.eps2_fit[i]),
                ])
        print(f"Wrote {args.epsout}")

    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(bspline_main(sys.argv[1:]))