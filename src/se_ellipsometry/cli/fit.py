"""cli/fit -- CLI: fit a (Psi, Delta) CSV against a structure YAML.

Phase 6: minimal viable CLI. Reads measured data + a structure YAML,
runs multi-start fit, prints summary table, writes JSON results.

Usage:
    python -m se_ellipsometry fit --data synth.csv --stack initial.yaml \\
        --out result.json --n-starts 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from se_ellipsometry.cli.gen import _build_structure_from_yaml
from se_ellipsometry.fitting import fit, fit_de
from se_ellipsometry.io.csv_io import read_se_csv


def fit_main(argv: list[str]) -> int:
    """CLI entry point for `python -m se_ellipsometry fit`."""
    parser = argparse.ArgumentParser(
        prog="python -m se_ellipsometry fit",
        description="Fit a (Psi, Delta) CSV against a multi-layer structure YAML.",
    )
    parser.add_argument(
        "--data", required=True, type=Path,
        help="Input CSV with (wavelength_nm, aoi_deg, psi_deg, delta_deg)",
    )
    parser.add_argument(
        "--stack", required=True, type=Path,
        help="YAML file with the initial model",
    )
    parser.add_argument(
        "--out", default=None, type=Path,
        help="Optional JSON output path for the FitResult",
    )
    parser.add_argument(
        "--n-starts", default=5, type=int,
        help="Number of multi-start perturbations (default 5)",
    )
    parser.add_argument(
        "--max-nfev", default=300, type=int,
        help="Maximum function evaluations per start (default 300)",
    )
    parser.add_argument(
        "--method", choices=["lsq", "de"], default="lsq",
        help="Optimizer: lsq (multi-start least-squares, default) or de (DE)",
    )
    parser.add_argument(
        "--de-maxis", default=200, type=int, help="DE maxiter (only with --method de)",
    )
    parser.add_argument(
        "--de-popsize", default=15, type=int, help="DE popsize (only with --method de)",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Suppress progress output",
    )
    args = parser.parse_args(argv)

    # Load data
    if not args.data.exists():
        print(f"ERROR: data file not found: {args.data}", file=sys.stderr)
        return 2
    df = read_se_csv(args.data)
    wl = df["wavelength_nm"].to_numpy()
    psi_meas = df["psi_deg"].to_numpy()
    delta_meas = df["delta_deg"].to_numpy()
    aoi_val = float(df["aoi_deg"].iloc[0]) if "aoi_deg" in df.columns else 70.0
    if not args.quiet:
        print(f"Loaded {len(wl)} points from {args.data}")
        print(f"  AOI: {aoi_val}, wl: {wl.min():.1f}..{wl.max():.1f} nm")

    # Load + build structure
    spec = yaml.safe_load(args.stack.read_text(encoding="utf-8"))
    structure = _build_structure_from_yaml(spec)
    n_varying = len(structure.varying_parameters())
    if not args.quiet:
        print(f"Model: {n_varying} varying parameters")

    # Fit
    if args.method == "lsq":
        result = fit(
            structure, wl, psi_meas, delta_meas, aoi_val,
            n_starts=args.n_starts, max_nfev=args.max_nfev,
        )
    else:
        result = fit_de(
            structure, wl, psi_meas, delta_meas, aoi_val,
            maxiter=args.de_maxis, popsize=args.de_popsize,
        )

    # Print summary
    if not args.quiet:
        print(f"\nRMSE Psi:   {result.rmse_psi:.4e} deg")
        print(f"RMSE Delta: {result.rmse_delta:.4e} deg")
        print(f"chi2_red:   {result.chi2_red:.4e}")
        print(f"Nfev: {result.nfev}, Nvary: {result.n_vary}, Ndata: {result.n_data}")
        print(f"Verdict: {result.verdict}")
        print("Parameters:")
        for p in result.param_info:
            print(f"  {p['name']:>30s} = {p['value']:.6g}")

    # Save JSON
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "verdict": result.verdict,
            "rmse_psi": result.rmse_psi,
            "rmse_delta": result.rmse_delta,
            "chi2_red": result.chi2_red,
            "n_data": result.n_data,
            "n_vary": result.n_vary,
            "dof": result.dof,
            "nfev": result.nfev,
            "status": result.status,
            "method": args.method,
            "n_starts": args.n_starts if args.method == "lsq" else None,
            "max_nfev": args.max_nfev if args.method == "lsq" else None,
            "param_info": [
                {k: (v if not isinstance(v, np.ndarray) else v.tolist())
                 for k, v in p.items() if k != "param"}  # skip the refnx.Parameter object
                for p in result.param_info
            ],
            "param_err": [float(e) if e is not None and not np.isnan(e) else None
                          for e in result.param_err],
        }
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        if not args.quiet:
            print(f"\nSaved {args.out}")
    return 0


__all__ = ["fit_main"]
