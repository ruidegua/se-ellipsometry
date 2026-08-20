"""B-spline inversion demo (v0.2.0).

Inverts synthetic (Psi, Delta) data of a bare substrate (single Lorentz
oscillator) into its dielectric function (eps1, eps2) using the new
B-spline parameterization in se_ellipsometry.optics.se_bspline.

Run:
    python examples/bspline_inversion_demo.py

Outputs:
    - bspline_demo_fit.png: 4-panel figure (data + inverted eps curves)
    - bspline_demo_result.json: full result + parameters
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from se_ellipsometry.optics.se_bspline import (
    BSplineEpsilon,
    forward_psi_delta_from_eps,
    fit_bspline_epsilon,
    wavelength_nm_to_energy_eV,
)


def main():
    # 1. Synthetic substrate: Lorentz oscillator
    eps_inf = 1.0
    Am, Br, En = 10.0, 0.5, 3.0
    omega_eV = np.linspace(1.0, 5.0, 81)
    eps_truth = eps_inf + Am * Br * omega_eV / (
        En ** 2 - omega_eV ** 2 - 1j * Br * omega_eV
    )
    eps1_truth = eps_truth.real
    eps2_truth = eps_truth.imag

    # 2. Generate synthetic measurement
    aoi = 70.0
    psi_meas, delta_meas = forward_psi_delta_from_eps(eps1_truth, eps2_truth, aoi)
    rng = np.random.default_rng(42)
    noise_level = 0.05  # deg
    psi_meas += rng.normal(0, noise_level, psi_meas.shape)
    delta_meas += rng.normal(0, noise_level, delta_meas.shape)

    # 3. Invert with B-spline (no K-K regularization; pure data fit)
    print("Running B-spline inversion (20 internal knots, cubic, no K-K)...")
    result = fit_bspline_epsilon(
        psi_meas, delta_meas, aoi, omega_eV,
        n_internal_knots=20,
        degree=3,
        eps_inf=eps_inf,
        kk_weight=0.0,
        max_nfev=2000,
        seed_from_inversion=True,
    )
    print(f"  nfev: {result.nfev}, success: {result.success}")
    print(f"  RMSE psi:   {result.rmse_psi:.4e} deg")
    print(f"  RMSE delta: {result.rmse_delta:.4e} deg")
    eps2_rms = float(np.sqrt(np.mean((result.eps2_fit - eps2_truth) ** 2)))
    eps1_rms = float(np.sqrt(np.mean((result.eps1_fit - eps1_truth) ** 2)))
    print(f"  RMS eps1 error: {eps1_rms:.4e}")
    print(f"  RMS eps2 error: {eps2_rms:.4e}")

    # 4. Plot
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    ax = axes[0, 0]
    ax.plot(omega_eV, psi_meas, "o", ms=3, alpha=0.5, label="meas")
    ax.plot(omega_eV, result.psi_fit, "-", lw=1.5, label="B-spline fit")
    ax.plot(omega_eV, np.rad2deg(np.arctan(np.abs(
        (eps_truth * np.cos(np.radians(aoi)) - np.cos(np.radians(aoi))) /
        (eps_truth * np.cos(np.radians(aoi)) + np.cos(np.radians(aoi)))
    ))), "--", lw=1, alpha=0.5, label="truth")
    ax.set_xlabel("Photon energy (eV)")
    ax.set_ylabel(r"$\Psi$ (deg)")
    ax.legend()
    ax.set_title(rf"$\Psi$ fit (RMSE = {result.rmse_psi:.3f} deg)")

    ax = axes[0, 1]
    ax.plot(omega_eV, delta_meas, "o", ms=3, alpha=0.5, label="meas")
    ax.plot(omega_eV, result.delta_fit, "-", lw=1.5, label="B-spline fit")
    ax.set_xlabel("Photon energy (eV)")
    ax.set_ylabel(r"$\Delta$ (deg)")
    ax.legend()
    ax.set_title(rf"$\Delta$ fit (RMSE = {result.rmse_delta:.3f} deg)")

    ax = axes[1, 0]
    ax.plot(omega_eV, eps1_truth, "k--", lw=1, label="truth")
    ax.plot(omega_eV, result.eps1_fit, "-", lw=1.5,
            label=f"inverted (RMS={eps1_rms:.3f})")
    ax.set_xlabel("Photon energy (eV)")
    ax.set_ylabel(r"$\varepsilon_1$")
    ax.legend()
    ax.set_title(r"Inverted $\varepsilon_1$ (real part)")

    ax = axes[1, 1]
    ax.plot(omega_eV, eps2_truth, "k--", lw=1, label="truth")
    ax.plot(omega_eV, result.eps2_fit, "-", lw=1.5,
            label=f"inverted (RMS={eps2_rms:.3f})")
    ax.set_xlabel("Photon energy (eV)")
    ax.set_ylabel(r"$\varepsilon_2$")
    ax.legend()
    ax.set_title(r"Inverted $\varepsilon_2$ (imaginary part)")

    fig.suptitle(
        "B-spline inversion of synthetic Lorentz substrate (v0.2.0)\n"
        f"n_knots={result.spline.n_internal_knots}, "
        f"n_coeffs={result.spline.n_coeffs}, noise={noise_level} deg",
        fontsize=11,
    )
    fig.tight_layout()
    out_png = Path(__file__).parent / "bspline_demo_fit.png"
    fig.savefig(out_png, dpi=110)
    print(f"Wrote {out_png}")

    # 5. Save JSON
    out_json = Path(__file__).parent / "bspline_demo_result.json"
    out_json.write_text(json.dumps({
        "omega_eV": result.omega_eV.tolist(),
        "eps1_fit": result.eps1_fit.tolist(),
        "eps2_fit": result.eps2_fit.tolist(),
        "rmse_psi": result.rmse_psi,
        "rmse_delta": result.rmse_delta,
        "chi2_red": result.chi2_red,
        "nfev": result.nfev,
        "success": result.success,
        "n_internal_knots": result.spline.n_internal_knots,
        "n_coeffs": result.spline.n_coeffs,
        "eps1_rms_to_truth": eps1_rms,
        "eps2_rms_to_truth": eps2_rms,
    }, indent=2))
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()