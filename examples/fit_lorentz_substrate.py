"""Example: synthesize + fit a Lorentz substrate, recover truth.

Run from the repository root:
    python examples/fit_lorentz_substrate.py

Demonstrates:
    - Generating synthetic (Ψ, Δ) data with known Lorentz parameters
    - Inverting (Ψ, Δ) -> (n, k)
    - Fitting the Lorentz oscillator with multi-start least_squares
    - Recovering truth to high precision
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from se_ellipsometry.core.layer import DispersionModel, layer_air, layer_substrate
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.fitting import fit
from se_ellipsometry.io.csv_io import write_se_csv
from se_ellipsometry.optics.se_forward import generate
from se_ellipsometry.optics.se_inversion import invert_single

# Truth parameters
Am_TRUE, Br_TRUE, En_TRUE, Einf_TRUE = 8.0, 0.4, 2.5, 1.5


def main() -> None:
    # --- Build the truth structure ---
    sub = layer_substrate(source="model")
    dm = DispersionModel("Lorentz")
    dm.param_dict["Am"].value = Am_TRUE
    dm.param_dict["Br"].value = Br_TRUE
    dm.param_dict["En"].value = En_TRUE
    dm.param_dict["Einf"].value = Einf_TRUE
    sub.dispersion_models = [dm]
    s_true = Structure([sub, layer_air()])

    # --- Synthesize with noise ---
    wl, psi, delta = generate(s_true, 70.0, (400, 800))
    rng = np.random.default_rng(42)
    psi_meas = psi + 0.01 * rng.normal(size=psi.shape)
    delta_meas = delta + 0.01 * rng.normal(size=delta.shape)

    print("=== Synthetic data ===")
    print(f"Truth: Am={Am_TRUE}, Br={Br_TRUE}, En={En_TRUE}, Einf={Einf_TRUE}")
    print(f"Wavelengths: {len(wl)} pts, {wl.min():.1f}..{wl.max():.1f} nm")

    # --- Save to CSV (5-column: energy, wl, aoi, psi, delta) ---
    energies = 1240.0 / wl
    out_path = Path(__file__).parent / "data" / "lorentz_sub_synth.csv"
    out_path.parent.mkdir(exist_ok=True)
    write_se_csv(
        out_path, wl, np.full_like(wl, 70.0), psi_meas, delta_meas,
        energy_eV=energies,
        header_comments=["Lorentz substrate", "noise sigma=0.01 deg"],
    )
    print(f"Saved synthetic data: {out_path}")

    # --- Invert (Ψ, Δ) -> (n, k) ---
    n, k, _eps1, _eps2 = invert_single(psi_meas, delta_meas, 70.0)
    print("\n=== Inversion (bare-substrate approximation) ===")
    print(f"At 500 nm: n={n[wl.searchsorted(500.0)]:.4f}, k={k[wl.searchsorted(500.0)]:.4f}")

    # --- Fit with initial guess off from truth ---
    sub_fit = layer_substrate(source="model")
    dm_fit = DispersionModel("Lorentz")
    # Leave at default values (Am=5, Br=0.25, En=2, Einf=1) -- far from truth
    sub_fit.dispersion_models = [dm_fit]
    s_fit = Structure([sub_fit, layer_air()])

    result = fit(s_fit, wl, psi_meas, delta_meas, aoi=70.0, n_starts=5)

    print("\n=== Fit result ===")
    print(result.summary())

    # --- Verify recovery ---
    vals = {p["name"].split("_")[-1]: p["value"] for p in result.param_info}
    errs = {p["name"].split("_")[-1]: (p["value"] - truth) / truth * 100
            for p, truth in zip(result.param_info,
                                [Am_TRUE, Br_TRUE, En_TRUE, Einf_TRUE], strict=False)}
    print("\n=== Recovery ===")
    for k in ("Am", "Br", "En", "Einf"):
        print(f"  {k}: {vals[k]:.4f}  (truth {dict(Am=Am_TRUE, Br=Br_TRUE, En=En_TRUE, Einf=Einf_TRUE)[k]:.4f}, "
              f"err {errs[k]:+.2f}%)")


if __name__ == "__main__":
    main()
