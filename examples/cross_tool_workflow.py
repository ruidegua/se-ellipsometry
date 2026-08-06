"""Example: full cross-tool workflow -- synthesize, invert, fit epsilon.

Run from the repository root:
    python examples/cross_tool_workflow.py

Demonstrates the full Python workflow without GUI:
    1. Generate synthetic (Ψ, Δ) data from a Lorentz substrate
    2. Invert to (n, k)
    3. Fit the epsilon spectrum with a Lorentz oscillator
    4. Compare recovered parameters to truth

This is the "headless" version of the legacy SE_GUIFit "cross-tool"
workflow: each step uses the new package API.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from se_ellipsometry.core.layer import DispersionModel, layer_air, layer_substrate
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.io.csv_io import write_se_csv
from se_ellipsometry.optics.se_epsilon import (
    fit_lorentz_to_epsilon2,
)
from se_ellipsometry.optics.se_forward import generate
from se_ellipsometry.optics.se_inversion import invert_single

# Truth
Am_TRUE, Br_TRUE, En_TRUE, Einf_TRUE = 6.0, 0.3, 2.2, 1.5


def main() -> None:
    # --- Step 1: synthesize ---
    sub = layer_substrate(source="model")
    dm = DispersionModel("Lorentz")
    dm.param_dict["Am"].value = Am_TRUE
    dm.param_dict["Br"].value = Br_TRUE
    dm.param_dict["En"].value = En_TRUE
    dm.param_dict["Einf"].value = Einf_TRUE
    sub.dispersion_models = [dm]
    s = Structure([sub, layer_air()])
    wl, psi, delta = generate(s, 70.0, (300, 800))

    rng = np.random.default_rng(7)
    psi_meas = psi + 0.005 * rng.normal(size=psi.shape)
    delta_meas = delta + 0.005 * rng.normal(size=delta.shape)
    print(f"Step 1: generated {len(wl)} pts")
    print(f"  truth: Am={Am_TRUE}, Br={Br_TRUE}, En={En_TRUE}, Einf={Einf_TRUE}")

    # Save synthetic data
    out_dir = Path(__file__).parent / "data"
    out_dir.mkdir(exist_ok=True)
    synth_path = out_dir / "workflow_synth.csv"
    write_se_csv(
        synth_path, wl, np.full_like(wl, 70.0), psi_meas, delta_meas,
        energy_eV=1240.0 / wl,
    )
    print(f"  saved {synth_path}")

    # --- Step 2: invert ---
    _n, _k, _eps1, eps2 = invert_single(psi_meas, delta_meas, 70.0)
    print("\nStep 2: inverted to n, k")
    print(f"  eps2 peak: {eps2.max():.3f} at {wl[np.argmax(eps2)]:.1f} nm "
          f"({1240.0 / wl[np.argmax(eps2)]:.3f} eV)")

    # --- Step 3: fit epsilon spectrum ---
    print("\nStep 3: fit Lorentz to eps2")
    res = fit_lorentz_to_epsilon2(wl, eps2)
    print(f"  recovered: Am={res['Am']:.3f}, Br={res['Br']:.3f}, En={res['En']:.3f}")
    print(f"  chi2_red = {res['chi2_red']:.3e}")
    print(f"  nfev = {res['nfev']}")

    # --- Step 4: compare ---
    err_Am = abs(res["Am"] - Am_TRUE) / Am_TRUE * 100
    err_Br = abs(res["Br"] - Br_TRUE) / Br_TRUE * 100
    err_En = abs(res["En"] - En_TRUE) / En_TRUE * 100
    print("\nStep 4: recovery")
    print(f"  Am:  err {err_Am:.2f}%")
    print(f"  Br:  err {err_Br:.2f}%")
    print(f"  En:  err {err_En:.2f}%")


if __name__ == "__main__":
    main()
