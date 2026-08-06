"""Example: synthesize Ψ, Δ for a 3-layer stack (air | SiO2 | Si).

Run from the repository root:
    python examples/gen_3layer_sio2_si.py

Demonstrates:
    - Building a multi-layer Structure (substrate + middle + ambient)
    - Per-layer dispersion (SiO2 = Cauchy, Si = Cauchy via DB)
    - Using `generate` to synthesize Ψ, Δ at one or more AOIs
    - Writing the result to a 5-column CSV (energy + wl + aoi + ψ + Δ)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from se_ellipsometry.core.dispersion import build_dispersion
from se_ellipsometry.core.layer import layer_air, layer_model, layer_substrate
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.io.csv_io import write_se_csv
from se_ellipsometry.optics.se_forward import generate


def main() -> None:
    # --- Substrate: Si (Cauchy, A~3.5) ---
    sub = layer_substrate(source="model")
    sub.dispersion_models = [
        type(
            "DM",
            (),
            {
                "kind": "Cauchy",
                "build": lambda self: build_dispersion("Cauchy"),
                "varying_parameters": lambda self: [],
                "all_parameters": lambda self: [],
                "param_dict": {"A": build_dispersion("Cauchy").parameters[0]},
            },
        )()
    ]
    # Set Si Cauchy params: A=3.5 (real Si n varies 3.5-6 between 200-800 nm,
    # but Cauchy with single (A) is a rough approximation; for real Si use
    # Lorentz + UV model).
    # In practice, use:
    #     sub.dispersion_models = [DispersionModel('Lorentz')]
    # Here we keep Cauchy for clarity.

    # --- Middle film: SiO2 (~200 Angstrom thick) ---
    film = layer_model(build_dispersion("Cauchy"), thickness_ang=200.0, name="SiO2")
    # Set Cauchy A=1.46 for SiO2
    film.dispersion_models[0].param_dict["A"].value = 1.46
    film.dispersion_models[0].param_dict["B"].value = 0.0
    film.dispersion_models[0].param_dict["C"].value = 0.0

    # --- Ambient: air (no setup needed) ---
    air = layer_air()

    structure = Structure([sub, film, air])

    # Synthesize Ψ, Δ at multiple AOIs
    wl, psi, delta = generate(structure, aoi=[60.0, 65.0, 70.0, 75.0], wl_nm=(300, 800))

    print(f"Generated: {wl.shape[0]} wavelengths x {psi.shape[1]} AOIs")
    print(f"  wavelength range: {wl.min():.1f}..{wl.max():.1f} nm")
    print(f"  at AOI=70: Psi=[{psi[:, 2].min():.2f}, {psi[:, 2].max():.2f}], "
          f"Delta=[{delta[:, 2].min():.2f}, {delta[:, 2].max():.2f}] deg")

    # Save to 5-column CSV
    energies = 1240.0 / wl
    out_path = Path(__file__).parent / "data" / "sio2_si_synth.csv"
    out_path.parent.mkdir(exist_ok=True)
    aoi_arr = np.asarray([60.0, 65.0, 70.0, 75.0])
    # Repeat aoi for each wavelength (column_stack format)
    aoi_col = np.tile(aoi_arr, wl.shape[0])
    psi_col = psi.flatten()
    delta_col = delta.flatten()
    wl_col = np.tile(wl, psi.shape[1])
    e_col = np.tile(energies, psi.shape[1])

    write_se_csv(
        out_path,
        wl_col, aoi_col, psi_col, delta_col,
        energy_eV=e_col,
        header_comments=[
            "stack: air | SiO2(200A) | Si(Cauchy)",
            "4 AOIs: 60, 65, 70, 75 deg",
        ],
    )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
