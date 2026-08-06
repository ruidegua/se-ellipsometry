"""Example: read a CSV with (Ψ, Δ) data and invert it to (n, k).

Run from the repository root:
    python examples/invert_bare_substrate.py

Demonstrates:
    - Reading a 4- or 5-column ellipsometry CSV (auto-detected)
    - Auto-detecting the Delta sign convention
    - Inverting to (n, k) and (eps1, eps2)
    - Exporting the inverted data as a DataFrame
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from se_ellipsometry.io.csv_io import read_se_csv
from se_ellipsometry.optics.se_inversion import (
    detect_delta_convention,
    invert_single,
    nk_to_epsilon,
)


def main() -> None:
    # CSV can be 4-column (wl, aoi, psi, delta) or 5-column (e, wl, aoi, psi, delta)
    # If you don't have one, run examples/fit_lorentz_substrate.py first.
    csv_path = Path(__file__).parent / "data" / "lorentz_sub_synth.csv"
    if not csv_path.exists():
        print(f"Run examples/fit_lorentz_substrate.py first to generate {csv_path}")
        return

    df = read_se_csv(csv_path)
    print(f"Loaded {len(df)} rows from {csv_path}")
    print(f"Columns: {list(df.columns)}")

    wl = df["wavelength_nm"].to_numpy()
    psi = df["psi_deg"].to_numpy()
    delta = df["delta_deg"].to_numpy()
    aoi = df["aoi_deg"].to_numpy() if "aoi_deg" in df.columns else 70.0

    # --- Step 1: detect Delta sign convention ---
    info = detect_delta_convention(psi, delta)
    print(f"\nDelta convention: sign_correct={info['sign_correct']}")
    print(f"  k_negative_fraction: {info['k_negative_fraction']:.3f}")
    if not info["sign_correct"]:
        print("  -> applying suggested_delta correction")
        delta = info["suggested_delta"]

    # --- Step 2: invert ---
    n, k, eps1, eps2 = invert_single(psi, delta, aoi)
    print("\n=== Inverted optical constants ===")
    print(f"n range: [{n.min():.4f}, {n.max():.4f}]")
    print(f"k range: [{k.min():.4f}, {k.max():.4f}]")
    print(f"eps2 range: [{eps2.min():.4f}, {eps2.max():.4f}]")

    # --- Step 3: find peak eps2 (Lorentz oscillator center) ---
    peak_idx = np.argmax(eps2)
    peak_eV = 1240.0 / wl[peak_idx]
    print(f"\nPeak eps2 = {eps2[peak_idx]:.4f} at {wl[peak_idx]:.1f} nm ({peak_eV:.3f} eV)")

    # --- Step 4: round-trip check ---
    eps1_check, eps2_check = nk_to_epsilon(n, k)
    max_diff = max(np.max(np.abs(eps1_check - eps1)),
                   np.max(np.abs(eps2_check - eps2)))
    print(f"nk -> epsilon round-trip max diff: {max_diff:.2e}")


if __name__ == "__main__":
    main()
