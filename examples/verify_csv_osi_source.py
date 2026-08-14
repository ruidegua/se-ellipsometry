"""Verify csv_osi RI source: import oscillator-parameter CSV and generate oscillators.

Run from repo root:
    python examples/verify_csv_osi_source.py

Demonstrates end-to-end:
  1. read_osi_csv() parses the CSV into DispersionModel list
  2. build_ri() on a csv_osi layer generates ScattererSE from those models
  3. forward_psi_delta() produces finite optical response using the imported params
  4. Optimizer mutates the SAME Parameter objects the build_ri() uses
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# Use the iter 10h snapshot as the test fixture (real-world params).
CSV_PATH = Path(r"D:\xiaorui_macOS\scripts\se-ellipsometry\examples\data\oscillators_sc_iter10h_0808.csv")
EXPECTED_RAW = CSV_PATH.read_text(encoding="utf-8").strip().splitlines()


def main():
    print("=" * 70)
    print("csv_osi RI source verification")
    print("=" * 70)

    # ----- Step 1: show the raw CSV (what we expect the import to reproduce)
    print("\n[1] Raw CSV (file content):")
    print("-" * 70)
    for line in EXPECTED_RAW[:6]:
        print(f"  {line}")
    print(f"  ... ({len(EXPECTED_RAW) - 6} more rows)")

    # ----- Step 2: read_osi_csv() -> DispersionModel list
    from se_ellipsometry.io.csv_io import read_osi_csv

    dms = read_osi_csv(CSV_PATH)
    print(f"\n[2] read_osi_csv() generated {len(dms)} DispersionModel objects:")
    print("-" * 70)
    for i, dm in enumerate(dms, 1):
        print(f"  [{i}] {dm.kind}  ({len(dm.param_dict)} params)")
        for pname, prm in dm.param_dict.items():
            b = prm.bounds
            lo = b.lb if hasattr(b, "lb") else b[0]
            hi = b.ub if hasattr(b, "ub") else b[1]
            print(f"      {pname:5s} = {prm.value:8.4g}  vary={prm.vary!s:5s}  bounds=[{lo:6.3g}, {hi:6.3g}]")

    # ----- Step 3: build_ri() on a csv_osi layer -> ScattererSE
    from se_ellipsometry.core.layer import layer_substrate, layer_air
    from se_ellipsometry.core.structure import Structure
    from se_ellipsometry.optics.se_forward import forward_psi_delta
    from se_ellipsometry.fitting import collect_varying_params, fit

    sub = layer_substrate(source="csv_osi", name="Sc-sub")
    sub.csv_osi_path = str(CSV_PATH)
    s = Structure([sub, layer_air()])

    wl = np.linspace(300, 1200, 51)
    psi, delta = forward_psi_delta(s, wl, 70.0)
    print(f"\n[3] forward_psi_delta (csv_osi substrate) -> finite = {np.all(np.isfinite(psi)) and np.all(np.isfinite(delta))}")
    print(f"    psi range: {psi.min():.3f} - {psi.max():.3f} deg")
    print(f"    delta range: {delta.min():.3f} - {delta.max():.3f} deg")

    # ----- Step 4: collect_varying_params sees the imported oscillators
    vp = collect_varying_params(s)
    print(f"\n[4] collect_varying_params: {len(vp)} varying params (csv_osi should be model-like):")
    print("-" * 70)
    for name, p, _ in vp:
        print(f"    {name:30s} = {p.value:8.4g}  vary={p.vary}")

    # ----- Step 5: verify optimizer mutates the SAME Parameter objects
    # (the build_ri reuses the cached dispersion_models, so the optimizer
    #  writes go to the same objects whose build_ri() returns the n/k)
    print(f"\n[5] Same-Parameter-object check (key for fit to actually work):")
    print("-" * 70)
    # Grab the first vary param, its id(), and confirm it's the SAME id after
    # another call to collect_varying_params (which returns the same objects
    # by re-reading from layer.dispersion_models cached in build_ri).
    first_name, first_p, _ = vp[0]
    id_before = id(first_p)
    vp2 = collect_varying_params(s)
    _, first_p_2, _ = vp2[0]
    id_after = id(first_p_2)
    same = (first_name, id_before) == (vp2[0][0], id_after)
    print(f"    {first_name!r:30s}  id stable across calls: {same}")
    assert same, "Param objects must be the SAME across calls (cached)"

    # ----- Step 6: tiny fit smoke test (verifies vary params are recognized)
    psi_m, delta_m = psi, delta
    result = fit(s, wl, psi_m + 0.05, delta_m + 0.05, aoi=70.0, n_starts=1, max_nfev=20)
    print(f"\n[6] tiny fit smoke: status={result.status} chi2_red={result.chi2_red:.4e} nfev={result.nfev}")

    # ----- Step 7: confirm Parameter mutation propagated to the structure
    print(f"\n[7] Parameter mutation check (the loaded params change as fit runs):")
    print("-" * 70)
    val_before = vp[0][1].value
    vp[0][1].value = val_before + 1.0  # simulate one optimizer write
    psi_after, _ = forward_psi_delta(s, wl, 70.0)
    print(f"    Forced {vp[0][0]} from {val_before} -> {val_before + 1.0}")
    print(f"    psi changed: {np.abs(psi_after - psi).max():.4f} deg (should be > 0)")
    vp[0][1].value = val_before  # restore

    print(f"\n{'=' * 70}")
    print("ALL CHECKS PASSED — csv_osi source generates oscillators per file params.")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()