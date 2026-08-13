"""Focused diagnostic: 3.2-4.0 eV psi/eps1/eps2 data vs model (iter 8)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from se_ellipsometry.core.dispersion import Lorentz
from se_ellipsometry.core.layer import DispersionModel, layer_air, layer_substrate
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.optics.se_forward import forward_psi_delta
from se_ellipsometry.optics.se_inversion import invert_single
from refellips.dispersion import TaucLorentz

DATA_FILE = Path(r"D:\xiaorui_macOS\scripts\refellips\data\experimental\Sc.dat")


def main():
    arr = np.loadtxt(DATA_FILE)
    wl, aoi, psi_data, delta_data = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    E = 1240.0 / wl

    # Build iter 8 model
    sub = layer_substrate(source="model")
    dm_d = DispersionModel("Drude")
    dm_d.param_dict["wp"].value = 2.697
    dm_d.param_dict["gamma"].value = 0.437
    dm_d.param_dict["einf"].value = 0.0
    dm_l2 = DispersionModel("Lorentz")
    for k, v in {"Am": 2.64, "Br": 0.74, "En": 1.30, "Einf": 0.0}.items():
        dm_l2.param_dict[k].value = v
    dm_l3 = DispersionModel("TaucLorentz")
    for k, v in {"Am": 4.34, "C": 0.93, "En": 3.65, "Eg": 2.61, "Einf": 0.0}.items():
        dm_l3.param_dict[k].value = v
    dm_l4a = DispersionModel("Lorentz")
    for k, v in {"Am": 0.24, "Br": 0.56, "En": 1.68, "Einf": 0.0}.items():
        dm_l4a.param_dict[k].value = v
    dm_l4b = DispersionModel("Lorentz")
    for k, v in {"Am": 1.85, "Br": 1.06, "En": 2.07, "Einf": 0.41}.items():
        dm_l4b.param_dict[k].value = v
    dm_l5 = DispersionModel("Lorentz")
    for k, v in {"Am": 1.22, "Br": 0.28, "En": 5.33, "Einf": 0.0}.items():
        dm_l5.param_dict[k].value = v
    sub.dispersion_models = [dm_d, dm_l2, dm_l3, dm_l4a, dm_l4b, dm_l5]
    s = Structure([sub, layer_air()])

    psi_mod, delta_mod = forward_psi_delta(s, wl, aoi[0])
    n_data, k_data, eps1_data, eps2_data = invert_single(psi_data, delta_data, aoi[0])
    n_mod, k_mod, eps1_mod, eps2_mod = invert_single(psi_mod, delta_mod, aoi[0])

    # Focus on 3.2-4.0 eV
    mask_focus = (E >= 3.2) & (E <= 4.0)
    E_focus = E[mask_focus]

    print("=== 3.2-4.0 eV focus: data vs model (iter 8) ===\n")
    print(f"{'E(eV)':>7s}  {'psi_data':>9s}  {'psi_mod':>9s}  {'dpsi':>7s}  {'eps1_data':>10s}  {'eps1_mod':>9s}  {'d_eps1':>7s}  {'eps2_data':>9s}  {'eps2_mod':>9s}  {'d_eps2':>7s}")

    # Sort by E ascending (so we read top-down = low to high E)
    order = np.argsort(E_focus)
    E_sorted = E_focus[order]
    psi_d_s = psi_data[mask_focus][order]
    psi_m_s = psi_mod[mask_focus][order]
    eps1_d_s = eps1_data[mask_focus][order]
    eps1_m_s = eps1_mod[mask_focus][order]
    eps2_d_s = eps2_data[mask_focus][order]
    eps2_m_s = eps2_mod[mask_focus][order]

    for i in range(len(E_sorted)):
        dpsi = psi_m_s[i] - psi_d_s[i]
        deps1 = eps1_m_s[i] - eps1_d_s[i]
        deps2 = eps2_m_s[i] - eps2_d_s[i]
        print(f"{E_sorted[i]:7.3f}  {psi_d_s[i]:9.4f}  {psi_m_s[i]:9.4f}  {dpsi:+7.3f}  "
              f"{eps1_d_s[i]:10.4f}  {eps1_m_s[i]:9.4f}  {deps1:+7.3f}  "
              f"{eps2_d_s[i]:9.4f}  {eps2_m_s[i]:9.4f}  {deps2:+7.3f}")

    # Summary stats for the focus range
    dpsi = psi_mod[mask_focus] - psi_data[mask_focus]
    deps1 = eps1_mod[mask_focus] - eps1_data[mask_focus]
    deps2 = eps2_mod[mask_focus] - eps2_data[mask_focus]
    print(f"\n=== Summary (3.2-4.0 eV, {mask_focus.sum()} pts) ===")
    print(f"  dpsi:  mean={dpsi.mean():+.4f}  max|abs|={np.abs(dpsi).max():.4f}  (negative = model < data)")
    print(f"  deps1: mean={deps1.mean():+.4f}  max|abs|={np.abs(deps1).max():.4f}")
    print(f"  deps2: mean={deps2.mean():+.4f}  max|abs|={np.abs(deps2).max():.4f}")
    # Where the psi model < data by the most
    worst = np.argmax(dpsi)  # most negative = model lowest
    print(f"  Worst psi-model-low: E={E[mask_focus][worst]:.3f} eV, dpsi={dpsi[worst]:+.4f}")


if __name__ == "__main__":
    main()