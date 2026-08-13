"""Plot Sc experimental fit results: psi/delta + eps1/eps2 (data vs model).

Run from repo root:
    python examples/plot_sc_fit_results.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive
import matplotlib.pyplot as plt
import numpy as np

from se_ellipsometry.core.dispersion import Lorentz
from se_ellipsometry.core.layer import DispersionModel, layer_air, layer_substrate
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.fitting import fit
from se_ellipsometry.optics.se_forward import forward_psi_delta
from se_ellipsometry.optics.se_inversion import invert_single
from refellips.dispersion import TaucLorentz

DATA_FILE = Path(r"D:\xiaorui_macOS\scripts\refellips\data\experimental\Sc.dat")
OUT_FILE = Path(__file__).parent / "sc_fit_results.png"


def load_sc_dat(path):
    arr = np.loadtxt(path)
    return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]


def main():
    wl, aoi, psi, delta = load_sc_dat(DATA_FILE)
    E = 1240.0 / wl

    # Build iter 8 best model: 1 Drude + 5 osc (L3 = TaucLorentz, L4 split into L4a+L4b)
    sub = layer_substrate(source="model")
    dm_d = DispersionModel("Drude")
    dm_d.param_dict["wp"].value = 2.697; dm_d.param_dict["wp"].vary = False
    dm_d.param_dict["gamma"].value = 0.437; dm_d.param_dict["gamma"].vary = False
    dm_d.param_dict["einf"].value = 0.0; dm_d.param_dict["einf"].vary = False

    # L2: En=1.30
    dm_l2 = DispersionModel("Lorentz")
    for k, v in {"Am": 2.64, "Br": 0.74, "En": 1.30, "Einf": 0.0}.items():
        dm_l2.param_dict[k].value = v
        dm_l2.param_dict[k].vary = False

    # L3: TaucLorentz (replacing Lorentz) at En=3.65, Eg=2.61
    dm_l3 = DispersionModel("TaucLorentz")
    for k, v in {"Am": 4.34, "C": 0.93, "En": 3.65, "Eg": 2.61, "Einf": 0.0}.items():
        dm_l3.param_dict[k].value = v
        dm_l3.param_dict[k].vary = False

    # L4a: small "background" feature at En=1.68
    dm_l4a = DispersionModel("Lorentz")
    for k, v in {"Am": 0.24, "Br": 0.56, "En": 1.68, "Einf": 0.0}.items():
        dm_l4a.param_dict[k].value = v
        dm_l4a.param_dict[k].vary = False

    # L4b: main 1.5-2.5 eV workhorse at En=2.07 with Einf vary
    dm_l4b = DispersionModel("Lorentz")
    for k, v in {"Am": 1.85, "Br": 1.06, "En": 2.07, "Einf": 0.41}.items():
        dm_l4b.param_dict[k].value = v
        dm_l4b.param_dict[k].vary = False

    # L5: En=5.33
    dm_l5 = DispersionModel("Lorentz")
    for k, v in {"Am": 1.22, "Br": 0.28, "En": 5.33, "Einf": 0.0}.items():
        dm_l5.param_dict[k].value = v
        dm_l5.param_dict[k].vary = False

    sub.dispersion_models = [dm_d, dm_l2, dm_l3, dm_l4a, dm_l4b, dm_l5]
    s = Structure([sub, layer_air()])

    # Compute model psi/delta
    psi_mod, delta_mod = forward_psi_delta(s, wl, float(aoi[0]))

    # Invert data and model
    n_data, k_data, eps1_data, eps2_data = invert_single(psi, delta, float(aoi[0]))
    n_mod, k_mod, eps1_mod, eps2_mod = invert_single(psi_mod, delta_mod, float(aoi[0]))

    # Compute residuals on E>=1.5 eV
    mask_hi = E >= 1.5

    # ====== Plot ======
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Top-left: Psi
    ax = axes[0, 0]
    ax.scatter(E, psi, s=4, c="C0", alpha=0.5, label="data")
    ax.plot(E, psi_mod, "r-", lw=1.5, label="model")
    ax.axvline(1.5, color="gray", ls="--", lw=1, alpha=0.7, label="1.5 eV")
    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel("Psi (deg)")
    ax.set_xlim(E.min(), E.max())
    ax.legend(loc="best", fontsize=9)
    ax.set_title(f"Psi (RMSE all={np.sqrt(np.mean((psi_mod-psi)**2)):.3f}, "
                 f"E>=1.5={np.sqrt(np.mean((psi_mod[mask_hi]-psi[mask_hi])**2)):.3f} deg)")

    # Top-right: Delta
    ax = axes[0, 1]
    delta_diff = ((delta_mod - delta + 180) % 360) - 180
    delta_diff_hi = ((delta_mod[mask_hi] - delta[mask_hi] + 180) % 360) - 180
    ax.scatter(E, delta, s=4, c="C0", alpha=0.5, label="data")
    ax.plot(E, delta_mod, "r-", lw=1.5, label="model")
    ax.axvline(1.5, color="gray", ls="--", lw=1, alpha=0.7)
    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel("Delta (deg)")
    ax.set_xlim(E.min(), E.max())
    ax.legend(loc="best", fontsize=9)
    ax.set_title(f"Delta (RMSE all={np.sqrt(np.mean(delta_diff**2)):.3f}, "
                 f"E>=1.5={np.sqrt(np.mean(delta_diff_hi**2)):.3f} deg)")

    # Bottom-left: eps1
    ax = axes[1, 0]
    ax.scatter(E, eps1_data, s=4, c="C0", alpha=0.5, label="data (inverted)")
    ax.plot(E, eps1_mod, "r-", lw=1.5, label="model")
    ax.axvline(1.5, color="gray", ls="--", lw=1, alpha=0.7)
    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel("eps1")
    ax.set_xlim(E.min(), E.max())
    ax.legend(loc="best", fontsize=9)
    ax.set_title(f"eps1 (RMSE all={np.sqrt(np.mean((eps1_data-eps1_mod)**2)):.3f}, "
                 f"E>=1.5={np.sqrt(np.mean((eps1_data[mask_hi]-eps1_mod[mask_hi])**2)):.3f})")

    # Bottom-right: eps2
    ax = axes[1, 1]
    ax.scatter(E, eps2_data, s=4, c="C0", alpha=0.5, label="data (inverted)")
    ax.plot(E, eps2_mod, "r-", lw=1.5, label="model")
    ax.axvline(1.5, color="gray", ls="--", lw=1, alpha=0.7)
    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel("eps2")
    ax.set_xlim(E.min(), E.max())
    ax.legend(loc="best", fontsize=9)
    ax.set_title(f"eps2 (RMSE all={np.sqrt(np.mean((eps2_data-eps2_mod)**2)):.3f}, "
                 f"E>=1.5={np.sqrt(np.mean((eps2_data[mask_hi]-eps2_mod[mask_hi])**2)):.3f})")

    fig.suptitle("Sc experimental data fit (iter 8): Drude + 5 osc, L3 = TaucLorentz\n"
                 "Drude(wp=2.70, gamma=0.44) + L2(1.30) + TL(En=3.65, Eg=2.61) + L4a(1.68) + L4b(2.07, Einf=0.41) + L5(5.33)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_FILE, dpi=120, bbox_inches="tight")
    print(f"Saved {OUT_FILE}")

    # Print recovered parameters
    print("\n=== Recovered parameters (iter 8 best, L3 = TaucLorentz) ===")
    print(f"  Drude:       wp={2.697:.4f}  gamma={0.437:.4f}  einf=0")
    print(f"  L2:          Am={2.64:.4f}  Br={0.74:.4f}  En={1.30:.4f}  Einf=0")
    print(f"  TaucLorentz: Am={4.34:.4f}  C={0.93:.4f}  En={3.65:.4f}  Eg={2.61:.4f}  Einf=0")
    print(f"  L4a:         Am={0.24:.4f}  Br={0.56:.4f}  En={1.68:.4f}  Einf=0  (small, weak)")
    print(f"  L4b:         Am={1.85:.4f}  Br={1.06:.4f}  En={2.07:.4f}  Einf={0.41:.4f}")
    print(f"  L5:          Am={1.22:.4f}  Br={0.28:.4f}  En={5.33:.4f}  Einf=0")


if __name__ == "__main__":
    main()