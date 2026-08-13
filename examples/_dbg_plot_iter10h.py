"""Quick ad-hoc plot for iter 10h (hybrid: L3=TL, L4a/L4b swapped, Eg=2.23)."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from se_ellipsometry.core.dispersion import Lorentz
from se_ellipsometry.core.layer import DispersionModel, layer_air, layer_substrate
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.optics.se_forward import forward_psi_delta
from se_ellipsometry.optics.se_inversion import invert_single
from refellips.dispersion import TaucLorentz

DATA_FILE = Path(r"D:\xiaorui_macOS\scripts\refellips\data\experimental\Sc.dat")
OUT_FILE = Path(__file__).parent / "sc_fit_results_iter10h.png"


def main():
    arr = np.loadtxt(DATA_FILE)
    wl, aoi, psi_data, delta_data = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    E = 1240.0 / wl

    # Build iter 10h model
    sub = layer_substrate(source="model")
    dm_d = DispersionModel("Drude")
    dm_d.param_dict["wp"].value = 2.7149
    dm_d.param_dict["gamma"].value = 0.4447
    dm_d.param_dict["einf"].value = 0.0

    dm_l2 = DispersionModel("Lorentz")
    for k, v in {"Am": 1.7778, "Br": 0.6972, "En": 1.2790, "Einf": 0.0}.items():
        dm_l2.param_dict[k].value = v
        dm_l2.param_dict[k].vary = False

    dm_l3 = DispersionModel("TaucLorentz")
    for k, v in {"Am": 2.8422, "C": 0.9877, "En": 3.6798, "Eg": 2.2347, "Einf": 0.0}.items():
        dm_l3.param_dict[k].value = v
        dm_l3.param_dict[k].vary = False

    dm_l4a = DispersionModel("Lorentz")  # SWAPPED: En=2.20 (was 1.68 in iter 8)
    for k, v in {"Am": 0.2810, "Br": 0.7827, "En": 2.2038, "Einf": 0.0}.items():
        dm_l4a.param_dict[k].value = v
        dm_l4a.param_dict[k].vary = False

    dm_l4b = DispersionModel("Lorentz")  # SWAPPED: En=1.74 (was 2.07 in iter 8)
    for k, v in {"Am": 2.5104, "Br": 0.8852, "En": 1.7390, "Einf": 0.4140}.items():
        dm_l4b.param_dict[k].value = v
        dm_l4b.param_dict[k].vary = False

    dm_l5 = DispersionModel("Lorentz")
    for k, v in {"Am": 1.5337, "Br": 0.3384, "En": 5.3595, "Einf": 0.0}.items():
        dm_l5.param_dict[k].value = v
        dm_l5.param_dict[k].vary = False

    sub.dispersion_models = [dm_d, dm_l2, dm_l3, dm_l4a, dm_l4b, dm_l5]
    s = Structure([sub, layer_air()])

    psi_mod, delta_mod = forward_psi_delta(s, wl, aoi[0])
    n_data, k_data, eps1_data, eps2_data = invert_single(psi_data, delta_data, aoi[0])
    n_mod, k_mod, eps1_mod, eps2_mod = invert_single(psi_mod, delta_mod, aoi[0])

    mask_hi = E >= 1.5

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax = axes[0, 0]
    ax.scatter(E, psi_data, s=4, c="C0", alpha=0.5, label="data")
    ax.plot(E, psi_mod, "r-", lw=1.5, label="model")
    ax.axvline(1.5, color="gray", ls="--", lw=1, alpha=0.7)
    ax.set_xlabel("Energy (eV)"); ax.set_ylabel("Psi (deg)")
    ax.set_xlim(E.min(), E.max()); ax.legend(loc="best", fontsize=9)
    ax.set_title(f"Psi (RMSE all={np.sqrt(np.mean((psi_mod-psi_data)**2)):.3f}, "
                 f"E>=1.5={np.sqrt(np.mean((psi_mod[mask_hi]-psi_data[mask_hi])**2)):.3f} deg)")

    ax = axes[0, 1]
    delta_diff = ((delta_mod - delta_data + 180) % 360) - 180
    delta_diff_hi = ((delta_mod[mask_hi] - delta_data[mask_hi] + 180) % 360) - 180
    ax.scatter(E, delta_data, s=4, c="C0", alpha=0.5, label="data")
    ax.plot(E, delta_mod, "r-", lw=1.5, label="model")
    ax.axvline(1.5, color="gray", ls="--", lw=1, alpha=0.7)
    ax.set_xlabel("Energy (eV)"); ax.set_ylabel("Delta (deg)")
    ax.set_xlim(E.min(), E.max()); ax.legend(loc="best", fontsize=9)
    ax.set_title(f"Delta (RMSE all={np.sqrt(np.mean(delta_diff**2)):.3f}, "
                 f"E>=1.5={np.sqrt(np.mean(delta_diff_hi**2)):.3f} deg)")

    ax = axes[1, 0]
    ax.scatter(E, eps1_data, s=4, c="C0", alpha=0.5, label="data")
    ax.plot(E, eps1_mod, "r-", lw=1.5, label="model")
    ax.axvline(1.5, color="gray", ls="--", lw=1, alpha=0.7)
    ax.set_xlabel("Energy (eV)"); ax.set_ylabel("eps1")
    ax.set_xlim(E.min(), E.max()); ax.legend(loc="best", fontsize=9)
    ax.set_title(f"eps1 (RMSE all={np.sqrt(np.mean((eps1_data-eps1_mod)**2)):.3f}, "
                 f"E>=1.5={np.sqrt(np.mean((eps1_data[mask_hi]-eps1_mod[mask_hi])**2)):.3f})")

    ax = axes[1, 1]
    ax.scatter(E, eps2_data, s=4, c="C0", alpha=0.5, label="data")
    ax.plot(E, eps2_mod, "r-", lw=1.5, label="model")
    ax.axvline(1.5, color="gray", ls="--", lw=1, alpha=0.7)
    ax.set_xlabel("Energy (eV)"); ax.set_ylabel("eps2")
    ax.set_xlim(E.min(), E.max()); ax.legend(loc="best", fontsize=9)
    ax.set_title(f"eps2 (RMSE all={np.sqrt(np.mean((eps2_data-eps2_mod)**2)):.3f}, "
                 f"E>=1.5={np.sqrt(np.mean((eps2_data[mask_hi]-eps2_mod[mask_hi])**2)):.3f})")

    fig.suptitle("Sc experimental data fit (iter 10h hybrid): Drude + 5 osc, L3=TaucLorentz (Eg=2.23), L4a/L4b swapped\n"
                 "Drude(wp=2.71, gamma=0.44) + L2(1.28) + TL(En=3.68, Eg=2.23) + L4a(En=2.20) + L4b(En=1.74, Einf=0.41) + L5(5.36)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_FILE, dpi=120, bbox_inches="tight")
    print(f"Saved {OUT_FILE}")

    print("\n=== Iter 10h parameters ===")
    print("  Drude:       wp=2.7149  gamma=0.4447  einf=0")
    print("  L2:          Am=1.7778  Br=0.6972  En=1.2790  Einf=0")
    print("  TaucLorentz: Am=2.8422  C=0.9877   En=3.6798  Eg=2.2347  Einf=0")
    print("  L4a:         Am=0.2810  Br=0.7827  En=2.2038  Einf=0  (swapped)")
    print("  L4b:         Am=2.5104  Br=0.8852  En=1.7390  Einf=0.4140 (swapped)")
    print("  L5:          Am=1.5337  Br=0.3384  En=5.3595  Einf=0")

    print(f"\n=== Quality ===")
    print(f"  RMSE Psi:   {np.sqrt(np.mean((psi_mod-psi_data)**2)):.4f} deg")
    print(f"  RMSE Delta: {np.sqrt(np.mean(delta_diff**2)):.4f} deg")
    print(f"  RMSE eps1:  {np.sqrt(np.mean((eps1_data-eps1_mod)**2)):.4f}")
    print(f"  RMSE eps2:  {np.sqrt(np.mean((eps2_data-eps2_mod)**2)):.4f}")
    print(f"  E>=1.5 eV eps1:  {np.sqrt(np.mean((eps1_data[mask_hi]-eps1_mod[mask_hi])**2)):.4f}")
    print(f"  E>=1.5 eV eps2:  {np.sqrt(np.mean((eps2_data[mask_hi]-eps2_mod[mask_hi])**2)):.4f}")


if __name__ == "__main__":
    main()