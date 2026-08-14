"""Quick ad-hoc plot for iter 5 (5 Lorentz, L4 split into L4a/L4b)."""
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

DATA_FILE = Path(r"D:\xiaorui_macOS\scripts\refellips\data\experimental\Sc.dat")
OUT_FILE = Path(__file__).parent / "sc_fit_results_iter5.png"


def main():
    arr = np.loadtxt(DATA_FILE)
    wl, aoi, psi_data, delta_data = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    E = 1240.0 / wl

    # Build iter 5 model
    sub = layer_substrate(source="model")
    dm_d = DispersionModel("Drude")
    dm_d.param_dict["wp"].value = 2.764
    dm_d.param_dict["gamma"].value = 0.467
    dm_d.param_dict["einf"].value = 0.0

    def mk_lorentz(am, br, en, einf=0.0):
        dm = DispersionModel("Lorentz")
        dm.param_dict["Am"].value = am
        dm.param_dict["Br"].value = br
        dm.param_dict["En"].value = en
        dm.param_dict["Einf"].value = einf
        for p in dm.param_dict.values():
            p.vary = False
        return dm

    sub.dispersion_models = [
        dm_d,
        mk_lorentz(2.38, 0.69, 1.29, 0.0),   # L2
        mk_lorentz(1.24, 0.88, 3.77, 0.0),   # L3
        mk_lorentz(0.12, 0.42, 1.64, 0.0),   # L4a
        mk_lorentz(1.80, 0.91, 2.03, 0.41),  # L4b (Einf vary)
        mk_lorentz(2.37, 0.52, 5.43, 0.0),   # L5
    ]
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
    ax.set_xlim(E.min(), E.max())
    ax.legend(loc="best", fontsize=9)
    ax.set_title(f"Psi (RMSE all={np.sqrt(np.mean((psi_mod-psi_data)**2)):.3f}, "
                 f"E>=1.5={np.sqrt(np.mean((psi_mod[mask_hi]-psi_data[mask_hi])**2)):.3f} deg)")

    ax = axes[0, 1]
    delta_diff = ((delta_mod - delta_data + 180) % 360) - 180
    delta_diff_hi = ((delta_mod[mask_hi] - delta_data[mask_hi] + 180) % 360) - 180
    ax.scatter(E, delta_data, s=4, c="C0", alpha=0.5, label="data")
    ax.plot(E, delta_mod, "r-", lw=1.5, label="model")
    ax.axvline(1.5, color="gray", ls="--", lw=1, alpha=0.7)
    ax.set_xlabel("Energy (eV)"); ax.set_ylabel("Delta (deg)")
    ax.set_xlim(E.min(), E.max())
    ax.legend(loc="best", fontsize=9)
    ax.set_title(f"Delta (RMSE all={np.sqrt(np.mean(delta_diff**2)):.3f}, "
                 f"E>=1.5={np.sqrt(np.mean(delta_diff_hi**2)):.3f} deg)")

    ax = axes[1, 0]
    ax.scatter(E, eps1_data, s=4, c="C0", alpha=0.5, label="data")
    ax.plot(E, eps1_mod, "r-", lw=1.5, label="model")
    ax.axvline(1.5, color="gray", ls="--", lw=1, alpha=0.7)
    ax.set_xlabel("Energy (eV)"); ax.set_ylabel("eps1")
    ax.set_xlim(E.min(), E.max())
    ax.legend(loc="best", fontsize=9)
    ax.set_title(f"eps1 (RMSE all={np.sqrt(np.mean((eps1_data-eps1_mod)**2)):.3f}, "
                 f"E>=1.5={np.sqrt(np.mean((eps1_data[mask_hi]-eps1_mod[mask_hi])**2)):.3f})")

    ax = axes[1, 1]
    ax.scatter(E, eps2_data, s=4, c="C0", alpha=0.5, label="data")
    ax.plot(E, eps2_mod, "r-", lw=1.5, label="model")
    ax.axvline(1.5, color="gray", ls="--", lw=1, alpha=0.7)
    ax.set_xlabel("Energy (eV)"); ax.set_ylabel("eps2")
    ax.set_xlim(E.min(), E.max())
    ax.legend(loc="best", fontsize=9)
    ax.set_title(f"eps2 (RMSE all={np.sqrt(np.mean((eps2_data-eps2_mod)**2)):.3f}, "
                 f"E>=1.5={np.sqrt(np.mean((eps2_data[mask_hi]-eps2_mod[mask_hi])**2)):.3f})")

    fig.suptitle("Sc experimental data fit (iter 5): Drude + 5 Lorentz (L4 split into L4a/L4b)\n"
                 "Drude(wp=2.76, gamma=0.47) + L2(1.29) + L3(3.77) + L4a(1.64) + L4b(2.03, Einf=0.41) + L5(5.43)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_FILE, dpi=120, bbox_inches="tight")
    print(f"Saved {OUT_FILE}")

    print("\n=== Iter 5 parameters ===")
    print(f"  Drude:  wp=2.7640  gamma=0.4670  einf=0")
    print(f"  L2:     Am=2.3800  Br=0.6900  En=1.2900  Einf=0")
    print(f"  L3:     Am=1.2400  Br=0.8800  En=3.7700  Einf=0")
    print(f"  L4a:    Am=0.1200  Br=0.4200  En=1.6400  Einf=0  (small)")
    print(f"  L4b:    Am=1.8000  Br=0.9100  En=2.0300  Einf=0.4100")
    print(f"  L5:     Am=2.3700  Br=0.5200  En=5.4300  Einf=0")

    # Quality
    print(f"\n=== Quality ===")
    print(f"  RMSE Psi:   {np.sqrt(np.mean((psi_mod-psi_data)**2)):.4f} deg")
    print(f"  RMSE Delta: {np.sqrt(np.mean(delta_diff**2)):.4f} deg")
    print(f"  RMSE eps1:  {np.sqrt(np.mean((eps1_data-eps1_mod)**2)):.4f}")
    print(f"  RMSE eps2:  {np.sqrt(np.mean((eps2_data-eps2_mod)**2)):.4f}")
    print(f"  E>=1.5 eV eps1:  {np.sqrt(np.mean((eps1_data[mask_hi]-eps1_mod[mask_hi])**2)):.4f}")
    print(f"  E>=1.5 eV eps2:  {np.sqrt(np.mean((eps2_data[mask_hi]-eps2_mod[mask_hi])**2)):.4f}")


if __name__ == "__main__":
    main()