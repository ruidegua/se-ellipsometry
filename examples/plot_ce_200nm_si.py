"""Plot Ce_200nm_Si.dat fit (bare Ce, AOI=65, iter 6 = best).

Re-runs iter 6 from fit_ce_bare_aoi65.py (deterministic) and produces a
2x2 publication-quality figure: Psi (data + fit + residual), Delta
(data + fit + residual), eps1 (data + fit), eps2 (data + fit).

Output: D:\\xiaorui_macOS\\scripts\\refellips\\data\\experimental\\Ce_200nm_Si\\
        fit_plot_iter6.png  (overwrites existing)

Run from repo root:
    python examples/plot_ce_200nm_si.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fit_ce_experimental import ITERS, run_one_iter

from se_ellipsometry.optics.se_forward import forward_psi_delta
from se_ellipsometry.optics.se_inversion import invert_single

DATA = Path(r"D:\xiaorui_macOS\scripts\refellips\data\experimental\Ce_200nm_Si.dat")
OUT_DIR = DATA.parent / DATA.stem   # .../experimental/Ce_200nm_Si/


def main():
    print(f"[{time.strftime('%H:%M:%S')}] Loading {DATA.name}")
    arr = np.loadtxt(DATA)
    wl, aoi, psi_data, delta_data = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    E = 1240.0 / wl
    mask_focus = E >= 1.5
    print(f"  N={len(wl)}, lambda=[{wl.min():.0f}, {wl.max():.0f}] nm, AOI={aoi[0]}")

    # Run iter 6 (best)
    iter_name, iter_spec = ITERS[6]   # "widen L3 En, L4a En bounds (Sc iter 10h hybrid)"
    print(f"[{time.strftime('%H:%M:%S')}] Re-running {iter_name}")
    t0 = time.time()
    _name, r, s, _ = run_one_iter(iter_name, iter_spec, wl, psi_data, delta_data, aoi[0])
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.2f}s: chi2_red={r.chi2_red:.4e}")

    # Forward model + inversion for both data and model
    psi_m, delta_m = forward_psi_delta(s, wl, aoi[0])
    _, _, eps1_m, eps2_m = invert_single(psi_m, delta_m, aoi[0])
    _, _, eps1_d, eps2_d = invert_single(psi_data, delta_data, aoi[0])

    # Residuals (with delta wrap to [-180, 180])
    r_psi = psi_m - psi_data
    r_del = (delta_m - delta_data + 180.0) % 360.0 - 180.0
    rmse_psi = float(np.sqrt(np.mean(r_psi[mask_focus] ** 2)))
    rmse_del = float(np.sqrt(np.mean(r_del[mask_focus] ** 2)))

    # Build figure: 3 rows x 2 cols
    #   Row 1: Psi  (data + fit + residual)
    #   Row 2: Delta (data + fit + residual)
    #   Row 3: eps1 + eps2 (data + fit) -- side by side
    fig = plt.figure(figsize=(13, 11))
    gs = fig.add_gridspec(3, 2, height_ratios=[3, 3, 2], hspace=0.32, wspace=0.28)

    def _panel_data_model_residual(ax_top, ax_res, x, dat, mod, ylabel, label,
                                    rmse_focus):
        ax_top.scatter(x, dat, s=4, c="C0", alpha=0.55, label=f"{label} (data)")
        ax_top.plot(x, mod, "-", color="C3", lw=1.5, label=f"{label} (fit)")
        ax_top.set_ylabel(ylabel)
        ax_top.set_xlim(x.max(), x.min())  # high-E on left (SE convention)
        ax_top.grid(alpha=0.3)
        ax_top.legend(loc="best", fontsize=9)
        ax_top.set_title(f"{label}  (RMSE E>=1.5 = {rmse_focus:.3f} deg)")
        # Residual
        res = mod - dat if label != "Delta" else (mod - dat + 180.0) % 360.0 - 180.0
        ax_res.axhline(0, color="k", lw=0.6)
        ax_res.plot(x, res, "o", ms=2.0, color="C0", alpha=0.6)
        ax_res.set_ylabel("residual (deg)")
        ax_res.set_xlabel("Photon energy (eV)")
        ax_res.set_xlim(x.max(), x.min())
        ax_res.grid(alpha=0.3)

    ax_psi = fig.add_subplot(gs[0, 0])
    ax_psi_res = fig.add_subplot(gs[1, 0])
    _panel_data_model_residual(ax_psi, ax_psi_res, E, psi_data, psi_m,
                                r"$\Psi$ (deg)", "Psi", rmse_psi)

    ax_del = fig.add_subplot(gs[0, 1])
    ax_del_res = fig.add_subplot(gs[1, 1])
    _panel_data_model_residual(ax_del, ax_del_res, E, delta_data, delta_m,
                                r"$\Delta$ (deg)", "Delta", rmse_del)

    # Bottom row: eps1, eps2
    ax_e1 = fig.add_subplot(gs[2, 0])
    ax_e1.scatter(E, eps1_d, s=4, c="C0", alpha=0.55, label="inverted data")
    ax_e1.plot(E, eps1_m, "-", color="C3", lw=1.5, label="model")
    ax_e1.axhline(0, color="k", lw=0.5)
    ax_e1.set_xlabel("Photon energy (eV)")
    ax_e1.set_ylabel(r"$\varepsilon_1$")
    ax_e1.set_xlim(E.max(), E.min())
    ax_e1.grid(alpha=0.3)
    ax_e1.legend(loc="best", fontsize=9)
    ax_e1.set_title(r"$\varepsilon_1(\omega)$")

    ax_e2 = fig.add_subplot(gs[2, 1])
    ax_e2.scatter(E, eps2_d, s=4, c="C0", alpha=0.55, label="inverted data")
    ax_e2.plot(E, eps2_m, "-", color="C3", lw=1.5, label="model")
    ax_e2.set_xlabel("Photon energy (eV)")
    ax_e2.set_ylabel(r"$\varepsilon_2$")
    ax_e2.set_xlim(E.max(), E.min())
    ax_e2.grid(alpha=0.3)
    ax_e2.legend(loc="best", fontsize=9)
    ax_e2.set_title(r"$\varepsilon_2(\omega)$")

    fig.suptitle(
        f"Ce_200nm_Si.dat  —  fit as bare semi-infinite Ce (AOI=65°)\n"
        f"iter 6 (1 Drude + 4 Lorentz + 1 TaucLorentz):  chi2_red = {r.chi2_red:.3e}  "
        f"RMSE Psi/Delta (E>=1.5) = {rmse_psi:.3f} / {rmse_del:.3f} deg",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    out_path = OUT_DIR / "fit_plot_iter6.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
