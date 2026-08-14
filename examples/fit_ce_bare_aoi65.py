"""Fit Ce_200nm_Si.dat as BARE semi-infinite Ce substrate (AOI=65).

Same model + iter sequence as fit_ce_experimental.py (1 Drude + N oscillators),
just point at Ce_200nm_Si.dat and AOI=65.

The "200nm Ce film on Si" description is ignored -- treat the sample as a
semi-infinite Ce bulk substrate (this is what the user asked for on 2026-08-14).

Reuses Drude/Lorentz/TaucLorentz helpers + ITERS list from fit_ce_experimental
to keep model / iter evolution identical to the bare-Ce.dat pipeline.

Run from repo root:
    python examples/fit_ce_bare_aoi65.py
"""
from __future__ import annotations

import sys
import csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reuse everything from fit_ce_experimental.py
from fit_ce_experimental import (
    Drude, Lorentz, TaucLorentz,
    ITERS, build_structure, run_one_iter,
)
from se_ellipsometry.optics.se_forward import forward_psi_delta
from se_ellipsometry.optics.se_inversion import invert_single

DATA = Path(r"D:\xiaorui_macOS\scripts\refellips\data\experimental\Ce_200nm_Si.dat")
# Per MEMORY.md rule (2026-08-14): outputs go in a dedicated subfolder next to
# the source data, not in the se-ellipsometry/examples/data/ tree.
OUT_DIR = DATA.parent / DATA.stem   # .../experimental/Ce_200nm_Si/
DATA_OUT_DIR = OUT_DIR              # alias for clarity
TAG = "0814_aoi65"   # distinguish from the bare-Ce.dat (AOI=70) results


def main():
    print("=" * 70)
    print("Ce_200nm_Si.dat -- treated as BARE semi-infinite Ce (AOI=65)")
    print("=" * 70)

    arr = np.loadtxt(DATA)
    wl, aoi, psi_data, delta_data = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    E = 1240.0 / wl
    mask_focus = E >= 1.5
    print(f"\n[Data] {DATA.name}: {len(wl)} pts, wl [{wl.min():.0f}, {wl.max():.0f}] nm, "
          f"E [{E.min():.3f}, {E.max():.3f}] eV, AOI={aoi[0]}")
    print(f"        psi [{psi_data.min():.2f}, {psi_data.max():.2f}], "
          f"delta [{delta_data.min():.2f}, {delta_data.max():.2f}]")

    DATA_OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for name, spec in ITERS:
        print(f"\n[Running] {name}")
        try:
            n, r, s, _recovered = run_one_iter(name, spec, wl, psi_data, delta_data, aoi[0])
        except Exception as e:
            print(f"  FAILED: {e}")
            continue
        psi_m, delta_m = forward_psi_delta(s, wl, aoi[0])
        rmse_psi = float(np.sqrt(np.mean((psi_m[mask_focus] - psi_data[mask_focus]) ** 2)))
        rmse_del = float(np.sqrt(np.mean(((delta_m[mask_focus] - delta_data[mask_focus] + 180) % 360 - 180) ** 2)))
        print(f"    chi2_red = {r.chi2_red:.4e}  nfev = {r.nfev}  status = {r.status}")
        print(f"    RMSE psi/Delta (E>=1.5) = {rmse_psi:.3f} / {rmse_del:.3f} deg")
        results.append((n, r, s, rmse_psi, rmse_del))

    if not results:
        print("All iters failed -- aborting.")
        return

    best = min(results, key=lambda x: x[1].chi2_red)
    best_name, best_r, best_s, best_rpsi, best_rdel = best
    best_iter_num = int(best_name.split(":")[0].strip())

    # Save best CSV (substrate oscillators)
    csv_path = OUT_DIR / f"oscillators_iter{best_iter_num}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_idx", "kind", "pname", "value", "vary", "lb", "ub"])
        for mi, dm in enumerate(best_s.layers[0].dispersion_models, start=1):
            for pname, prm in dm.param_dict.items():
                w.writerow([mi, dm.kind, pname,
                            f"{prm.value:.6g}", prm.vary,
                            f"{prm.bounds.lb:.6g}", f"{prm.bounds.ub:.6g}"])
    print(f"\n[Saved] {csv_path}")

    # Plot best
    psi_b, delta_b = forward_psi_delta(best_s, wl, aoi[0])
    _, _, eps1_b, eps2_b = invert_single(psi_b, delta_b, aoi[0])
    _, _, eps1_d, eps2_d = invert_single(psi_data, delta_data, aoi[0])
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, dat, mod, yl, ti in [
        (axes[0, 0], psi_data, psi_b, "Psi (deg)", "Psi"),
        (axes[0, 1], delta_data, delta_b, "Delta (deg)", "Delta"),
        (axes[1, 0], eps1_d, eps1_b, "eps1", "eps1"),
        (axes[1, 1], eps2_d, eps2_b, "eps2", "eps2"),
    ]:
        ax.scatter(E, dat, s=4, c="C0", alpha=0.5, label="data")
        ax.plot(E, mod, "r-", lw=1.5, label="model")
        ax.axvline(1.5, color="gray", ls="--", lw=1, alpha=0.7)
        ax.set_xlabel("Energy (eV)")
        ax.set_ylabel(yl)
        ax.set_xlim(E.min(), E.max())
        ax.legend(loc="best", fontsize=9)
        ax.set_title(f"{ti} (RMSE E>=1.5: {np.sqrt(np.mean((mod[mask_focus] - dat[mask_focus]) ** 2)):.3f})")
    fig.suptitle(f"Ce_200nm_Si.dat (BARE Ce, AOI=65) iter {best_iter_num}: chi2_red = {best_r.chi2_red:.4e}",
                 fontsize=11)
    fig.tight_layout()
    plot_path = OUT_DIR / "fit_plot_iter{best_iter_num}.png"
    fig.savefig(plot_path, dpi=120, bbox_inches="tight")
    print(f"[Saved] {plot_path}")

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY (sorted by chi2_red, best first)")
    print("=" * 70)
    sorted_res = sorted(results, key=lambda x: x[1].chi2_red)
    for n, r, _, rpsi, rdel in sorted_res:
        marker = " <-- BEST" if n == best_name else ""
        print(f"  {n:55s} chi2={r.chi2_red:.4e} RMSE={rpsi:.3f}/{rdel:.3f}{marker}")
    # Write a markdown summary alongside the CSV (per MEMORY.md rule:
    # "振子参数 CSV 格式按 se-ellipsometry 标准" -> uncertainties go in MD,
    # not the CSV itself)
    summary_path = OUT_DIR / f"fit_summary_iter{best_iter_num}.md"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"# Ce_200nm_Si.dat fit summary (iter {best_iter_num}, AOI=65)\n\n")
        f.write(f"- chi2_red = {best_r.chi2_red:.4e}\n")
        f.write(f"- RMSE Psi (E>=1.5) = {best_rpsi:.4f} deg\n")
        f.write(f"- RMSE Delta (E>=1.5) = {best_rdel:.4f} deg\n")
        f.write(f"- nfev = {best_r.nfev}, status = {best_r.status}\n")
        f.write(f"- Model: 1 Drude + 5 oscillators (Sc iter 10h hybrid layout)\n\n")
        f.write(f"CSV: {csv_path.name}\n")
        f.write(f"Plot: {plot_path.name}\n")
    print(f"[Saved] {summary_path}")

    print(f"\nBest: {best_name}")
    print(f"  CSV: {csv_path}")
    print(f"  Plot: {plot_path}")
    print(f"  Summary: {summary_path}")


if __name__ == "__main__":
    main()