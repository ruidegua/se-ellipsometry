"""Automated Ce.dat fit pipeline -- Sc lessons applied, no user intervention.

Run from repo root:
    python examples/fit_ce_experimental.py

Workflow (Sc lessons baked in, decided upfront):
  iter 1: minimal Drude + 1 Lorentz
  iter 2: + L2 (low-E)                  -- more coverage
  iter 3: + L3 (high-E)                 -- 3-region coverage
  iter 4: free L2/L3/L4 En + split L4   -- Sc iter 5 lesson
  iter 5: replace L3 with TaucLorentz    -- Sc iter 8 lesson (big win)
  iter 6: widen L3 En, L4a En bounds     -- Sc iter 10h lesson (hybrid)

All 6 iters run automatically. Best (lowest chi2_red) is saved to
examples/data/oscillators_ce_iter<best>_0808.csv + plot.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make the se_ellipsometry package importable.
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from se_ellipsometry.core.layer import DispersionModel, layer_air, layer_substrate
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.fitting import fit
from se_ellipsometry.optics.se_forward import forward_psi_delta
from se_ellipsometry.optics.se_inversion import invert_single

DATA = Path(r"D:\xiaorui_macOS\scripts\refellips\data\experimental\Ce.dat")
OUT_DIR = Path(__file__).parent
DATA_OUT_DIR = OUT_DIR / "data"

# ---------------------------------------------------------------------------
# Compact oscillator helpers
# Each returns ("Kind", params_dict, bounds_dict, vary_dict)
#   - params_dict: {pname: initial_value}
#   - bounds_dict: {pname: (lb, ub)}
#   - vary_dict:   {pname: bool}  -- True means fitted, False means fixed
# ---------------------------------------------------------------------------
def Drude(wp=2.5, gamma=0.5, einf=0.0):
    return (
        "Drude",
        {"wp": wp, "gamma": gamma, "einf": einf},
        {"wp": (0.1, 10.0), "gamma": (0.1, 2.0), "einf": (0.0, 5.0)},
        {"wp": True, "gamma": True, "einf": False},
    )


def Lorentz(Am, Br, En, Einf=0.0, vary_Einf=False,
            En_bounds=(0.5, 6.0)):
    return (
        "Lorentz",
        {"Am": Am, "Br": Br, "En": En, "Einf": Einf},
        {"Am": (0.001, 50.0), "Br": (0.05, 5.0),
         "En": En_bounds, "Einf": (0.0, 5.0)},
        {"Am": True, "Br": True, "En": True, "Einf": vary_Einf},
    )


def TaucLorentz(Am, C, En, Eg, Einf=0.0, vary_Einf=False,
                En_bounds=(0.5, 6.0), Eg_bounds=(0.5, 5.0)):
    return (
        "TaucLorentz",
        {"Am": Am, "C": C, "En": En, "Eg": Eg, "Einf": Einf},
        {"Am": (0.001, 50.0), "C": (0.05, 5.0),
         "En": En_bounds, "Eg": Eg_bounds, "Einf": (0.0, 5.0)},
        {"Am": True, "C": True, "En": True, "Eg": True, "Einf": vary_Einf},
    )


# ---------------------------------------------------------------------------
# Iter sequence (Sc lessons applied, no user choice needed)
# ---------------------------------------------------------------------------
ITERS = [
    ("0:  refellips 3-osc start (Drude + 2 Lorentz from refellips fit)",
     [Drude(wp=6.363, gamma=0.700, einf=0.0),
      Lorentz(Am=27.95, Br=4.52, En=3.27, Einf=0.396, vary_Einf=True),
      Lorentz(Am=0.950, Br=0.542, En=1.114)]),

    ("1:  Drude + 1 Lorentz (minimal baseline)",
     [Drude(2.5, 0.5),
      Lorentz(3.0, 0.8, 2.0)]),

    ("2:  + L2 (low-E Lorentz)",
     [Drude(2.5, 0.5),
      Lorentz(3.0, 0.8, 1.3, En_bounds=(0.5, 3.0)),
      Lorentz(3.0, 0.8, 2.0, En_bounds=(0.5, 5.0))]),

    ("3:  + L3 (high-E Lorentz)",
     [Drude(2.5, 0.5),
      Lorentz(3.0, 0.8, 1.3, En_bounds=(0.5, 3.0)),
      Lorentz(3.0, 0.8, 2.0, En_bounds=(0.5, 5.0)),
      Lorentz(1.5, 0.8, 3.5, En_bounds=(2.0, 5.0))]),

    ("4:  free L2/L3/L4 En + split L4 (Sc iter 5 lesson)",
     [Drude(2.5, 0.5),
      Lorentz(3.0, 0.8, 1.3, En_bounds=(0.7, 2.0)),
      Lorentz(3.0, 0.8, 2.0, En_bounds=(1.5, 3.0)),
      # L4 split into L4a + L4b; L4b keeps the only vary-Einf
      Lorentz(0.5, 0.5, 1.6, En_bounds=(1.2, 2.0)),
      Lorentz(2.0, 0.8, 2.0, vary_Einf=True, En_bounds=(1.5, 2.5))]),

    ("5:  replace L3 with TaucLorentz (Sc iter 8 lesson, big win)",
     [Drude(2.5, 0.5),
      Lorentz(3.0, 0.8, 1.3, En_bounds=(0.7, 2.0)),
      # L3 now TaucLorentz: Tauc edge + Lorentz tail
      TaucLorentz(2.0, 0.8, 3.5, Eg=1.5, En_bounds=(2.5, 5.0), Eg_bounds=(0.5, 3.0)),
      Lorentz(0.5, 0.5, 1.6, En_bounds=(1.2, 2.0)),
      Lorentz(2.0, 0.8, 2.0, vary_Einf=True, En_bounds=(1.5, 2.5))]),

    ("6:  widen L3 En, L4a En bounds (Sc iter 10h lesson, hybrid)",
     [Drude(2.5, 0.5),
      Lorentz(3.0, 0.8, 1.3, En_bounds=(0.7, 2.0)),
      # Wider TL En bounds (was 2.5-5.0, now 2.5-5.5)
      TaucLorentz(2.0, 0.8, 3.5, Eg=1.5, En_bounds=(2.5, 5.5), Eg_bounds=(0.5, 3.0)),
      # Wider L4a En bounds (was 1.2-2.0, now 0.8-2.3)
      Lorentz(0.5, 0.5, 1.6, En_bounds=(0.8, 2.3)),
      Lorentz(2.0, 0.8, 2.0, vary_Einf=True, En_bounds=(1.5, 2.5))]),
]


def build_structure(osc_specs):
    """Build a Structure (substrate + air) from compact oscillator specs."""
    sub = layer_substrate(source="model", name="Ce-sub")
    sub.dispersion_models = []
    for kind, params, bounds, vary in osc_specs:
        dm = DispersionModel(kind)
        for pname, val in params.items():
            prm = dm.param_dict[pname]
            prm.value = float(val)
            prm.vary = vary.get(pname, True)
            if pname in bounds:
                prm.bounds = bounds[pname]
        sub.dispersion_models.append(dm)
    return Structure([sub, layer_air()])


def run_one_iter(name, osc_specs, wl, psi, delta, aoi, max_nfev=600):
    """Run a single iter, return (name, FitResult, Structure, recovered_params_dict)."""
    s = build_structure(osc_specs)
    result = fit(s, wl, psi, delta, aoi=aoi, n_starts=5, max_nfev=max_nfev)

    # Capture recovered params per model_idx (post-fit values)
    recovered = []
    for mi, dm in enumerate(s.layers[0].dispersion_models, start=1):
        for pname, prm in dm.param_dict.items():
            recovered.append({
                "model_idx": mi, "kind": dm.kind, "pname": pname,
                "value": prm.value, "vary": prm.vary,
                "lb": prm.bounds.lb, "ub": prm.bounds.ub,
            })
    return name, result, s, recovered


def main():
    print("=" * 70)
    print("Ce.dat automated fit pipeline (Sc lessons applied)")
    print("=" * 70)

    # 1) Load data
    arr = np.loadtxt(DATA)
    wl, aoi, psi_data, delta_data = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    E = 1240.0 / wl
    mask_focus = E >= 1.5
    print(f"\n[Data] Ce.dat: {len(wl)} pts, wl [{wl.min():.0f}, {wl.max():.0f}] nm, "
          f"E [{E.min():.3f}, {E.max():.3f}] eV, AOI={aoi[0]}")
    print(f"        psi [{psi_data.min():.2f}, {psi_data.max():.2f}], "
          f"delta [{delta_data.min():.2f}, {delta_data.max():.2f}]")
    print(f"        focus region (E>=1.5 eV): {mask_focus.sum()} pts")

    # 2) Run all iters
    DATA_OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for name, spec in ITERS:
        print(f"\n[Running] {name}")
        n, r, s, rec = run_one_iter(name, spec, wl, psi_data, delta_data, aoi[0])
        # Compute RMSE on focus region (E>=1.5)
        psi_m, delta_m = forward_psi_delta(s, wl, aoi[0])
        rmse_psi = float(np.sqrt(np.mean((psi_m[mask_focus] - psi_data[mask_focus])**2)))
        rmse_del = float(np.sqrt(np.mean(((delta_m[mask_focus] - delta_data[mask_focus] + 180) % 360 - 180)**2)))
        print(f"    chi2_red = {r.chi2_red:.4e}  nfev = {r.nfev}  status = {r.status}")
        print(f"    RMSE psi/Δ (E>=1.5) = {rmse_psi:.3f} / {rmse_del:.3f} deg")
        results.append((n, r, s, rec, rmse_psi, rmse_del))

    # 3) Pick best (lowest chi2_red)
    best = min(results, key=lambda x: x[1].chi2_red)
    best_name, best_r, best_s, best_rec, _best_rpsi, _best_rdel = best
    best_iter_num = int(best_name.split(":")[0].strip())

    # 4) Save best: CSV + plot
    csv_path = DATA_OUT_DIR / f"oscillators_ce_iter{best_iter_num}_0808.csv"
    with open(csv_path, "w", newline="") as f:
        import csv
        w = csv.writer(f)
        w.writerow(["model_idx", "kind", "pname", "value", "vary", "lb", "ub"])
        for r in best_rec:
            w.writerow([r["model_idx"], r["kind"], r["pname"],
                        f"{r['value']:.6g}", r["vary"],
                        f"{r['lb']:.6g}", f"{r['ub']:.6g}"])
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
        ax.set_title(f"{ti} (RMSE E>=1.5: {np.sqrt(np.mean((mod[mask_focus]-dat[mask_focus])**2)):.3f})")
    fig.suptitle(f"Ce.dat fit (best = iter {best_iter_num}): chi2_red = {best_r.chi2_red:.4e}\n"
                 "Model = 1 Drude + 5 osc (L2 + TaucLorentz + L4a + L4b + L5)"
                 if best_iter_num == 5 or best_iter_num == 6 else
                 f"Ce.dat fit (best = iter {best_iter_num}): chi2_red = {best_r.chi2_red:.4e}",
                 fontsize=11)
    fig.tight_layout()
    plot_path = OUT_DIR / "sc_fit_results_ce.png"
    fig.savefig(plot_path, dpi=120, bbox_inches="tight")
    print(f"[Saved] {plot_path}")

    # 5) Report
    print(f"\n{'=' * 70}")
    print("SUMMARY (sorted by chi2_red, best first)")
    print("=" * 70)
    sorted_res = sorted(results, key=lambda x: x[1].chi2_red)
    for n, r, _, _, rpsi, rdel in sorted_res:
        marker = " <-- BEST" if n == best_name else ""
        print(f"  {n:55s} chi2_red={r.chi2_red:.4e}  RMSE(ψ/Δ)={rpsi:.3f}/{rdel:.3f}{marker}")
    print()
    print(f"Best iter: {best_name}")
    print(f"Snapshot: {csv_path}")
    print(f"Plot:     {plot_path}")
    print("\nRecovered parameters (best):")
    for r in best_rec:
        b = r['lb']
        bb = r['ub']
        vv = "T" if r['vary'] else "F"
        print(f"  [{r['model_idx']}] {r['kind']:12s} {r['pname']:5s} = {r['value']:8.4g}  vary={vv}  bounds=[{b:6.3g}, {bb:6.3g}]")


if __name__ == "__main__":
    main()
