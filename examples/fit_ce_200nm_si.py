"""Fit 200nm Ce film on Si (Ce_200nm_Si.dat, AOI=65 deg).

Structure: air | 200nm Ce film (multi-oscillator) | Si substrate
Substrate: Si via refractiveindex.info DB (Si.Aspnes)
Ce film: Drude + Lorentz/TaucLorentz oscillators (Sc lessons baked in)

Workflow: same as fit_ce_experimental.py -- 6 iters, pick best by chi2_red.
Output: data/oscillators_ce_film_iter<best>_0814.csv + plot.

Run from repo root:
    python examples/fit_ce_200nm_si.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from se_ellipsometry.core.layer import (
    DispersionModel,
    Layer,
    layer_air,
    layer_substrate,
)
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.fitting import fit
from se_ellipsometry.optics.se_forward import forward_psi_delta
from se_ellipsometry.optics.se_inversion import invert_single

DATA = Path(r"D:\xiaorui_macOS\scripts\refellips\data\experimental\Ce_200nm_Si.dat")
OUT_DIR = Path(__file__).parent
DATA_OUT_DIR = OUT_DIR / "data"

# Known film thickness (design value, allowed to vary +/-20 A in fit)
FILM_THICKNESS_A = 200.0
FILM_THICKNESS_BOUNDS = (180.0, 220.0)


# ---------------------------------------------------------------------------
# Compact oscillator helpers (same as fit_ce_experimental.py)
# ---------------------------------------------------------------------------
def Drude(wp=2.5, gamma=0.5, einf=0.0):
    return ("Drude", {"wp": wp, "gamma": gamma, "einf": einf},
            {"wp": (0.1, 10.0), "gamma": (0.1, 2.0), "einf": (0.0, 5.0)},
            {"wp": True, "gamma": True, "einf": False})


def Lorentz(Am, Br, En, Einf=0.0, vary_Einf=False, En_bounds=(0.5, 6.0)):
    return ("Lorentz", {"Am": Am, "Br": Br, "En": En, "Einf": Einf},
            {"Am": (0.001, 50.0), "Br": (0.05, 5.0), "En": En_bounds, "Einf": (0.0, 5.0)},
            {"Am": True, "Br": True, "En": True, "Einf": vary_Einf})


def TaucLorentz(Am, C, En, Eg, Einf=0.0, vary_Einf=False,
                En_bounds=(0.5, 6.0), Eg_bounds=(0.5, 5.0)):
    return ("TaucLorentz", {"Am": Am, "C": C, "En": En, "Eg": Eg, "Einf": Einf},
            {"Am": (0.001, 50.0), "C": (0.05, 5.0), "En": En_bounds, "Eg": Eg_bounds, "Einf": (0.0, 5.0)},
            {"Am": True, "C": True, "En": True, "Eg": True, "Einf": vary_Einf})


# ---------------------------------------------------------------------------
# Iter sequence (Sc lessons baked in, mirroring fit_ce_experimental.py)
# iter 0: refellips 3-osc from Ce.dat fit as initial values
# ---------------------------------------------------------------------------
ITERS = [
    ("0:  refellips 3-osc start (1 Drude + 2 Lorentz from Ce.dat fit)",
     [Drude(wp=6.363, gamma=0.700, einf=0.0),
      Lorentz(Am=27.95, Br=4.52, En=3.27, Einf=0.396, vary_Einf=True),
      Lorentz(Am=0.950, Br=0.542, En=1.114)]),

    ("1:  1 Drude + 1 Lorentz (minimal baseline)",
     [Drude(2.5, 0.5), Lorentz(3.0, 0.8, 2.0)]),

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
      Lorentz(0.5, 0.5, 1.6, En_bounds=(1.2, 2.0)),
      Lorentz(2.0, 0.8, 2.0, vary_Einf=True, En_bounds=(1.5, 2.5))]),

    ("5:  replace L3 with TaucLorentz (Sc iter 8 lesson)",
     [Drude(2.5, 0.5),
      Lorentz(3.0, 0.8, 1.3, En_bounds=(0.7, 2.0)),
      TaucLorentz(2.0, 0.8, 3.5, Eg=1.5, En_bounds=(2.5, 5.0), Eg_bounds=(0.5, 3.0)),
      Lorentz(0.5, 0.5, 1.6, En_bounds=(1.2, 2.0)),
      Lorentz(2.0, 0.8, 2.0, vary_Einf=True, En_bounds=(1.5, 2.5))]),

    ("6:  widen L3 En, L4a En bounds (Sc iter 10h hybrid)",
     [Drude(2.5, 0.5),
      Lorentz(3.0, 0.8, 1.3, En_bounds=(0.7, 2.0)),
      TaucLorentz(2.0, 0.8, 3.5, Eg=1.5, En_bounds=(2.5, 5.5), Eg_bounds=(0.5, 3.0)),
      Lorentz(0.5, 0.5, 1.6, En_bounds=(0.8, 2.3)),
      Lorentz(2.0, 0.8, 2.0, vary_Einf=True, En_bounds=(1.5, 2.5))]),
]


def build_film_layer(osc_specs, name="Ce-film"):
    """Build the Ce film layer (model source, 200nm thickness)."""
    layer = Layer(name=name, source="model")
    layer.dispersion_models = []
    for kind, params, bounds, vary in osc_specs:
        dm = DispersionModel(kind)
        for pname, val in params.items():
            prm = dm.param_dict[pname]
            prm.value = float(val)
            prm.vary = vary.get(pname, True)
            if pname in bounds:
                prm.bounds = bounds[pname]
        layer.dispersion_models.append(dm)
    # Thickness: vary around design value
    layer.thickness_param.value = FILM_THICKNESS_A
    layer.thickness_param.bounds = FILM_THICKNESS_BOUNDS
    layer.thickness_param.vary = True
    layer.thickness = layer.thickness_param.value
    return layer


def build_si_substrate():
    """Build the Si substrate layer via refractiveindex.info DB."""
    sub = layer_substrate(source="db", name="Si-sub")
    sub.db_shelf = "main"
    sub.db_book = "Si"
    sub.db_page = "Aspnes"  # Si.Aspnes: 0.14-5.5 eV, covers 244-1700 nm
    return sub


def build_structure(osc_specs):
    """Build Structure: [Si substrate, Ce film, air ambient]."""
    si_sub = build_si_substrate()
    ce_film = build_film_layer(osc_specs)
    return Structure([si_sub, ce_film, layer_air()])


def recover_csv_rows(structure):
    """Build CSV rows for all oscillators + film thickness.

    Substrate (Si DB) is fixed (no vary); the CSV only contains the Ce film
    oscillators (model_idx 1..N for the film) plus the thickness row.
    Convention: model_idx 1 = Drude, 2+ = Lorentz/TL, then a thickness row
    with kind='Film' for clarity.
    """
    rows = []
    film = structure.layers[1]  # Si (0), film (1), air (2)
    for mi, dm in enumerate(film.dispersion_models, start=1):
        for pname, prm in dm.param_dict.items():
            rows.append({
                "model_idx": mi,
                "kind": "Film_" + dm.kind,
                "pname": pname,
                "value": prm.value,
                "vary": prm.vary,
                "lb": prm.bounds.lb,
                "ub": prm.bounds.ub,
            })
    # Film thickness as a special row (model_idx = N+1, kind='Film')
    rows.append({
        "model_idx": len(film.dispersion_models) + 1,
        "kind": "Film",
        "pname": "thickness_A",
        "value": film.thickness,
        "vary": film.thickness_param.vary,
        "lb": film.thickness_param.bounds.lb,
        "ub": film.thickness_param.bounds.ub,
    })
    return rows


def run_one_iter(name, osc_specs, wl, psi, delta, aoi, max_nfev=600):
    s = build_structure(osc_specs)
    result = fit(s, wl, psi, delta, aoi=aoi, n_starts=5, max_nfev=max_nfev)
    return name, result, s


def main():
    print("=" * 70)
    print("Ce_200nm_Si.dat fit pipeline (200nm Ce film on Si, AOI=65)")
    print("=" * 70)

    arr = np.loadtxt(DATA)
    wl, aoi, psi_data, delta_data = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    E = 1240.0 / wl
    mask_focus = E >= 1.5
    print(f"\n[Data] {DATA.name}: {len(wl)} pts, wl [{wl.min():.0f}, {wl.max():.0f}] nm, "
          f"E [{E.min():.3f}, {E.max():.3f}] eV, AOI={aoi[0]}")
    print(f"        psi [{psi_data.min():.2f}, {psi_data.max():.2f}], "
          f"delta [{delta_data.min():.2f}, {delta_data.max():.2f}]")
    print(f"        focus region (E>=1.5 eV): {mask_focus.sum()} pts")

    DATA_OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for name, spec in ITERS:
        print(f"\n[Running] {name}")
        try:
            n, r, s = run_one_iter(name, spec, wl, psi_data, delta_data, aoi[0])
        except Exception as e:
            print(f"  FAILED: {e}")
            continue
        # RMSE on focus region
        psi_m, delta_m = forward_psi_delta(s, wl, aoi[0])
        rmse_psi = float(np.sqrt(np.mean((psi_m[mask_focus] - psi_data[mask_focus]) ** 2)))
        rmse_del = float(np.sqrt(np.mean(((delta_m[mask_focus] - delta_data[mask_focus] + 180) % 360 - 180) ** 2)))
        film_thick = s.layers[1].thickness
        print(f"    chi2_red = {r.chi2_red:.4e}  nfev = {r.nfev}  status = {r.status}")
        print(f"    RMSE psi/Delta (E>=1.5) = {rmse_psi:.3f} / {rmse_del:.3f} deg")
        print(f"    Film thickness = {film_thick:.2f} A")
        results.append((n, r, s, rmse_psi, rmse_del, film_thick))

    if not results:
        print("All iters failed -- aborting.")
        return

    # Pick best by chi2_red
    best = min(results, key=lambda x: x[1].chi2_red)
    best_name, best_r, best_s, _best_rpsi, _best_rdel, best_thick = best
    best_iter_num = int(best_name.split(":")[0].strip())

    # Save best CSV (film oscillators + thickness)
    csv_path = DATA_OUT_DIR / f"oscillators_ce_film_iter{best_iter_num}_0814.csv"
    with open(csv_path, "w", newline="") as f:
        import csv
        w = csv.writer(f)
        w.writerow(["model_idx", "kind", "pname", "value", "vary", "lb", "ub"])
        for r in recover_csv_rows(best_s):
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
        ax.set_title(f"{ti} (RMSE E>=1.5: {np.sqrt(np.mean((mod[mask_focus] - dat[mask_focus]) ** 2)):.3f})")
    fig.suptitle(f"Ce_200nm_Si.dat fit (best = iter {best_iter_num}, AOI=65): chi2_red = {best_r.chi2_red:.4e}\n"
                 f"Structure: air | Ce film ({best_thick:.1f} A) | Si (DB.Aspnes)",
                 fontsize=11)
    fig.tight_layout()
    plot_path = OUT_DIR / "sc_fit_results_ce_film.png"
    fig.savefig(plot_path, dpi=120, bbox_inches="tight")
    print(f"[Saved] {plot_path}")

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY (sorted by chi2_red, best first)")
    print("=" * 70)
    sorted_res = sorted(results, key=lambda x: x[1].chi2_red)
    for n, r, _, rpsi, rdel, t in sorted_res:
        marker = " <-- BEST" if n == best_name else ""
        print(f"  {n:60s} chi2={r.chi2_red:.4e} RMSE={rpsi:.3f}/{rdel:.3f} t={t:.1f}A{marker}")
    print(f"\nBest: {best_name}")
    print(f"  CSV: {csv_path}")
    print(f"  Plot: {plot_path}")


if __name__ == "__main__":
    main()
