"""Fit experimental Sc data (semi-infinite substrate) using Drude + Lorentz oscillators.

Iteration 1:
- Load Sc.dat (wl/AOI/psi/delta)
- Load initial oscillator params from oscillators_sc_testFIT_0808.csv
  (1 Drude + 4 Lorentz; only Lorentz #4 has Einf vary [0.5, 20])
- Filter to E > 1.5 eV per user spec
- Invert psi/delta -> (eps1, eps2) for visualization
- Fit psi/delta with default settings
- Report: recovered params, overall + E>1.5 eV RMSE on psi/delta,
  eps1/eps2 fit quality (data inverted vs model)

Run from repo root:
    python examples/fit_sc_experimental.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from se_ellipsometry.core.dispersion import Drude, Lorentz
from se_ellipsometry.core.layer import DispersionModel, layer_air, layer_substrate
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.fitting import fit
from se_ellipsometry.optics.se_forward import forward_psi_delta
from se_ellipsometry.optics.se_inversion import invert_single

DATA_FILE = Path(r"D:\xiaorui_macOS\scripts\refellips\data\experimental\Sc.dat")
CSV_FILE = Path(r"D:\xiaorui_macOS\scripts\refellips\data\experimental\oscillators_sc_testFIT_0808.csv")
E_FOCUS = 1.5  # eV


def load_sc_dat(path: Path):
    """Sc.dat: 4 cols = wavelength_nm, AOI, psi_deg, delta_deg (1224 pts)."""
    arr = np.loadtxt(path)
    wl = arr[:, 0]
    aoi = arr[:, 1]
    psi = arr[:, 2]
    delta = arr[:, 3]
    return wl, aoi, psi, delta


def load_oscillator_csv(path: Path):
    """Parse oscillator CSV -> list of (kind, dict-of-params).

    Each row: model_idx,kind,pname,value,vary,lb,ub
    Returns list of (kind, params) where params is dict like
    {pname: {value, vary, lb, ub}}.
    """
    import csv
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({
                "model_idx": int(r["model_idx"]),
                "kind": r["kind"],
                "pname": r["pname"],
                "value": float(r["value"]),
                "vary": r["vary"].strip().lower() == "true",
                "lb": float(r["lb"]),
                "ub": float(r["ub"]),
            })
    models = {}
    for r in rows:
        idx = r["model_idx"]
        if idx not in models:
            models[idx] = {"kind": r["kind"], "params": {}}
        models[idx]["params"][r["pname"]] = {
            "value": r["value"], "vary": r["vary"], "lb": r["lb"], "ub": r["ub"],
        }
    # Stable order
    return [models[i] for i in sorted(models)]


def build_substrate(models_spec):
    """Build a model substrate layer with Drude + Lorentz dispersion models.

    models_spec: list of {"kind": "Drude"|"Lorentz", "params": {...}}
    Each param dict has {pname: {value, vary, lb, ub}}.
    """
    sub = layer_substrate(source="model")
    sub.dispersion_models = []
    for m in models_spec:
        kind = m["kind"]
        if kind == "Drude":
            dm = DispersionModel("Drude")
            for pname, p in m["params"].items():
                if pname in dm.param_dict:
                    prm = dm.param_dict[pname]
                    prm.value = p["value"]
                    prm.vary = p["vary"]
                    prm.bounds = (p["lb"], p["ub"])
        elif kind == "Lorentz":
            dm = DispersionModel("Lorentz")
            for pname, p in m["params"].items():
                if pname in dm.param_dict:
                    prm = dm.param_dict[pname]
                    prm.value = p["value"]
                    prm.vary = p["vary"]
                    prm.bounds = (p["lb"], p["ub"])
        elif kind == "TaucLorentz":
            dm = DispersionModel("TaucLorentz")
            for pname, p in m["params"].items():
                if pname in dm.param_dict:
                    prm = dm.param_dict[pname]
                    prm.value = p["value"]
                    prm.vary = p["vary"]
                    prm.bounds = (p["lb"], p["ub"])
        else:
            raise ValueError(f"Unsupported kind: {kind}")
        sub.dispersion_models.append(dm)
    return sub


def report(name, structure, wl, psi_meas, delta_meas, aoi, e_focus=E_FOCUS):
    """Compute forward + report fit quality overall and above E_FOCUS."""
    psi_pred, delta_pred = forward_psi_delta(structure, wl, aoi)
    E = 1240.0 / wl
    mask_hi = E >= e_focus

    def rmse(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    rmse_psi_all = rmse(psi_pred, psi_meas)
    rmse_del_all = rmse(((delta_pred - psi_meas * 0) + 180) % 360 - 180,
                         ((delta_meas - psi_meas * 0) + 180) % 360 - 180)
    # Proper delta wrap
    r_del = ((delta_pred - delta_meas + 180) % 360) - 180
    rmse_del_all = float(np.sqrt(np.mean(r_del ** 2)))
    rmse_psi_hi = rmse(psi_pred[mask_hi], psi_meas[mask_hi])
    r_del_hi = ((delta_pred[mask_hi] - delta_meas[mask_hi] + 180) % 360) - 180
    rmse_del_hi = float(np.sqrt(np.mean(r_del_hi ** 2)))

    print(f"\n=== {name} ===")
    print(f"  N total = {len(wl)}, N(E>={e_focus} eV) = {int(mask_hi.sum())}")
    print(f"  RMSE Psi: all = {rmse_psi_all:.4f}, E>={e_focus} eV = {rmse_psi_hi:.4f} deg")
    print(f"  RMSE Del: all = {rmse_del_all:.4f}, E>={e_focus} eV = {rmse_del_hi:.4f} deg")

    # eps1/eps2 from model vs from inversion of data
    n_mod, k_mod = None, None
    return {
        "rmse_psi_all": rmse_psi_all, "rmse_psi_hi": rmse_psi_hi,
        "rmse_del_all": rmse_del_all, "rmse_del_hi": rmse_del_hi,
    }


def report_eps_quality(structure, wl, psi_meas, delta_meas, aoi, e_focus=E_FOCUS):
    """Compare inverted (eps1, eps2) from data vs from model."""
    # Invert data
    n_data, k_data, eps1_data, eps2_data = invert_single(psi_meas, delta_meas, aoi)
    # Forward model -> eps1/eps2 via structure
    # For semi-infinite substrate with air ambient, model psi/delta -> invert gives model eps
    psi_mod, delta_mod = forward_psi_delta(structure, wl, aoi)
    n_mod, k_mod, eps1_mod, eps2_mod = invert_single(psi_mod, delta_mod, aoi)

    E = 1240.0 / wl
    mask_hi = E >= e_focus

    def safe_rmse(a, b, m):
        return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))

    print(f"\n=== eps1/eps2 quality ===")
    print(f"  eps1 RMSE: all = {safe_rmse(eps1_data, eps1_mod, np.ones_like(eps1_data, dtype=bool)):.4f}, "
          f"E>={e_focus} eV = {safe_rmse(eps1_data, eps1_mod, mask_hi):.4f}")
    print(f"  eps2 RMSE: all = {safe_rmse(eps2_data, eps2_mod, np.ones_like(eps2_data, dtype=bool)):.4f}, "
          f"E>={e_focus} eV = {safe_rmse(eps2_data, eps2_mod, mask_hi):.4f}")
    print(f"  At E=2.0 eV: eps1_data={eps1_data[75]:.3f} vs eps1_mod={eps1_mod[75]:.3f}, "
          f"eps2_data={eps2_data[75]:.3f} vs eps2_mod={eps2_mod[75]:.3f}")
    print(f"  At E=3.0 eV: eps1_data={eps1_data[25]:.3f} vs eps1_mod={eps1_mod[25]:.3f}, "
          f"eps2_data={eps2_data[25]:.3f} vs eps2_mod={eps2_mod[25]:.3f}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--iteration", type=int, default=1,
                        help="Iteration number (1=initial, 2=loosen Einf+add L6, ...)")
    parser.add_argument("--iter_sub", type=str, default='', choices=['', 'a', 'b', 'c', 'd', 'e', 'h'],
                        help="Sub-variant (a=add L6, b=shift TL En, c=both, d=L4b->TL, e=global research, h=hybrid widen L3/L4a)")
    parser.add_argument("--max_nfev", type=int, default=300,
                        help="Max function evaluations per start (default 300)")
    parser.add_argument("--apply_to_substrate", action="store_true",
                        help="Apply previous fit to substrate (default off in iteration 1)")
    args = parser.parse_args()

    wl, aoi, psi, delta = load_sc_dat(DATA_FILE)
    E = 1240.0 / wl
    print(f"Loaded Sc.dat: {len(wl)} pts, wl [{wl.min():.1f}, {wl.max():.1f}] nm, "
          f"E [{E.min():.3f}, {E.max():.3f}] eV, AOI={aoi[0]}")

    models_spec = load_oscillator_csv(CSV_FILE)
    print(f"\nLoaded {len(models_spec)} oscillators from CSV:")
    for i, m in enumerate(models_spec, 1):
        vary_n = sum(1 for p in m["params"].values() if p["vary"])
        total_n = len(m["params"])
        print(f"  {i}. {m['kind']}: {vary_n}/{total_n} vary")

    # ===== Iteration-specific adjustments =====
    if args.iteration >= 2:
        # Adjust L4 Einf lower bound to 0 (per spec: bounds 0-20)
        for p in models_spec[3]["params"].values():
            if pname_in_param := (p.get("lb") if False else None):
                pass
        l4 = models_spec[3]
        l4["params"]["Einf"]["lb"] = 0.0
        print(f"\n[iter {args.iteration}] Lowered L4 Einf lb: 0.5 -> 0.0")

    if args.iteration >= 2:
        # Add Lorentz #6 in 2-3 eV range to fill the gap
        models_spec.append({
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 2.0,  "vary": True,  "lb": 0.001, "ub": 200.0},
                "Br":   {"value": 0.5,  "vary": True,  "lb": 0.005, "ub": 10.0},
                "En":   {"value": 2.5,  "vary": True,  "lb": 0.05,  "ub": 15.0},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,   "ub": 20.0},
            },
        })
        print(f"[iter {args.iteration}] Added Lorentz #6: Am=2, Br=0.5, En=2.5, Einf=0")

    # ===== Iteration 3: move L6 + add L7 + tighten bounds =====
    if args.iteration >= 3:
        # Apply iter 2 fit -> new starting values + tightened bounds
        # Iter 2 fitted values (from previous run):
        iter2_fit = {
            "Drude": {"wp": 2.557, "gamma": 0.366, "einf": 0.0},
            "Lorentz_2": {"Am": 3.42, "Br": 0.80, "En": 1.31, "Einf": 0.0},  # En fixed
            "Lorentz_3": {"Am": 1.58, "Br": 0.95, "En": 3.76, "Einf": 0.0},
            "Lorentz_4": {"Am": 2.55, "Br": 0.92, "En": 1.88, "Einf": 0.47},
            "Lorentz_5": {"Am": 1.74, "Br": 0.47, "En": 5.35, "Einf": 0.0},
            "Lorentz_6": {"Am": 0.003, "Br": 0.256, "En": 2.32, "Einf": 0.0},
        }

        def tighten_lb_ub(val, factor_lo=0.7, factor_hi=1.3,
                          floor_lo=None, floor_hi=None):
            lo = val * factor_lo
            hi = val * factor_hi
            if floor_lo is not None:
                lo = max(lo, floor_lo)
            if floor_hi is not None:
                hi = max(hi, floor_hi, val)
            return lo, hi

        # Update Drude (idx 1)
        d = models_spec[0]["params"]
        for pname, p in d.items():
            v = iter2_fit["Drude"][pname]
            p["value"] = v
            if p["vary"]:
                lo, hi = tighten_lb_ub(v, 0.7, 1.3)
                p["lb"], p["ub"] = lo, hi
                print(f"  [iter {args.iteration}] Drude.{pname}: tighten bounds to [{lo:.3f}, {hi:.3f}]")

        # Update L2-L5 (idx 2-5)
        for idx, key in [(1, "Lorentz_2"), (2, "Lorentz_3"), (3, "Lorentz_4"), (4, "Lorentz_5")]:
            d = models_spec[idx]["params"]
            for pname, p in d.items():
                v = iter2_fit[key][pname]
                p["value"] = v
                if p["vary"]:
                    if pname == "En":
                        # En: tighter
                        lo = v * 0.92
                        hi = v * 1.08
                    elif pname == "Br":
                        lo = max(v * 0.5, 0.005)
                        hi = v * 1.5
                    elif pname == "Am":
                        lo = max(v * 0.3, 0.001)
                        hi = v * 2.0
                    elif pname == "Einf":
                        # keep spec range 0-20
                        lo, hi = 0.0, 20.0
                    else:
                        lo, hi = v * 0.5, v * 1.5
                    p["lb"], p["ub"] = lo, hi
                    print(f"  [iter {args.iteration}] {key}.{pname}: tighten bounds to [{lo:.3f}, {hi:.3f}]")

        # Reposition L6: move from En=2.32 to En=4.0
        # (L6 from iter 2 hit Am lower bound, was not contributing)
        models_spec[5]["params"]["En"]["value"] = 4.0
        models_spec[5]["params"]["En"]["lb"] = 3.5
        models_spec[5]["params"]["En"]["ub"] = 4.5
        models_spec[5]["params"]["Am"]["value"] = 1.0  # fresh start
        models_spec[5]["params"]["Br"]["value"] = 0.5
        print(f"[iter {args.iteration}] Moved L6: En 2.32 -> 4.0 (Am fresh=1.0)")

        # Add L7 at En=3.0 to strengthen 3-4 eV region
        models_spec.append({
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 1.5,  "vary": True,  "lb": 0.001, "ub": 200.0},
                "Br":   {"value": 0.5,  "vary": True,  "lb": 0.005, "ub": 10.0},
                "En":   {"value": 3.0,  "vary": True,  "lb": 2.5,   "ub": 3.5},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,   "ub": 20.0},
            },
        })
        print(f"[iter {args.iteration}] Added Lorentz #7: Am=1.5, Br=0.5, En=3.0, Einf=0")

    # ===== Iteration 4: revert to iter2 base, add L7 at En=2.0, tighten, more nfev =====
    if args.iteration >= 4:
        # Reset to iter 2 config (5 oscillators, L4 Einf lb=0)
        models_spec = load_oscillator_csv(CSV_FILE)
        # Lower L4 Einf lb
        models_spec[3]["params"]["Einf"]["lb"] = 0.0

        # Apply iter 2 fit values as new starting points + tightened bounds
        iter2_fit = {
            "Drude":    {"wp": 2.557, "gamma": 0.366, "einf": 0.0},
            "Lorentz_2":{"Am": 3.42,  "Br": 0.80,   "En": 1.31,   "Einf": 0.0},
            "Lorentz_3":{"Am": 1.58,  "Br": 0.95,   "En": 3.76,   "Einf": 0.0},
            "Lorentz_4":{"Am": 2.55,  "Br": 0.92,   "En": 1.88,   "Einf": 0.47},
            "Lorentz_5":{"Am": 1.74,  "Br": 0.47,   "En": 5.35,   "Einf": 0.0},
        }

        # Update Drude
        d = models_spec[0]["params"]
        for pname, p in d.items():
            v = iter2_fit["Drude"][pname]
            p["value"] = v
            if p["vary"]:
                lo = v * 0.7
                hi = v * 1.3
                p["lb"], p["ub"] = lo, hi
                print(f"  [iter {args.iteration}] Drude.{pname}: tighten to [{lo:.3f}, {hi:.3f}]")

        # Update L2-L5 with tightened bounds
        for idx, key in [(1, "Lorentz_2"), (2, "Lorentz_3"), (3, "Lorentz_4"), (4, "Lorentz_5")]:
            d = models_spec[idx]["params"]
            for pname, p in d.items():
                v = iter2_fit[key][pname]
                p["value"] = v
                if p["vary"]:
                    if pname == "En":
                        lo = v * 0.92
                        hi = v * 1.08
                    elif pname == "Br":
                        lo = max(v * 0.5, 0.005)
                        hi = v * 1.5
                    elif pname == "Am":
                        lo = max(v * 0.3, 0.001)
                        hi = v * 2.0
                    elif pname == "Einf":
                        lo, hi = 0.0, 20.0
                    else:
                        lo, hi = v * 0.5, v * 1.5
                    p["lb"], p["ub"] = lo, hi
                    print(f"  [iter {args.iteration}] {key}.{pname}: tighten to [{lo:.3f}, {hi:.3f}]")

        # Add L7 at En=2.0 to refine 1.5-2.5 eV region (L4 is fixed at En=1.88)
        models_spec.append({
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 1.0,  "vary": True,  "lb": 0.001, "ub": 200.0},
                "Br":   {"value": 0.3,  "vary": True,  "lb": 0.005, "ub": 10.0},
                "En":   {"value": 2.0,  "vary": True,  "lb": 1.7,   "ub": 2.3},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,   "ub": 20.0},
            },
        })
        print(f"[iter {args.iteration}] Added Lorentz #7 at En=2.0 (refine 1.5-2.5 eV)")

    # ===== Iteration 5: free L2/L4 En, split L4 into L4a+L4b =====
    if args.iteration >= 5:
        # Reset to iter 2/4 config (5 oscillators, L4 Einf lb=0)
        models_spec = load_oscillator_csv(CSV_FILE)
        models_spec[3]["params"]["Einf"]["lb"] = 0.0  # L4 Einf lb 0

        # Iter 2/4 fit values
        iter2_fit = {
            "Drude":    {"wp": 2.557, "gamma": 0.366, "einf": 0.0},
            "Lorentz_2":{"Am": 3.42,  "Br": 0.80,   "En": 1.31,   "Einf": 0.0},
            "Lorentz_3":{"Am": 1.58,  "Br": 0.95,   "En": 3.76,   "Einf": 0.0},
            "Lorentz_4":{"Am": 2.55,  "Br": 0.92,   "En": 1.88,   "Einf": 0.47},
            "Lorentz_5":{"Am": 1.74,  "Br": 0.47,   "En": 5.35,   "Einf": 0.0},
        }

        # Update Drude (idx 1)
        d = models_spec[0]["params"]
        for pname, p in d.items():
            v = iter2_fit["Drude"][pname]
            p["value"] = v
            if p["vary"]:
                p["lb"], p["ub"] = v * 0.7, v * 1.3
                print(f"  [iter {args.iteration}] Drude.{pname}: tighten to [{p['lb']:.3f}, {p['ub']:.3f}]")

        # Update L3 (idx 3) and L5 (idx 5) with tightened bounds
        for idx, key in [(2, "Lorentz_3"), (4, "Lorentz_5")]:
            d = models_spec[idx]["params"]
            for pname, p in d.items():
                v = iter2_fit[key][pname]
                p["value"] = v
                if p["vary"]:
                    if pname == "En":
                        p["lb"], p["ub"] = v * 0.92, v * 1.08
                    elif pname == "Br":
                        p["lb"], p["ub"] = max(v * 0.5, 0.005), v * 1.5
                    elif pname == "Am":
                        p["lb"], p["ub"] = max(v * 0.3, 0.001), v * 2.0
                    print(f"  [iter {args.iteration}] {key}.{pname}: tighten to [{p['lb']:.3f}, {p['ub']:.3f}]")

        # Free L2 En (was fixed at 1.31) - now vary with tightened bounds
        d_l2 = models_spec[1]["params"]
        for pname, p in d_l2.items():
            v = iter2_fit["Lorentz_2"][pname]
            p["value"] = v
            if pname == "En":
                # Was False, now True
                p["vary"] = True
                p["lb"], p["ub"] = 0.7, 2.0
                print(f"  [iter {args.iteration}] Lorentz_2.En: FREED, vary=True, bounds=[0.7, 2.0]")
            elif p["vary"]:
                p["lb"], p["ub"] = max(v * 0.5, 0.005), v * 1.5
                print(f"  [iter {args.iteration}] Lorentz_2.{pname}: tighten to [{p['lb']:.3f}, {p['ub']:.3f}]")
            elif pname == "Einf":
                p["vary"] = False
                p["lb"], p["ub"] = 0.0, 20.0

        # Remove L4 (idx 3 in 0-indexed), replace with L4a (idx 3) and L4b (idx 4)
        l4 = models_spec.pop(3)  # remove L4
        print(f"  [iter {args.iteration}] Removed L4 (Am=2.55, Br=0.92, En=1.88, Einf=0.47)")

        # Insert L4a: lower-E part of original L4
        l4a = {
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 1.5,  "vary": True,  "lb": 0.001, "ub": 200.0},
                "Br":   {"value": 0.5,  "vary": True,  "lb": 0.05,  "ub": 2.0},
                "En":   {"value": 1.5,  "vary": True,  "lb": 0.8,   "ub": 1.9},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,   "ub": 20.0},
            },
        }
        models_spec.insert(3, l4a)
        # Insert L4b: higher-E part of original L4, takes over Einf vary role
        l4b = {
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 1.5,  "vary": True,  "lb": 0.001, "ub": 200.0},
                "Br":   {"value": 0.5,  "vary": True,  "lb": 0.05,  "ub": 2.0},
                "En":   {"value": 2.3,  "vary": True,  "lb": 1.9,   "ub": 3.0},
                "Einf": {"value": 0.47, "vary": True,  "lb": 0.0,   "ub": 20.0},
            },
        }
        models_spec.insert(4, l4b)
        print(f"  [iter {args.iteration}] Added L4a: Am=1.5, Br=0.5, En=1.5 (vary, 0.8-1.9), Einf=0 fixed")
        print(f"  [iter {args.iteration}] Added L4b: Am=1.5, Br=0.5, En=2.3 (vary, 1.9-3.0), Einf=0.47 (vary)")

    # ===== Iteration 6: remove L4a, focus on 2.5-4.5 eV psi =====
    if args.iteration >= 6:
        # Reset to iter 2/4 config (5 oscillators) -- remove L4 from CSV first
        models_spec = load_oscillator_csv(CSV_FILE)
        models_spec[3]["params"]["Einf"]["lb"] = 0.0  # L4 Einf lb 0

        # Iter 5 fit values (1 Drude + 5 Lorentz, but we skip L4a)
        iter5_fit = {
            "Drude":    {"wp": 2.764, "gamma": 0.467, "einf": 0.0},
            "Lorentz_2":{"Am": 2.38,  "Br": 0.69,   "En": 1.29,   "Einf": 0.0},
            "Lorentz_3":{"Am": 1.24,  "Br": 0.88,   "En": 3.77,   "Einf": 0.0},
            # skip L4a
            "Lorentz_4b":{"Am": 1.80, "Br": 0.91,   "En": 2.03,   "Einf": 0.41},
            "Lorentz_5":{"Am": 2.37,  "Br": 0.52,   "En": 5.43,   "Einf": 0.0},
        }

        # Update Drude
        d = models_spec[0]["params"]
        for pname, p in d.items():
            v = iter5_fit["Drude"][pname]
            p["value"] = v
            if p["vary"]:
                p["lb"], p["ub"] = v * 0.7, v * 1.3
                print(f"  [iter {args.iteration}] Drude.{pname}: tighten to [{p['lb']:.3f}, {p['ub']:.3f}]")

        # Update L2 (free En, tightened bounds)
        d_l2 = models_spec[1]["params"]
        for pname, p in d_l2.items():
            v = iter5_fit["Lorentz_2"][pname]
            p["value"] = v
            if pname == "En":
                p["vary"] = True
                p["lb"], p["ub"] = 0.7, 2.0
                print(f"  [iter {args.iteration}] Lorentz_2.En: FREED, vary=True, bounds=[0.7, 2.0]")
            elif p["vary"]:
                p["lb"], p["ub"] = max(v * 0.5, 0.005), v * 1.5
                print(f"  [iter {args.iteration}] Lorentz_2.{pname}: tighten to [{p['lb']:.3f}, {p['ub']:.3f}]")
            elif pname == "Einf":
                p["vary"] = False
                p["lb"], p["ub"] = 0.0, 20.0

        # Update L3 (idx 2)
        d = models_spec[2]["params"]
        for pname, p in d.items():
            v = iter5_fit["Lorentz_3"][pname]
            p["value"] = v
            if p["vary"]:
                if pname == "En":
                    p["lb"], p["ub"] = v * 0.92, v * 1.08
                elif pname == "Br":
                    p["lb"], p["ub"] = max(v * 0.5, 0.005), v * 1.5
                elif pname == "Am":
                    p["lb"], p["ub"] = max(v * 0.3, 0.001), v * 2.0
                print(f"  [iter {args.iteration}] Lorentz_3.{pname}: tighten to [{p['lb']:.3f}, {p['ub']:.3f}]")

        # Replace L4 (idx 3) with L4b (the strong one from iter 5)
        l4 = models_spec.pop(3)
        l4b = {
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": iter5_fit["Lorentz_4b"]["Am"],   "vary": True,  "lb": max(iter5_fit["Lorentz_4b"]["Am"] * 0.3, 0.001), "ub": iter5_fit["Lorentz_4b"]["Am"] * 2.0},
                "Br":   {"value": iter5_fit["Lorentz_4b"]["Br"],   "vary": True,  "lb": 0.05, "ub": 2.0},
                "En":   {"value": iter5_fit["Lorentz_4b"]["En"],   "vary": True,  "lb": 1.5,  "ub": 2.5},
                "Einf": {"value": iter5_fit["Lorentz_4b"]["Einf"], "vary": True,  "lb": 0.0,  "ub": 20.0},
            },
        }
        models_spec.insert(3, l4b)
        print(f"  [iter {args.iteration}] Removed L4a (Am=0.12 dead). L4b is now primary 1.5-2.5 eV workhorse.")

        # Update L5 (was idx 4, now idx 4 after L4b inserted at 3)
        d = models_spec[4]["params"]
        for pname, p in d.items():
            v = iter5_fit["Lorentz_5"][pname]
            p["value"] = v
            if p["vary"]:
                if pname == "En":
                    p["lb"], p["ub"] = v * 0.92, v * 1.08
                elif pname == "Br":
                    p["lb"], p["ub"] = max(v * 0.5, 0.005), v * 1.5
                elif pname == "Am":
                    p["lb"], p["ub"] = max(v * 0.3, 0.001), v * 2.0
                print(f"  [iter {args.iteration}] Lorentz_5.{pname}: tighten to [{p['lb']:.3f}, {p['ub']:.3f}]")
        print(f"  [iter {args.iteration}] Model: 1 Drude + 4 Lorentz (L2 free, L4b w/ Einf vary, L3, L5)")
        print(f"  [iter {args.iteration}] Focus: optimize psi in 2.5-4.5 eV (mainly L3 dominates this range)")

    # ===== Iteration 7: revert to iter 5 + tighten L3 Br bounds =====
    if args.iteration >= 7:
        # Use iter 5 as base (1 Drude + 5 Lorentz including L4a)
        models_spec = load_oscillator_csv(CSV_FILE)
        models_spec[3]["params"]["Einf"]["lb"] = 0.0  # L4 Einf lb 0

        # Split L4 (CSV idx 3) into L4a + L4b (same as iter 5 did)
        l4 = models_spec.pop(3)
        l4a = {
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 0.12, "vary": True,  "lb": 0.001, "ub": 1.0},
                "Br":   {"value": 0.42, "vary": True,  "lb": 0.1,   "ub": 1.0},
                "En":   {"value": 1.64, "vary": True,  "lb": 1.2,   "ub": 2.0},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,   "ub": 20.0},
            },
        }
        l4b = {
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 1.80, "vary": True,  "lb": max(1.80 * 0.3, 0.001), "ub": 1.80 * 2.0},
                "Br":   {"value": 0.91, "vary": True,  "lb": 0.5,   "ub": 1.5},
                "En":   {"value": 2.03, "vary": True,  "lb": 1.5,   "ub": 2.5},
                "Einf": {"value": 0.41, "vary": True,  "lb": 0.0,   "ub": 20.0},
            },
        }
        models_spec.insert(3, l4a)
        models_spec.insert(4, l4b)
        print(f"  [iter {args.iteration}] Split L4 -> L4a (idx 3) + L4b (idx 4)")

        # Iter 5 fit values
        iter5_fit = {
            "Drude":    {"wp": 2.764, "gamma": 0.467, "einf": 0.0},
            "Lorentz_2":{"Am": 2.38,  "Br": 0.69,   "En": 1.29,   "Einf": 0.0},
            "Lorentz_3":{"Am": 1.24,  "Br": 0.88,   "En": 3.77,   "Einf": 0.0},
            "Lorentz_4a":{"Am": 0.12, "Br": 0.42,   "En": 1.64,   "Einf": 0.0},
            "Lorentz_4b":{"Am": 1.80, "Br": 0.91,   "En": 2.03,   "Einf": 0.41},
            "Lorentz_5":{"Am": 2.37,  "Br": 0.52,   "En": 5.43,   "Einf": 0.0},
        }

        # Apply iter 5 starting values + tightened bounds (keep L4a)
        # Drude (idx 0)
        d = models_spec[0]["params"]
        for pname, p in d.items():
            v = iter5_fit["Drude"][pname]
            p["value"] = v
            if p["vary"]:
                p["lb"], p["ub"] = v * 0.7, v * 1.3
                print(f"  [iter {args.iteration}] Drude.{pname}: tighten to [{p['lb']:.3f}, {p['ub']:.3f}]")

        # L2 (idx 1) - free En
        d_l2 = models_spec[1]["params"]
        for pname, p in d_l2.items():
            v = iter5_fit["Lorentz_2"][pname]
            p["value"] = v
            if pname == "En":
                p["vary"] = True
                p["lb"], p["ub"] = 0.7, 2.0
                print(f"  [iter {args.iteration}] Lorentz_2.En: FREED, vary=True, bounds=[0.7, 2.0]")
            elif p["vary"]:
                p["lb"], p["ub"] = max(v * 0.5, 0.005), v * 1.5
                print(f"  [iter {args.iteration}] Lorentz_2.{pname}: tighten to [{p['lb']:.3f}, {p['ub']:.3f}]")
            elif pname == "Einf":
                p["vary"] = False
                p["lb"], p["ub"] = 0.0, 20.0

        # L3 (idx 2) - TIGHTEN Br bounds (this is the focus)
        d_l3 = models_spec[2]["params"]
        for pname, p in d_l3.items():
            v = iter5_fit["Lorentz_3"][pname]
            p["value"] = v
            if p["vary"]:
                if pname == "En":
                    p["lb"], p["ub"] = v * 0.92, v * 1.08
                elif pname == "Br":
                    # TIGHTER: force narrower (was ±50% in iter 5)
                    p["lb"], p["ub"] = 0.7, 1.0
                    print(f"  [iter {args.iteration}] Lorentz_3.Br: TIGHTENED to [{p['lb']:.3f}, {p['ub']:.3f}] (was 0.44-1.32)")
                elif pname == "Am":
                    p["lb"], p["ub"] = max(v * 0.3, 0.001), v * 2.0
                print(f"  [iter {args.iteration}] Lorentz_3.{pname}: bounds [{p['lb']:.3f}, {p['ub']:.3f}]")
            elif pname == "Einf":
                p["vary"] = False
                p["lb"], p["ub"] = 0.0, 20.0

        # L4a (idx 3) - keep iter 5 values, tighten bounds
        d = models_spec[3]["params"]
        for pname, p in d.items():
            v = iter5_fit["Lorentz_4a"][pname]
            p["value"] = v
            if p["vary"]:
                if pname == "En":
                    p["lb"], p["ub"] = 1.2, 2.0
                elif pname == "Br":
                    p["lb"], p["ub"] = 0.1, 1.0
                elif pname == "Am":
                    p["lb"], p["ub"] = 0.001, 1.0
                print(f"  [iter {args.iteration}] Lorentz_4a.{pname}: bounds [{p['lb']:.3f}, {p['ub']:.3f}]")
            elif pname == "Einf":
                p["vary"] = False
                p["lb"], p["ub"] = 0.0, 20.0
                p["value"] = 0.0

        # L4b (idx 4) - keep iter 5 values, tighten bounds
        d = models_spec[4]["params"]
        for pname, p in d.items():
            v = iter5_fit["Lorentz_4b"][pname]
            p["value"] = v
            if p["vary"]:
                if pname == "En":
                    p["lb"], p["ub"] = 1.5, 2.5
                elif pname == "Br":
                    p["lb"], p["ub"] = 0.5, 1.5
                elif pname == "Am":
                    p["lb"], p["ub"] = max(v * 0.3, 0.001), v * 2.0
                elif pname == "Einf":
                    p["lb"], p["ub"] = 0.0, 20.0
                print(f"  [iter {args.iteration}] Lorentz_4b.{pname}: bounds [{p['lb']:.3f}, {p['ub']:.3f}]")

        # L5 (idx 5) - tighten
        d = models_spec[5]["params"]
        for pname, p in d.items():
            v = iter5_fit["Lorentz_5"][pname]
            p["value"] = v
            if p["vary"]:
                if pname == "En":
                    p["lb"], p["ub"] = v * 0.92, v * 1.08
                elif pname == "Br":
                    p["lb"], p["ub"] = max(v * 0.5, 0.005), v * 1.5
                elif pname == "Am":
                    p["lb"], p["ub"] = max(v * 0.3, 0.001), v * 2.0
                print(f"  [iter {args.iteration}] Lorentz_5.{pname}: bounds [{p['lb']:.3f}, {p['ub']:.3f}]")
            elif pname == "Einf":
                p["vary"] = False
                p["lb"], p["ub"] = 0.0, 20.0

        print(f"  [iter {args.iteration}] Model: 1 Drude + 5 Lorentz (L4a kept, L3 Br tightened)")

    # ===== Iteration 8: replace L3 (Lorentz) with TaucLorentz, focus on 3-4 eV eps1 =====
    if args.iteration >= 8:
        # Use iter 5 as base (1 Drude + 5 Lorentz including L4a)
        models_spec = load_oscillator_csv(CSV_FILE)
        models_spec[3]["params"]["Einf"]["lb"] = 0.0  # L4 Einf lb 0

        # Split L4 (CSV idx 3) into L4a + L4b (same as iter 5)
        l4 = models_spec.pop(3)
        l4a = {
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 0.12, "vary": True,  "lb": 0.001, "ub": 1.0},
                "Br":   {"value": 0.42, "vary": True,  "lb": 0.1,   "ub": 1.0},
                "En":   {"value": 1.64, "vary": True,  "lb": 1.2,   "ub": 2.0},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,   "ub": 20.0},
            },
        }
        l4b = {
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 1.80, "vary": True,  "lb": max(1.80 * 0.3, 0.001), "ub": 1.80 * 2.0},
                "Br":   {"value": 0.91, "vary": True,  "lb": 0.5,   "ub": 1.5},
                "En":   {"value": 2.03, "vary": True,  "lb": 1.5,   "ub": 2.5},
                "Einf": {"value": 0.41, "vary": True,  "lb": 0.0,   "ub": 20.0},
            },
        }
        models_spec.insert(3, l4a)
        models_spec.insert(4, l4b)

        # Apply iter 5 starting values for everything EXCEPT L3
        iter5_fit = {
            "Drude":    {"wp": 2.764, "gamma": 0.467, "einf": 0.0},
            "Lorentz_2":{"Am": 2.38,  "Br": 0.69,   "En": 1.29,   "Einf": 0.0},
            "Lorentz_4a":{"Am": 0.12, "Br": 0.42,   "En": 1.64,   "Einf": 0.0},
            "Lorentz_4b":{"Am": 1.80, "Br": 0.91,   "En": 2.03,   "Einf": 0.41},
            "Lorentz_5":{"Am": 2.37,  "Br": 0.52,   "En": 5.43,   "Einf": 0.0},
        }

        # Drude (idx 0)
        d = models_spec[0]["params"]
        for pname, p in d.items():
            v = iter5_fit["Drude"][pname]
            p["value"] = v
            if p["vary"]:
                p["lb"], p["ub"] = v * 0.7, v * 1.3
                print(f"  [iter {args.iteration}] Drude.{pname}: tighten to [{p['lb']:.3f}, {p['ub']:.3f}]")

        # L2 (idx 1)
        d_l2 = models_spec[1]["params"]
        for pname, p in d_l2.items():
            v = iter5_fit["Lorentz_2"][pname]
            p["value"] = v
            if pname == "En":
                p["vary"] = True
                p["lb"], p["ub"] = 0.7, 2.0
                print(f"  [iter {args.iteration}] Lorentz_2.En: FREED, vary=True, bounds=[0.7, 2.0]")
            elif p["vary"]:
                p["lb"], p["ub"] = max(v * 0.5, 0.005), v * 1.5
                print(f"  [iter {args.iteration}] Lorentz_2.{pname}: tighten to [{p['lb']:.3f}, {p['ub']:.3f}]")
            elif pname == "Einf":
                p["vary"] = False
                p["lb"], p["ub"] = 0.0, 20.0

        # L4a (idx 3) and L4b (idx 4)
        for idx, key in [(3, "Lorentz_4a"), (4, "Lorentz_4b")]:
            d = models_spec[idx]["params"]
            for pname, p in d.items():
                v = iter5_fit[key][pname]
                p["value"] = v
                if p["vary"]:
                    if pname == "En":
                        if key == "Lorentz_4a":
                            p["lb"], p["ub"] = 1.2, 2.0
                        else:
                            p["lb"], p["ub"] = 1.5, 2.5
                    elif pname == "Br":
                        if key == "Lorentz_4a":
                            p["lb"], p["ub"] = 0.1, 1.0
                        else:
                            p["lb"], p["ub"] = 0.5, 1.5
                    elif pname == "Am":
                        p["lb"], p["ub"] = max(v * 0.3, 0.001), v * 2.0
                    print(f"  [iter {args.iteration}] {key}.{pname}: bounds [{p['lb']:.3f}, {p['ub']:.3f}]")

        # L5 (idx 5)
        d = models_spec[5]["params"]
        for pname, p in d.items():
            v = iter5_fit["Lorentz_5"][pname]
            p["value"] = v
            if p["vary"]:
                if pname == "En":
                    p["lb"], p["ub"] = v * 0.92, v * 1.08
                elif pname == "Br":
                    p["lb"], p["ub"] = max(v * 0.5, 0.005), v * 1.5
                elif pname == "Am":
                    p["lb"], p["ub"] = max(v * 0.3, 0.001), v * 2.0
                print(f"  [iter {args.iteration}] Lorentz_5.{pname}: bounds [{p['lb']:.3f}, {p['ub']:.3f}]")

        # REPLACE L3 (idx 2) with TaucLorentz
        l3 = models_spec.pop(2)
        taulorentz = {
            "kind": "TaucLorentz",
            "params": {
                "Am":   {"value": 5.0,  "vary": True,  "lb": 0.001, "ub": 200.0},
                "C":    {"value": 0.88, "vary": True,  "lb": 0.005, "ub": 5.0},
                "En":   {"value": 3.77, "vary": True,  "lb": 0.05,  "ub": 15.0},
                "Eg":   {"value": 1.5,  "vary": True,  "lb": 0.5,   "ub": 4.0},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,   "ub": 20.0},
            },
        }
        models_spec.insert(2, taulorentz)
        print(f"  [iter {args.iteration}] REPLACED L3 (Lorentz) with TaucLorentz at En=3.77, Eg=1.5, C=0.88, Am=5, Einf=0 fixed")
        print(f"  [iter {args.iteration}] Note: TaucLorentz not in FAST_SUPPORTED_KINDS -> uses refellips fallback (slower but correct for single film)")
        print(f"  [iter {args.iteration}] Model: 1 Drude + 1 Lorentz (L2) + 1 TaucLorentz + 1 Lorentz (L4a) + 1 Lorentz (L4b) + 1 Lorentz (L5)")
        print(f"  [iter {args.iteration}] Focus: optimize eps1 in 3-4 eV via TaucLorentz's Tauc edge + asymmetric lineshape")

    # ===== Iteration 9b: shift TaucLorentz En 3.65 -> 3.40 (single peak to dip center) =====
    if args.iteration >= 9 and args.iter_sub == 'b':
        # Use iter 8 as base
        models_spec = load_oscillator_csv(CSV_FILE)
        models_spec[3]["params"]["Einf"]["lb"] = 0.0
        l4 = models_spec.pop(3)
        l4a = {
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 0.12, "vary": True,  "lb": 0.001, "ub": 1.0},
                "Br":   {"value": 0.42, "vary": True,  "lb": 0.1,   "ub": 1.0},
                "En":   {"value": 1.64, "vary": True,  "lb": 1.2,   "ub": 2.0},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,   "ub": 20.0},
            },
        }
        l4b = {
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 1.80, "vary": True,  "lb": 0.54,  "ub": 3.6},
                "Br":   {"value": 0.91, "vary": True,  "lb": 0.5,   "ub": 1.5},
                "En":   {"value": 2.03, "vary": True,  "lb": 1.5,   "ub": 2.5},
                "Einf": {"value": 0.41, "vary": True,  "lb": 0.0,   "ub": 20.0},
            },
        }
        models_spec.insert(3, l4a)
        models_spec.insert(4, l4b)

        # Replace L3 (Lorentz) with TaucLorentz at idx 2
        models_spec.pop(2)
        taulorentz_9b = {
            "kind": "TaucLorentz",
            "params": {
                "Am":   {"value": 4.34, "vary": True,  "lb": max(4.34 * 0.3, 0.001), "ub": 4.34 * 2.0},
                "C":    {"value": 0.93, "vary": True,  "lb": 0.5,   "ub": 1.5},
                "En":   {"value": 3.40, "vary": True,  "lb": 3.2,   "ub": 3.6},
                "Eg":   {"value": 2.61, "vary": True,  "lb": 1.5,   "ub": 3.0},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,   "ub": 20.0},
            },
        }
        models_spec.insert(2, taulorentz_9b)

        iter8_fit = {
            "Drude":        {"wp": 2.697, "gamma": 0.437, "einf": 0.0},
            "Lorentz_2":    {"Am": 2.64,  "Br": 0.74,   "En": 1.30,   "Einf": 0.0},
            "Lorentz_4a":   {"Am": 0.24,  "Br": 0.56,   "En": 1.68,   "Einf": 0.0},
            "Lorentz_4b":   {"Am": 1.85,  "Br": 1.06,   "En": 2.07,   "Einf": 0.41},
            "Lorentz_5":    {"Am": 1.22,  "Br": 0.28,   "En": 5.33,   "Einf": 0.0},
        }

        d = models_spec[0]["params"]
        for pname, p in d.items():
            v = iter8_fit["Drude"][pname]
            p["value"] = v
            if p["vary"]:
                p["lb"], p["ub"] = v * 0.7, v * 1.3

        d_l2 = models_spec[1]["params"]
        for pname, p in d_l2.items():
            v = iter8_fit["Lorentz_2"][pname]
            p["value"] = v
            if pname == "En":
                p["vary"] = True
                p["lb"], p["ub"] = 0.7, 2.0
            elif p["vary"]:
                p["lb"], p["ub"] = max(v * 0.5, 0.005), v * 1.5
            elif pname == "Einf":
                p["vary"] = False
                p["lb"], p["ub"] = 0.0, 20.0

        d_l3 = models_spec[2]["params"]
        for pname, p in d_l3.items():
            v = p["value"]  # already set when inserting taulorentz_9b
            if p["vary"]:
                print(f"  [iter 9b] TL.{pname}: value={v:.3f}, bounds=[{p['lb']:.3f}, {p['ub']:.3f}]")

        for idx, key in [(3, "Lorentz_4a"), (4, "Lorentz_4b"), (5, "Lorentz_5")]:
            d = models_spec[idx]["params"]
            for pname, p in d.items():
                v = iter8_fit[key][pname]
                p["value"] = v
                if p["vary"]:
                    if pname == "En":
                        if key == "Lorentz_4a":
                            p["lb"], p["ub"] = 1.2, 2.0
                        elif key == "Lorentz_4b":
                            p["lb"], p["ub"] = 1.5, 2.5
                        else:
                            p["lb"], p["ub"] = v * 0.92, v * 1.08
                    elif pname == "Br":
                        if key == "Lorentz_4a":
                            p["lb"], p["ub"] = 0.1, 1.0
                        elif key == "Lorentz_4b":
                            p["lb"], p["ub"] = 0.5, 1.5
                        else:
                            p["lb"], p["ub"] = max(v * 0.5, 0.005), v * 1.5
                    elif pname == "Am":
                        p["lb"], p["ub"] = max(v * 0.3, 0.001), v * 2.0
                    elif pname == "Einf":
                        p["lb"], p["ub"] = 0.0, 20.0
        print(f"  [iter 9b] Strategy: shift TaucLorentz En 3.65 -> 3.40 (single peak to dip center)")

    # ===== Iteration 9a: add Lorentz at En=3.4 (narrow Br) =====
    if args.iteration >= 9 and args.iter_sub == 'a':
        # Use iter 8 as base (same setup as 9b but keep TL En=3.65)
        models_spec = load_oscillator_csv(CSV_FILE)
        models_spec[3]["params"]["Einf"]["lb"] = 0.0
        l4 = models_spec.pop(3)
        l4a = {
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 0.12, "vary": True,  "lb": 0.001, "ub": 1.0},
                "Br":   {"value": 0.42, "vary": True,  "lb": 0.1,   "ub": 1.0},
                "En":   {"value": 1.64, "vary": True,  "lb": 1.2,   "ub": 2.0},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,   "ub": 20.0},
            },
        }
        l4b = {
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 1.80, "vary": True,  "lb": 0.54,  "ub": 3.6},
                "Br":   {"value": 0.91, "vary": True,  "lb": 0.5,   "ub": 1.5},
                "En":   {"value": 2.03, "vary": True,  "lb": 1.5,   "ub": 2.5},
                "Einf": {"value": 0.41, "vary": True,  "lb": 0.0,   "ub": 20.0},
            },
        }
        models_spec.insert(3, l4a)
        models_spec.insert(4, l4b)

        # Replace L3 (Lorentz) with TaucLorentz at idx 2 (En=3.65)
        models_spec.pop(2)
        taulorentz_9a = {
            "kind": "TaucLorentz",
            "params": {
                "Am":   {"value": 4.34, "vary": True,  "lb": max(4.34 * 0.3, 0.001), "ub": 4.34 * 2.0},
                "C":    {"value": 0.93, "vary": True,  "lb": 0.5,   "ub": 1.5},
                "En":   {"value": 3.65, "vary": True,  "lb": 3.65 * 0.92, "ub": 3.65 * 1.08},
                "Eg":   {"value": 2.61, "vary": True,  "lb": 1.5,   "ub": 3.5},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,   "ub": 20.0},
            },
        }
        models_spec.insert(2, taulorentz_9a)

        iter8_fit = {
            "Drude":        {"wp": 2.697, "gamma": 0.437, "einf": 0.0},
            "Lorentz_2":    {"Am": 2.64,  "Br": 0.74,   "En": 1.30,   "Einf": 0.0},
            "Lorentz_4a":   {"Am": 0.24,  "Br": 0.56,   "En": 1.68,   "Einf": 0.0},
            "Lorentz_4b":   {"Am": 1.85,  "Br": 1.06,   "En": 2.07,   "Einf": 0.41},
            "Lorentz_5":    {"Am": 1.22,  "Br": 0.28,   "En": 5.33,   "Einf": 0.0},
        }

        d = models_spec[0]["params"]
        for pname, p in d.items():
            v = iter8_fit["Drude"][pname]
            p["value"] = v
            if p["vary"]:
                p["lb"], p["ub"] = v * 0.7, v * 1.3

        d_l2 = models_spec[1]["params"]
        for pname, p in d_l2.items():
            v = iter8_fit["Lorentz_2"][pname]
            p["value"] = v
            if pname == "En":
                p["vary"] = True
                p["lb"], p["ub"] = 0.7, 2.0
            elif p["vary"]:
                p["lb"], p["ub"] = max(v * 0.5, 0.005), v * 1.5
            elif pname == "Einf":
                p["vary"] = False
                p["lb"], p["ub"] = 0.0, 20.0

        for idx, key in [(3, "Lorentz_4a"), (4, "Lorentz_4b"), (5, "Lorentz_5")]:
            d = models_spec[idx]["params"]
            for pname, p in d.items():
                v = iter8_fit[key][pname]
                p["value"] = v
                if p["vary"]:
                    if pname == "En":
                        if key == "Lorentz_4a":
                            p["lb"], p["ub"] = 1.2, 2.0
                        elif key == "Lorentz_4b":
                            p["lb"], p["ub"] = 1.5, 2.5
                        else:
                            p["lb"], p["ub"] = v * 0.92, v * 1.08
                    elif pname == "Br":
                        if key == "Lorentz_4a":
                            p["lb"], p["ub"] = 0.1, 1.0
                        elif key == "Lorentz_4b":
                            p["lb"], p["ub"] = 0.5, 1.5
                        else:
                            p["lb"], p["ub"] = max(v * 0.5, 0.005), v * 1.5
                    elif pname == "Am":
                        p["lb"], p["ub"] = max(v * 0.3, 0.001), v * 2.0
                    elif pname == "Einf":
                        p["lb"], p["ub"] = 0.0, 20.0

        models_spec.append({
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 0.8,  "vary": True,  "lb": 0.3,  "ub": 5.0},
                "Br":   {"value": 0.3,  "vary": True,  "lb": 0.1,  "ub": 1.0},
                "En":   {"value": 3.4,  "vary": True,  "lb": 3.2,  "ub": 3.6},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,  "ub": 20.0},
            },
        })
        print(f"  [iter 9a] Added L6 (Lorentz En=3.4, Br=0.3, Am=0.8) with tight bounds [3.2, 3.6] to force fit in dip region")

    # ===== Iteration 9c: combine b+a (TaucLorentz En 3.40 + new Lorentz at En=3.4) =====
    if args.iteration >= 9 and args.iter_sub == 'c':
        # Use iter 8 as base
        models_spec = load_oscillator_csv(CSV_FILE)
        models_spec[3]["params"]["Einf"]["lb"] = 0.0
        l4 = models_spec.pop(3)
        l4a = {
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 0.12, "vary": True,  "lb": 0.001, "ub": 1.0},
                "Br":   {"value": 0.42, "vary": True,  "lb": 0.1,   "ub": 1.0},
                "En":   {"value": 1.64, "vary": True,  "lb": 1.2,   "ub": 2.0},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,   "ub": 20.0},
            },
        }
        l4b = {
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 1.80, "vary": True,  "lb": 0.54,  "ub": 3.6},
                "Br":   {"value": 0.91, "vary": True,  "lb": 0.5,   "ub": 1.5},
                "En":   {"value": 2.03, "vary": True,  "lb": 1.5,   "ub": 2.5},
                "Einf": {"value": 0.41, "vary": True,  "lb": 0.0,   "ub": 20.0},
            },
        }
        models_spec.insert(3, l4a)
        models_spec.insert(4, l4b)

        # Replace L3 (Lorentz) with TaucLorentz at idx 2 (En=3.40 for 9c)
        models_spec.pop(2)
        taulorentz_9c = {
            "kind": "TaucLorentz",
            "params": {
                "Am":   {"value": 4.34, "vary": True,  "lb": max(4.34 * 0.3, 0.001), "ub": 4.34 * 2.0},
                "C":    {"value": 0.93, "vary": True,  "lb": 0.5,   "ub": 1.5},
                "En":   {"value": 3.40, "vary": True,  "lb": 3.2,   "ub": 3.6},
                "Eg":   {"value": 2.61, "vary": True,  "lb": 1.5,   "ub": 3.0},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,   "ub": 20.0},
            },
        }
        models_spec.insert(2, taulorentz_9c)

        iter8_fit_c = {
            "Drude":        {"wp": 2.697, "gamma": 0.437, "einf": 0.0},
            "Lorentz_2":    {"Am": 2.64,  "Br": 0.74,   "En": 1.30,   "Einf": 0.0},
            "Lorentz_4a":   {"Am": 0.24,  "Br": 0.56,   "En": 1.68,   "Einf": 0.0},
            "Lorentz_4b":   {"Am": 1.85,  "Br": 1.06,   "En": 2.07,   "Einf": 0.41},
            "Lorentz_5":    {"Am": 1.22,  "Br": 0.28,   "En": 5.33,   "Einf": 0.0},
        }

        d = models_spec[0]["params"]
        for pname, p in d.items():
            v = iter8_fit_c["Drude"][pname]
            p["value"] = v
            if p["vary"]:
                p["lb"], p["ub"] = v * 0.7, v * 1.3

        d_l2 = models_spec[1]["params"]
        for pname, p in d_l2.items():
            v = iter8_fit_c["Lorentz_2"][pname]
            p["value"] = v
            if pname == "En":
                p["vary"] = True
                p["lb"], p["ub"] = 0.7, 2.0
            elif p["vary"]:
                p["lb"], p["ub"] = max(v * 0.5, 0.005), v * 1.5
            elif pname == "Einf":
                p["vary"] = False
                p["lb"], p["ub"] = 0.0, 20.0

        for idx, key in [(3, "Lorentz_4a"), (4, "Lorentz_4b"), (5, "Lorentz_5")]:
            d = models_spec[idx]["params"]
            for pname, p in d.items():
                v = iter8_fit_c[key][pname]
                p["value"] = v
                if p["vary"]:
                    if pname == "En":
                        if key == "Lorentz_4a":
                            p["lb"], p["ub"] = 1.2, 2.0
                        elif key == "Lorentz_4b":
                            p["lb"], p["ub"] = 1.5, 2.5
                        else:
                            p["lb"], p["ub"] = v * 0.92, v * 1.08
                    elif pname == "Br":
                        if key == "Lorentz_4a":
                            p["lb"], p["ub"] = 0.1, 1.0
                        elif key == "Lorentz_4b":
                            p["lb"], p["ub"] = 0.5, 1.5
                        else:
                            p["lb"], p["ub"] = max(v * 0.5, 0.005), v * 1.5
                    elif pname == "Am":
                        p["lb"], p["ub"] = max(v * 0.3, 0.001), v * 2.0
                    elif pname == "Einf":
                        p["lb"], p["ub"] = 0.0, 20.0

        models_spec.append({
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 0.8,  "vary": True,  "lb": 0.3,  "ub": 5.0},
                "Br":   {"value": 0.3,  "vary": True,  "lb": 0.1,  "ub": 1.0},
                "En":   {"value": 3.4,  "vary": True,  "lb": 3.2,  "ub": 3.6},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,  "ub": 20.0},
            },
        })
        print(f"  [iter 9c] Combined: TaucLorentz En 3.65->3.40 + L6 at En=3.4 (Br=0.3, Am=0.8)")

    # ===== Iteration 9d: replace L4b (Lorentz) with TaucLorentz =====
    if args.iteration >= 9 and args.iter_sub == 'd':
        # Use iter 8 as base
        models_spec = load_oscillator_csv(CSV_FILE)
        models_spec[3]["params"]["Einf"]["lb"] = 0.0  # L4 Einf lb 0
        l4 = models_spec.pop(3)
        # L4a: keep as Lorentz
        l4a = {
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 0.12, "vary": True,  "lb": 0.001, "ub": 1.0},
                "Br":   {"value": 0.42, "vary": True,  "lb": 0.1,   "ub": 1.0},
                "En":   {"value": 1.64, "vary": True,  "lb": 1.2,   "ub": 2.0},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,   "ub": 20.0},
            },
        }
        models_spec.insert(3, l4a)
        # L4b: replace with TaucLorentz (initial: mimic Lorentz L4b behavior)
        # Also replace L3 (idx 2, Lorentz from CSV) with TaucLorentz to match iter 8 baseline
        models_spec.pop(2)
        taulorentz_l3 = {
            "kind": "TaucLorentz",
            "params": {
                "Am":   {"value": 4.34, "vary": True,  "lb": max(4.34 * 0.3, 0.001), "ub": 4.34 * 2.0},
                "C":    {"value": 0.93, "vary": True,  "lb": 0.5,   "ub": 1.5},
                "En":   {"value": 3.65, "vary": True,  "lb": 3.65 * 0.92, "ub": 3.65 * 1.08},
                "Eg":   {"value": 2.61, "vary": True,  "lb": 1.5,   "ub": 3.5},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,   "ub": 20.0},
            },
        }
        models_spec.insert(2, taulorentz_l3)
        l4b_tl = {
            "kind": "TaucLorentz",
            "params": {
                "Am":   {"value": 2.0,  "vary": True,  "lb": max(2.0 * 0.3, 0.001), "ub": 2.0 * 2.0},
                "C":    {"value": 0.8,  "vary": True,  "lb": 0.3,   "ub": 2.0},
                "En":   {"value": 2.0,  "vary": True,  "lb": 1.7,   "ub": 2.5},
                "Eg":   {"value": 1.0,  "vary": True,  "lb": 0.5,   "ub": 1.5},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,   "ub": 20.0},
            },
        }
        models_spec.insert(4, l4b_tl)

        # Apply iter 8 values for everything else
        iter8_fit = {
            "Drude":        {"wp": 2.697, "gamma": 0.437, "einf": 0.0},
            "Lorentz_2":    {"Am": 2.64,  "Br": 0.74,   "En": 1.30,   "Einf": 0.0},
            "TL_L3":        {"Am": 4.34,  "C":  0.93,   "En": 3.65,   "Eg": 2.61,   "Einf": 0.0},
            "Lorentz_4a":   {"Am": 0.24,  "Br": 0.56,   "En": 1.68,   "Einf": 0.0},
            "Lorentz_5":    {"Am": 1.22,  "Br": 0.28,   "En": 5.33,   "Einf": 0.0},
        }

        d = models_spec[0]["params"]
        for pname, p in d.items():
            v = iter8_fit["Drude"][pname]
            p["value"] = v
            if p["vary"]:
                p["lb"], p["ub"] = v * 0.7, v * 1.3

        d_l2 = models_spec[1]["params"]
        for pname, p in d_l2.items():
            v = iter8_fit["Lorentz_2"][pname]
            p["value"] = v
            if pname == "En":
                p["vary"] = True
                p["lb"], p["ub"] = 0.7, 2.0
            elif p["vary"]:
                p["lb"], p["ub"] = max(v * 0.5, 0.005), v * 1.5
            elif pname == "Einf":
                p["vary"] = False
                p["lb"], p["ub"] = 0.0, 20.0

        d_l3 = models_spec[2]["params"]
        for pname, p in d_l3.items():
            v = iter8_fit["TL_L3"][pname]
            p["value"] = v
            if p["vary"]:
                if pname == "En":
                    p["lb"], p["ub"] = v * 0.92, v * 1.08
                elif pname == "Eg":
                    p["lb"], p["ub"] = 1.5, 3.5
                elif pname == "C":
                    p["lb"], p["ub"] = 0.5, 1.5
                elif pname == "Am":
                    p["lb"], p["ub"] = max(v * 0.3, 0.001), v * 2.0

        # L4a (idx 3) - tightened around iter 8 value
        d = models_spec[3]["params"]
        for pname, p in d.items():
            v = iter8_fit["Lorentz_4a"][pname]
            p["value"] = v
            if p["vary"]:
                if pname == "En":
                    p["lb"], p["ub"] = 1.2, 2.0
                elif pname == "Br":
                    p["lb"], p["ub"] = 0.1, 1.0
                elif pname == "Am":
                    p["lb"], p["ub"] = 0.001, 1.0
                elif pname == "Einf":
                    p["vary"] = False
                    p["lb"], p["ub"] = 0.0, 20.0

        # L4b as TaucLorentz (idx 4) - apply bounds
        d = models_spec[4]["params"]
        for pname, p in d.items():
            if p["vary"]:
                if pname == "En":
                    p["lb"], p["ub"] = 1.7, 2.5
                elif pname == "Eg":
                    p["lb"], p["ub"] = 0.5, 1.5
                elif pname == "C":
                    p["lb"], p["ub"] = 0.3, 2.0
                elif pname == "Am":
                    pass  # already set in l4b_tl
                print(f"  [iter 9d] TaucLorentz (L4b).{pname}: value={p['value']:.3f}, bounds=[{p['lb']:.3f}, {p['ub']:.3f}]")
            elif pname == "Einf":
                p["vary"] = False
                p["lb"], p["ub"] = 0.0, 20.0

        # L5 (idx 5)
        d = models_spec[5]["params"]
        for pname, p in d.items():
            v = iter8_fit["Lorentz_5"][pname]
            p["value"] = v
            if p["vary"]:
                if pname == "En":
                    p["lb"], p["ub"] = v * 0.92, v * 1.08
                elif pname == "Br":
                    p["lb"], p["ub"] = max(v * 0.5, 0.005), v * 1.5
                elif pname == "Am":
                    p["lb"], p["ub"] = max(v * 0.3, 0.001), v * 2.0
        print(f"  [iter 9d] Strategy: replace L4b (Lorentz) with TaucLorentz - asymmetric lineshape in 1.5-2.5 eV")

    # ===== Iteration 9e: global research - widen all En bounds =====
    if args.iteration >= 9 and args.iter_sub == 'e':
        # Use iter 8 as base, but widen En bounds for global search
        models_spec = load_oscillator_csv(CSV_FILE)
        models_spec[3]["params"]["Einf"]["lb"] = 0.0
        l4 = models_spec.pop(3)
        l4a = {
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 0.12, "vary": True,  "lb": 0.001, "ub": 1.0},
                "Br":   {"value": 0.42, "vary": True,  "lb": 0.1,   "ub": 1.0},
                "En":   {"value": 1.64, "vary": True,  "lb": 1.2,   "ub": 2.0},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,   "ub": 20.0},
            },
        }
        l4b = {
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 1.80, "vary": True,  "lb": 0.54,  "ub": 3.6},
                "Br":   {"value": 0.91, "vary": True,  "lb": 0.5,   "ub": 1.5},
                "En":   {"value": 2.03, "vary": True,  "lb": 1.5,   "ub": 2.5},
                "Einf": {"value": 0.41, "vary": True,  "lb": 0.0,   "ub": 20.0},
            },
        }
        models_spec.insert(3, l4a)
        models_spec.insert(4, l4b)

        # Replace L3 (Lorentz) with TaucLorentz (iter 8 baseline)
        models_spec.pop(2)
        taulorentz_l3_9e = {
            "kind": "TaucLorentz",
            "params": {
                "Am":   {"value": 4.34, "vary": True,  "lb": max(4.34 * 0.3, 0.001), "ub": 4.34 * 2.0},
                "C":    {"value": 0.93, "vary": True,  "lb": 0.5,   "ub": 1.5},
                "En":   {"value": 3.65, "vary": True,  "lb": 3.65 * 0.92, "ub": 3.65 * 1.08},
                "Eg":   {"value": 2.61, "vary": True,  "lb": 1.5,   "ub": 3.5},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,   "ub": 20.0},
            },
        }
        models_spec.insert(2, taulorentz_l3_9e)

        # WIDEN all En bounds for global re-search
        # L2: En [0.5, 3.5] (was [0.7, 2.0])
        d_l2 = models_spec[1]["params"]
        for pname, p in d_l2.items():
            v = 2.64
            p["value"] = v
            if pname == "En":
                p["vary"] = True
                p["lb"], p["ub"] = 0.5, 3.5
            elif pname == "Am":
                p["vary"] = True
                p["value"] = 2.64
                p["lb"], p["ub"] = max(2.64 * 0.3, 0.001), 2.64 * 2.0
            elif pname == "Br":
                p["vary"] = True
                p["value"] = 0.74
                p["lb"], p["ub"] = 0.1, 2.0
            elif pname == "Einf":
                p["vary"] = False
                p["lb"], p["ub"] = 0.0, 20.0
        # TL L3: En [2.5, 5.0] (was [3.36, 3.94])
        d_l3 = models_spec[2]["params"]
        d_l3["En"]["lb"], d_l3["En"]["ub"] = 2.5, 5.0
        d_l3["Eg"]["lb"], d_l3["Eg"]["ub"] = 1.0, 3.5
        d_l3["C"]["lb"], d_l3["C"]["ub"] = 0.3, 2.0
        # L4a: En [0.8, 3.0] (was [1.2, 2.0])
        d_l4a = models_spec[3]["params"]
        d_l4a["En"]["lb"], d_l4a["En"]["ub"] = 0.8, 3.0
        d_l4a["Am"]["lb"], d_l4a["Am"]["ub"] = 0.001, 2.0
        d_l4a["Br"]["lb"], d_l4a["Br"]["ub"] = 0.05, 2.0
        # L4b: En [1.0, 3.5] (was [1.5, 2.5])
        d_l4b = models_spec[4]["params"]
        d_l4b["En"]["lb"], d_l4b["En"]["ub"] = 1.0, 3.5
        d_l4b["Am"]["lb"], d_l4b["Am"]["ub"] = 0.3, 5.0
        d_l4b["Br"]["lb"], d_l4b["Br"]["ub"] = 0.3, 2.0
        d_l4b["Einf"]["lb"], d_l4b["Einf"]["ub"] = 0.0, 20.0
        # L5: En [4.0, 6.5] (was [4.90, 5.76])
        d_l5 = models_spec[5]["params"]
        d_l5["En"]["lb"], d_l5["En"]["ub"] = 4.0, 6.5
        d_l5["Am"]["lb"], d_l5["Am"]["ub"] = 0.1, 5.0
        d_l5["Br"]["lb"], d_l5["Br"]["ub"] = 0.05, 2.0

        # Drude
        d = models_spec[0]["params"]
        d["wp"]["value"] = 2.697
        d["wp"]["lb"], d["wp"]["ub"] = 1.5, 4.0
        d["gamma"]["value"] = 0.437
        d["gamma"]["lb"], d["gamma"]["ub"] = 0.2, 0.8

        print(f"  [iter 9e] Global research with WIDENED En bounds:")
        print(f"    L2: En [0.5, 3.5] (was [0.7, 2.0])")
        print(f"    TL L3: En [2.5, 5.0] (was [3.36, 3.94])")
        print(f"    L4a: En [0.8, 3.0] (was [1.2, 2.0])")
        print(f"    L4b: En [1.0, 3.5] (was [1.5, 2.5])")
        print(f"    L5: En [4.0, 6.5] (was [4.9, 5.76])")
        print(f"  [iter 9e] Strategy: global research - let optimizer explore bigger parameter space")

    # ===== Iteration 10: hybrid - widen L3 (TL) En and L4a En bounds, start from iter 8 =====
    if args.iteration >= 10 and args.iter_sub == 'h':
        # Use iter 8 as base
        models_spec = load_oscillator_csv(CSV_FILE)
        models_spec[3]["params"]["Einf"]["lb"] = 0.0
        l4 = models_spec.pop(3)
        l4a = {
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 0.12, "vary": True,  "lb": 0.001, "ub": 1.0},
                "Br":   {"value": 0.42, "vary": True,  "lb": 0.1,   "ub": 1.0},
                "En":   {"value": 1.64, "vary": True,  "lb": 1.2,   "ub": 2.0},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,   "ub": 20.0},
            },
        }
        l4b = {
            "kind": "Lorentz",
            "params": {
                "Am":   {"value": 1.80, "vary": True,  "lb": 0.54,  "ub": 3.6},
                "Br":   {"value": 0.91, "vary": True,  "lb": 0.5,   "ub": 1.5},
                "En":   {"value": 2.03, "vary": True,  "lb": 1.5,   "ub": 2.5},
                "Einf": {"value": 0.41, "vary": True,  "lb": 0.0,   "ub": 20.0},
            },
        }
        models_spec.insert(3, l4a)
        models_spec.insert(4, l4b)

        # Replace L3 (Lorentz) with TaucLorentz at idx 2 (iter 8 values)
        models_spec.pop(2)
        taulorentz_h = {
            "kind": "TaucLorentz",
            "params": {
                "Am":   {"value": 4.34, "vary": True,  "lb": max(4.34 * 0.3, 0.001), "ub": 4.34 * 2.0},
                "C":    {"value": 0.93, "vary": True,  "lb": 0.5,   "ub": 1.5},
                "En":   {"value": 3.65, "vary": True,  "lb": 2.8,   "ub": 4.5},   # widened from [3.36, 3.94]
                "Eg":   {"value": 2.61, "vary": True,  "lb": 1.5,   "ub": 3.5},
                "Einf": {"value": 0.0,  "vary": False, "lb": 0.0,   "ub": 20.0},
            },
        }
        models_spec.insert(2, taulorentz_h)

        iter8_fit = {
            "Drude":        {"wp": 2.697, "gamma": 0.437, "einf": 0.0},
            "Lorentz_2":    {"Am": 2.64,  "Br": 0.74,   "En": 1.30,   "Einf": 0.0},
            "Lorentz_4a":   {"Am": 0.12,  "Br": 0.42,   "En": 1.64,   "Einf": 0.0},  # iter 5 value
            "Lorentz_4b":   {"Am": 1.80,  "Br": 0.91,   "En": 2.03,   "Einf": 0.41},  # iter 5 value
            "Lorentz_5":    {"Am": 1.22,  "Br": 0.28,   "En": 5.33,   "Einf": 0.0},  # iter 8 value
        }

        d = models_spec[0]["params"]
        for pname, p in d.items():
            v = iter8_fit["Drude"][pname]
            p["value"] = v
            if p["vary"]:
                p["lb"], p["ub"] = v * 0.7, v * 1.3

        d_l2 = models_spec[1]["params"]
        for pname, p in d_l2.items():
            v = iter8_fit["Lorentz_2"][pname]
            p["value"] = v
            if pname == "En":
                p["vary"] = True
                p["lb"], p["ub"] = 0.7, 2.0
            elif p["vary"]:
                p["lb"], p["ub"] = max(v * 0.5, 0.005), v * 1.5
            elif pname == "Einf":
                p["vary"] = False
                p["lb"], p["ub"] = 0.0, 20.0

        # L3 (TL) at idx 2 - keep iter 8 values, but En bounds widened to [2.8, 4.5]
        d_l3 = models_spec[2]["params"]
        for pname, p in d_l3.items():
            v = taulorentz_h["params"][pname]["value"]
            p["value"] = v
            if p["vary"]:
                if pname == "En":
                    p["lb"], p["ub"] = 2.8, 4.5   # WIDENED (was [3.36, 3.94])
                elif pname == "Eg":
                    p["lb"], p["ub"] = 1.5, 3.5
                elif pname == "C":
                    p["lb"], p["ub"] = 0.5, 1.5
                elif pname == "Am":
                    p["lb"], p["ub"] = max(v * 0.3, 0.001), v * 2.0

        # L4a (idx 3) - use iter 5 values but widen En bounds
        d = models_spec[3]["params"]
        for pname, p in d.items():
            v = iter8_fit["Lorentz_4a"][pname]
            p["value"] = v
            if p["vary"]:
                if pname == "En":
                    p["lb"], p["ub"] = 1.0, 2.3   # WIDENED (was [1.2, 2.0])
                elif pname == "Br":
                    p["lb"], p["ub"] = 0.1, 1.5
                elif pname == "Am":
                    p["lb"], p["ub"] = 0.001, 1.5  # widened from 1.0
                elif pname == "Einf":
                    p["vary"] = False
                    p["lb"], p["ub"] = 0.0, 20.0

        # L4b (idx 4)
        d = models_spec[4]["params"]
        for pname, p in d.items():
            v = iter8_fit["Lorentz_4b"][pname]
            p["value"] = v
            if p["vary"]:
                if pname == "En":
                    p["lb"], p["ub"] = 1.5, 2.5
                elif pname == "Br":
                    p["lb"], p["ub"] = 0.5, 1.5
                elif pname == "Am":
                    p["lb"], p["ub"] = max(v * 0.3, 0.001), v * 2.0
                elif pname == "Einf":
                    p["lb"], p["ub"] = 0.0, 20.0

        # L5 (idx 5)
        d = models_spec[5]["params"]
        for pname, p in d.items():
            v = iter8_fit["Lorentz_5"][pname]
            p["value"] = v
            if p["vary"]:
                if pname == "En":
                    p["lb"], p["ub"] = v * 0.92, v * 1.08
                elif pname == "Br":
                    p["lb"], p["ub"] = max(v * 0.5, 0.005), v * 1.5
                elif pname == "Am":
                    p["lb"], p["ub"] = max(v * 0.3, 0.001), v * 2.0
        print(f"  [iter 10h] Hybrid: iter 8 base + widen L3 (TL) En [2.8, 4.5] (was 3.36-3.94) + widen L4a En [1.0, 2.3] (was 1.2-2.0)")

    # Build substrate + structure
    sub = build_substrate(models_spec)
    s = Structure([sub, layer_air()])

    # Print initial params
    print(f"\nInitial parameters (iteration {args.iteration}, {len(models_spec)} models):")
    for i, dm in enumerate(sub.dispersion_models, 1):
        for pname, prm in dm.param_dict.items():
            print(f"  [{i}] {dm.kind} {pname}: value={prm.value}, vary={prm.vary}, bounds={prm.bounds}")

    # Fit with given settings
    print(f"\n=== Fitting (n_starts=5, max_nfev={args.max_nfev}) ===")
    result = fit(s, wl, psi, delta, aoi=float(aoi[0]),
                 n_starts=5, max_nfev=args.max_nfev)

    print(f"\n=== Fit result (iteration {args.iteration}) ===")
    print(result.summary())

    # Report quality
    report_eps_quality(s, wl, psi, delta, float(aoi[0]))
    report(f"Iteration {args.iteration}", s, wl, psi, delta, float(aoi[0]))


if __name__ == "__main__":
    main()