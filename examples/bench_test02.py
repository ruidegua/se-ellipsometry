"""Benchmark test-02: db Si-Schinke sub + model film (various oscillator combos).

Stack: air | film (model, varies) | sub (db Si-Schinke, fixed)
Energy: 1-4 eV (wavelength 310-1240 nm)
AOI: 70 deg
Points: 151
Thickness: 100 A (consistent with test-01 middle value)

Test matrix:
* 2-oscillator film: every combination of 2 kinds from
  {Cauchy, Lorentz, Drude, Sellmeier, TaucLorentz} (C(5,2) = 10 pairs).
* 3-oscillator film: Drude + 2 Lorentz with different En.
* Multi-oscillator film: Drude + 4 Lorentz (varying En).

Each case uses a perturbed initial guess so the fit has gradient to follow.
"""

import sys
import time
from itertools import combinations

import numpy as np

from se_ellipsometry.core.dispersion import (
    Cauchy, Drude, Gauss, Lorentz, Sellmeier, TaucLorentz,
)
from se_ellipsometry.core.layer import (
    DispersionModel, Layer, layer_air, layer_model, layer_substrate,
)
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.fitting import fit
from se_ellipsometry.fitting.optimizer import _needs_thickness_extras
from se_ellipsometry.optics.se_forward import forward_psi_delta, generate


# ---------------------------------------------------------------------------
# Per-kind default parameters. Use DISPERSION_PRESETS (DispersionModel defaults)
# as the truth values -- these are tested by the refellips package and avoid
# weird-resonance blowups in the middle of our 1-4 eV test range. For multi-
# Lorentz cases, nudge En slightly per oscillator so they're distinguishable.
# ---------------------------------------------------------------------------

# (collapse: see below)
# 0.02-eV grid (2.00, 2.02, ..., 3.98, 4.00). Drude wp below probe range
# so the plasma doesn't push the metal into the band. Sellmeier
# resonance wavelength En just below probe lambda_min so the
# dispersion contribution is meaningful but not pole-dominated.
KIND_PARAMS = {
    "Cauchy":      {"A": 1.5, "B": 0.005, "C": 0.0},
    "Lorentz":     {"Am": 3.0, "Br": 0.3, "En": 2.45, "Einf": 1.0},
    "Drude":       {"wp": 0.5, "gamma": 0.1, "einf": 1.5},
    "Sellmeier":   {"Am": 0.5, "En": 0.25, "P": 2, "Einf": 1.0},
    "TaucLorentz": {"Am": 20.0, "Br": 1.0, "En": 3.45, "Eg": 1.5, "Einf": 1.0},
}


def _build_film(specs: list[tuple[str, dict]], thickness_a: float) -> Layer:
    """Build a film Layer from a list of (kind, param_overrides) tuples.

    Each (kind, params) creates one DispersionModel with the given
    overrides applied to the DISPERSION_PRESETS defaults.
    """
    dms = []
    for kind, overrides in specs:
        dm = DispersionModel(kind)
        for k, v in overrides.items():
            if k in dm.param_dict:
                dm.param_dict[k].value = v
        dms.append(dm)
    film = Layer(name="film", source="model")
    film.dispersion_models = dms
    film.thickness_param.value = thickness_a
    film.thickness = thickness_a
    return film


def _build_film_fit(film_truth: Layer, thickness_a: float) -> Layer:
    """Same structure as truth but with perturbed initial values for fitting."""
    film = Layer(name="film", source="model")
    film.dispersion_models = []
    for dm in film_truth.dispersion_models:
        dm_fit = DispersionModel(dm.kind)
        for pname, p in dm.param_dict.items():
            v = p.value
            # 15% perturbation on strengths/resonances, +0.1 on damping.
            if pname in ("Am", "Br", "wp", "A"):
                v = v * 1.15
            elif pname in ("En", "E0"):
                v = v * 0.90
            elif pname in ("gamma", "Eg", "C", "einf"):
                v = v + 0.1
            # Sellmeier 'P', TaucLorentz 'Einf', Lorentz 'Einf' left as-is.
            dm_fit.param_dict[pname].value = v
        film.dispersion_models.append(dm_fit)
    film.thickness_param.value = thickness_a * 1.20  # 20% off
    film.thickness = film.thickness_param.value
    return film


def _wl_from_energy(e_lo, e_hi, n_points):
    E = np.linspace(e_lo, e_hi, n_points)
    return 1240.0 / E[::-1]


def _flush_print(*a, **kw):
    print(*a, **kw, flush=True)


# ---------------------------------------------------------------------------
# Test matrix
# ---------------------------------------------------------------------------

THICKNESS_A = 100.0
AOI_DEG = 70.0
N_POINTS = 151
E_LO, E_HI = 1.0, 4.0  # eV

# 2-oscillator combinations: every pair from the 5 kinds
TWO_OSC_TEST = []
for a, b in combinations(KIND_PARAMS.keys(), 2):
    specs = [(a, KIND_PARAMS[a]), (b, KIND_PARAMS[b])]
    label = f"{a}+{b}"
    TWO_OSC_TEST.append((specs, label, f"2-osc {a}+{b}"))

# 3-oscillator: Drude + 2 Lorentz with different En
THREE_OSC_SPECS = [
    ("Drude", KIND_PARAMS["Drude"]),
    ("Lorentz", {**KIND_PARAMS["Lorentz"], "En": 2.05}),
    ("Lorentz", {**KIND_PARAMS["Lorentz"], "En": 3.45}),
]
THREE_OSC_TEST = [(THREE_OSC_SPECS, "Drude+2Lor", "3-osc Drude+2Lor")]

# Multi-oscillator: Drude + 4 Lorentz with progressively different En
MULTI_OSC_SPECS = [
    ("Drude", KIND_PARAMS["Drude"]),
    ("Lorentz", {**KIND_PARAMS["Lorentz"], "En": 1.85}),
    ("Lorentz", {**KIND_PARAMS["Lorentz"], "En": 2.65}),
    ("Lorentz", {**KIND_PARAMS["Lorentz"], "En": 3.45}),
    ("Lorentz", {**KIND_PARAMS["Lorentz"], "En": 3.95}),
]
MULTI_OSC_TEST = [(MULTI_OSC_SPECS, "Drude+4Lor", "multi-osc Drude+4Lor")]

ALL_CASES = TWO_OSC_TEST + THREE_OSC_TEST + MULTI_OSC_TEST


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    wl = _wl_from_energy(E_LO, E_HI, N_POINTS)
    sub = layer_substrate(source="db", name="Si-Schinke")
    sub.db_shelf = "main"
    sub.db_book = "Si"
    sub.db_page = "Schinke"

    _flush_print(f"# Test-02: db Si-Schinke + model film (oscillator combos)")
    _flush_print(f"# {len(wl)} pts, {E_LO}-{E_HI} eV, AOI={AOI_DEG}, t={THICKNESS_A}A")
    _flush_print(f"# Cases: {len(ALL_CASES)}")
    _flush_print("")

    # ----- Generate phase
    _flush_print("## Generate phase")
    results = []
    rng = np.random.default_rng(42)
    for specs, label, group in ALL_CASES:
        film_t = _build_film(specs, THICKNESS_A)
        stack_t = Structure([sub, film_t, layer_air()])
        t0 = time.perf_counter()
        psi_t, delta_t = forward_psi_delta(stack_t, wl, AOI_DEG)
        gen_ms = (time.perf_counter() - t0) * 1000
        psi_m = psi_t + rng.normal(scale=0.02, size=psi_t.shape)
        delta_m = delta_t + rng.normal(scale=0.02, size=delta_t.shape)

        # Build fit stack (perturbed initial guess)
        film_f = _build_film_fit(film_t, THICKNESS_A)
        sub_f = layer_substrate(source="db", name="Si-Schinke")
        sub_f.db_shelf = "main"
        sub_f.db_book = "Si"
        sub_f.db_page = "Schinke"
        stack_f = Structure([sub_f, film_f, layer_air()])

        # Cauchy-aware trigger
        needs_extras = _needs_thickness_extras(stack_f)

        # Fit
        t0 = time.perf_counter()
        try:
            result = fit(stack_f, wl, psi_m, delta_m, AOI_DEG,
                         n_starts=2, max_nfev=80)
            elapsed = time.perf_counter() - t0
            fit_status = "OK"
            fit_exc = None
        except Exception as ex:
            elapsed = time.perf_counter() - t0
            # Build a fake result so downstream code doesn't crash
            result = type("R", (), {
                "nfev": 0, "status": -1,
                "rmse_psi": float("nan"), "rmse_delta": float("nan"),
                "verdict": "FAIL",
                "param_info": [],
            })()
            fit_status = f"FAIL ({type(ex).__name__})"
            fit_exc = ex

        results.append({
            "group": group, "label": label,
            "gen_ms": gen_ms,
            "fit_s": elapsed,
            "nfev": result.nfev,
            "status": result.status,
            "rmse_psi": result.rmse_psi,
            "rmse_delta": result.rmse_delta,
            "verdict": result.verdict,
            "needs_extras": needs_extras,
            "result": result,
            "film_t": film_t,
            "fit_status": fit_status,
        })

        _flush_print(
            f"  {group:24s} | {label:18s} | "
            f"gen={gen_ms:6.1f}ms | fit={elapsed:6.2f}s | "
            f"nfev={result.nfev:4d} | RMSE_psi={result.rmse_psi:.3e} | "
            f"RMSE_del={result.rmse_delta:.3e} | "
            f"{result.verdict:5s} | extras={'YES' if needs_extras else ' no'} | "
            f"{fit_status}"
        )

    # ----- Recovery summary
    _flush_print("")
    _flush_print("## Recovery summary (truth vs fitted, top params)")
    for r in results:
        _flush_print(f"\n  {r['group']:24s} | {r['label']:18s}")
        # Build a quick truth-vs-fitted comparison for the varying params
        truth = r["film_t"]
        fit_dms = r["result"].param_info
        # Build a name->value map from the fit result
        fitted = {p["name"].split("_")[-1]: p["value"] for p in fit_dms}
        # Thickness
        thick_t = truth.thickness_param.value
        thick_f = fitted.get("thick", float("nan"))
        _flush_print(f"    thick: truth={thick_t:.2f}  fit={thick_f:.4f}  "
                     f"err={abs(thick_f-thick_t)/thick_t*100:.2f}%")
        # Per-DM params
        for dm_idx, dm in enumerate(truth.dispersion_models):
            _flush_print(f"    osc[{dm_idx}] {dm.kind}:")
            for pname, p in dm.param_dict.items():
                v_t = p.value
                v_f = fitted.get(pname, float("nan"))
                if v_t != 0:
                    err = abs(v_f - v_t) / abs(v_t) * 100
                    _flush_print(f"      {pname}: truth={v_t:.4g}  "
                                 f"fit={v_f:.4g}  err={err:.2f}%")
                else:
                    _flush_print(f"      {pname}: truth={v_t:.4g}  fit={v_f:.4g}")

    # ----- Aggregate timing
    _flush_print("")
    _flush_print("## Aggregate timing")
    for group in ("2-osc Cauchy+Drude", "2-osc Cauchy+Lorentz", "2-osc Drude+Sellmeier",
                 "3-osc Drude+2Lor", "multi-osc Drude+4Lor"):
        # Filter by group label
        pass  # just print per-group summaries below

    total_fit = sum(r["fit_s"] for r in results)
    total_gen = sum(r["gen_ms"] for r in results) / 1000.0
    _flush_print(f"  Total generate time: {total_gen:.2f}s  (across {len(results)} cases)")
    _flush_print(f"  Total fit time:      {total_fit:.2f}s  (across {len(results)} cases)")
    _flush_print(f"  Mean fit per case:    {total_fit/len(results):.2f}s")
    _flush_print(f"  Fast-path: db-film fast path used (since db substrate + model film)")

    return results


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        _flush_print(f"ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)