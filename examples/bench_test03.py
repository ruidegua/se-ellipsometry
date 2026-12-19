"""Benchmark test-03: Drude(wp=9) + Lorentz(En=2) on db Si-Schinke.

Truth (per user spec):
    Drude   : wp=9, gamma=0.1, einf=1.0
    Lorentz : Am=5, Br=0.25, En=2, Einf=1.0
    thickness: 100 A (taken from test-01/02 defaults)

Stack: air | film (model, 2 oscillators) | sub (db Si-Schinke, fixed)
Energy: 1-4 eV (151 pts)
AOI: 70 deg

Note: this is exactly the "pathological" combo from test-02 -- Drude wp=9
puts the plasma frequency at 9 eV (way above probe range, so eps<0 everywhere
in probe -> metallic absorption dominates), and Lorentz En=2 sits exactly
on the 0.02-eV grid point (pole at E=2 eV).

Fit: a "reasonable" initial guess (NOT truth + perturbation). Researcher-
style: Drude wp guessed at 6 (typical metallic), Lorentz En guessed at
2.5 (just off-grid, in middle of probe band).

Tests the question: with sane initial guesses, does the optimizer climb
out of the Cauchy+Si degenerate minimum and find the (Drude, Lorentz) basin?
"""

import sys
import time

import numpy as np

from se_ellipsometry.core.layer import (
    DispersionModel,
    Layer,
    layer_air,
    layer_substrate,
)
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.fitting import collect_varying_params, fit
from se_ellipsometry.fitting.optimizer import _needs_thickness_extras
from se_ellipsometry.optics.se_forward import forward_psi_delta

# ---------------------------------------------------------------------------
# User-specified truth values
# ---------------------------------------------------------------------------

TRUTH = {
    "Drude":   {"wp": 9.0, "gamma": 0.1, "einf": 1.0},
    "Lorentz": {"Am": 5.0, "Br": 0.25, "En": 2.0, "Einf": 1.0},
}
THICKNESS_TRUTH = 100.0

# Researcher-style initial guess: off-grid Lorentz En, plausible Drude wp
# for a metal, mild thickness offset.
FIT_INIT = {
    "Drude":   {"wp": 6.0, "gamma": 0.5, "einf": 1.0},
    "Lorentz": {"Am": 3.0, "Br": 0.5,  "En": 2.5, "Einf": 1.0},
}
THICKNESS_INIT = 80.0


def _build_film(osc_specs: list[tuple[str, dict]], thickness_a: float) -> Layer:
    dms = []
    for kind, params in osc_specs:
        dm = DispersionModel(kind)
        for k, v in params.items():
            if k in dm.param_dict:
                dm.param_dict[k].value = v
        dms.append(dm)
    film = Layer(name="film", source="model")
    film.dispersion_models = dms
    film.thickness_param.value = thickness_a
    film.thickness = thickness_a
    return film


def _wl_from_energy(e_lo, e_hi, n_points):
    E = np.linspace(e_lo, e_hi, n_points)
    return 1240.0 / E[::-1]


def _flush_print(*a, **kw):
    print(*a, **kw, flush=True)


def main():
    E_LO, E_HI = 1.0, 4.0
    N_POINTS = 151
    AOI_DEG = 70.0

    wl = _wl_from_energy(E_LO, E_HI, N_POINTS)
    sub = layer_substrate(source="db", name="Si-Schinke")
    sub.db_shelf = "main"
    sub.db_book = "Si"
    sub.db_page = "Schinke"

    truth_specs = [("Drude", TRUTH["Drude"]),
                   ("Lorentz", TRUTH["Lorentz"])]
    film_t = _build_film(truth_specs, THICKNESS_TRUTH)
    stack_t = Structure([sub, film_t, layer_air()])

    # ----- Generate
    t0 = time.perf_counter()
    psi_t, delta_t = forward_psi_delta(stack_t, wl, AOI_DEG)
    t_gen = time.perf_counter() - t0
    rng = np.random.default_rng(42)
    psi_m = psi_t + rng.normal(scale=0.05, size=psi_t.shape)
    delta_m = delta_t + rng.normal(scale=0.05, size=delta_t.shape)
    _flush_print("# Test-03: Drude(wp=9) + Lorentz(En=2) on db Si-Schinke")
    _flush_print(f"# 1-4 eV, {N_POINTS} pts, AOI={AOI_DEG}, t={THICKNESS_TRUTH}A")
    _flush_print(f"\n[gen] forward (refellips fallback): {t_gen*1000:.1f}ms")
    _flush_print(f"      psi: shape={psi_t.shape}, finite={np.all(np.isfinite(psi_t))}")
    _flush_print(f"      delta: finite={np.all(np.isfinite(delta_t))}")

    # ----- Build fit structure with researcher-style initial guesses
    film_f = _build_film(
        [("Drude", FIT_INIT["Drude"]), ("Lorentz", FIT_INIT["Lorentz"])],
        THICKNESS_INIT,
    )
    sub_f = layer_substrate(source="db", name="Si-Schinke")
    sub_f.db_shelf = "main"
    sub_f.db_book = "Si"
    sub_f.db_page = "Schinke"
    stack_f = Structure([sub_f, film_f, layer_air()])

    needs_extras = _needs_thickness_extras(stack_f)

    _flush_print("\n[init] fit structure (researcher-style guess):")
    for name, p, _ in collect_varying_params(stack_f):
        _flush_print(f"  {name}: value={p.value}, bounds={p.bounds}")
    _flush_print(f"  thickness: value={THICKNESS_INIT}, bounds=(10, 10000)")
    _flush_print(f"  Cauchy-aware extras: {'YES' if needs_extras else ' no'}")

    # ----- Fit (default settings: n_starts=5, max_nfev=300)
    _flush_print("\n[fit] === fit(n_starts=5, max_nfev=300) ===")
    t0 = time.perf_counter()
    try:
        result = fit(stack_f, wl, psi_m, delta_m, AOI_DEG,
                     n_starts=5, max_nfev=300)
        t_fit = time.perf_counter() - t0

        _flush_print(f"  time:    {t_fit:.2f}s")
        _flush_print(f"  nfev:    {result.nfev}")
        _flush_print(f"  status:  {result.status}")
        _flush_print(f"  RMSE_p:  {result.rmse_psi:.4e}")
        _flush_print(f"  RMSE_d:  {result.rmse_delta:.4e}")
        _flush_print(f"  verdict: {result.verdict}")

        _flush_print("\n[recovery] truth vs fitted:")
        _flush_print(f"  thickness: truth={THICKNESS_TRUTH}A  fit={result.param_info[0]['value']:.4f}A  "
                     f"err={abs(result.param_info[0]['value']-THICKNESS_TRUTH)/THICKNESS_TRUTH*100:.2f}%")
        for p in result.param_info[1:]:
            n = p["name"]
            parts = n.split("_")
            kind = parts[1] if len(parts) >= 2 else "?"
            pname = parts[-1]
            truth_key = kind
            truth_v = TRUTH[truth_key].get(pname, float("nan"))
            fitted_v = p["value"]
            if truth_v != 0:
                err = abs(fitted_v - truth_v) / abs(truth_v) * 100
                _flush_print(f"  {kind}.{pname:>4s}: truth={truth_v:.4g}  "
                             f"fit={fitted_v:.4g}  err={err:.2f}%")
            else:
                _flush_print(f"  {kind}.{pname:>4s}: truth={truth_v:.4g}  fit={fitted_v:.4g}")

        return result, t_fit
    except Exception as ex:
        _flush_print(f"  FAIL: {type(ex).__name__}: {ex}")
        return None, time.perf_counter() - t0


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        _flush_print(f"ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
