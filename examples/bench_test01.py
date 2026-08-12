"""Benchmark test-01: db Si-Schinke substrate + model film (1-2 Lorentz).

Generate synthetic Psi/Delta for each (config, thickness) combination,
then fit and report recovered parameters + fit time.

Stack: air | film (model, varies) | sub (db Si-Schinke, fixed)
Energy: 1-4 eV (wavelength 310-1240 nm)
AOI: 70 deg
Points: 151
"""

import sys
import time

import numpy as np

from se_ellipsometry.core.dispersion import Lorentz
from se_ellipsometry.core.layer import (
    DispersionModel, layer_air, layer_model, layer_substrate,
)
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.fitting import collect_varying_params, fit
from se_ellipsometry.optics.se_forward import forward_psi_delta, generate


# ---------------------------------------------------------------------------
# Test matrix
# ---------------------------------------------------------------------------

# Model A: 1 Lorentz oscillator
CONFIG_A = {
    "name": "A-1Lor",
    "oscillators": [
        dict(Am=5.0, Br=0.5, En=3.0, Einf=1.5),
    ],
}

# Model B: 2 Lorentz oscillators (different resonance energies -> combined
# dielectric has two absorption peaks; tests Cauchy-aware gating does NOT
# fire, so we should see the fast path + no extras).
CONFIG_B = {
    "name": "B-2Lor",
    "oscillators": [
        dict(Am=3.0, Br=0.3, En=2.0, Einf=1.0),
        dict(Am=5.0, Br=0.5, En=3.5, Einf=1.0),
    ],
}

THICKNESSES = [20.0, 40.0, 100.0, 200.0]  # Angstrom

AOI_DEG = 70.0
N_POINTS = 151
E_LO, E_HI = 1.0, 4.0  # eV


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def _build_substrate() -> object:
    """Si-Schinke (fixed, db source -- no dispersion_models to vary)."""
    sub = layer_substrate(source="db", name="Si-Schinke")
    sub.db_shelf = "main"
    sub.db_book = "Si"
    sub.db_page = "Schinke"
    return sub


def _build_film_truth(oscillator_specs: list[dict], thickness_a: float) -> object:
    """Build the truth film layer with one or more Lorentz oscillators."""
    dms = []
    for spec in oscillator_specs:
        dm = DispersionModel("Lorentz")
        for k, v in spec.items():
            if k in dm.param_dict:
                dm.param_dict[k].value = v
        dms.append(dm)
    # layer_model expects a single dispersion; combine via the trick:
    # if multiple dms, build via CombinedDispersion or merge manually.
    # Simpler path: build film with the first dm + add the rest to its
    # combined list. But layer_model expects a single ScattererSE.
    # Use the model-source + multi-DM path by building a Layer directly.
    from se_ellipsometry.core.layer import Layer
    film = Layer(name="film", source="model")
    film.dispersion_models = dms
    film.thickness_param.value = thickness_a
    film.thickness = thickness_a
    return film


def _build_film_fit(oscillator_specs: list[dict], thickness_a: float) -> object:
    """Build the fit-initial film layer; same structure as truth but values
    can be off so the optimizer has work to do."""
    # Perturb the initial values by a small but realistic offset so the
    # fit actually has gradient to follow.
    dms = []
    for spec in oscillator_specs:
        dm = DispersionModel("Lorentz")
        for k, v in spec.items():
            if k in dm.param_dict:
                # 10% perturbation on Am/Br, 5% on En, +0.2 on Einf.
                offset = 1.10 if k in ("Am", "Br") else (1.05 if k == "En" else 1.0)
                if k == "Einf":
                    dm.param_dict[k].value = v + 0.2
                else:
                    dm.param_dict[k].value = v * offset
        dms.append(dm)
    from se_ellipsometry.core.layer import Layer
    film = Layer(name="film", source="model")
    film.dispersion_models = dms
    film.thickness_param.value = thickness_a * 1.20  # 20% off
    film.thickness = film.thickness_param.value
    return film


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _wl_from_energy(e_lo: float, e_hi: float, n_points: int) -> np.ndarray:
    """Wavelength grid in nm, ascending (refellips convention).

    E(eV) = 1240 / lambda(nm). So:
        E_lo -> lambda_hi (longest wavelength)
        E_hi -> lambda_lo (shortest wavelength)
    Return ascending lambda.
    """
    E = np.linspace(e_lo, e_hi, n_points)
    return 1240.0 / E[::-1]


def _flush_print(*a, **kw):
    print(*a, **kw, flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    wl = _wl_from_energy(E_LO, E_HI, N_POINTS)
    sub_t = _build_substrate()

    cases = []
    for cfg in (CONFIG_A, CONFIG_B):
        for t in THICKNESSES:
            cases.append((cfg, t))

    results = []

    _flush_print(f"# Test-01: db Si-Schinke sub + model film, "
                 f"{len(wl)} pts, {E_LO}-{E_HI} eV, AOI={AOI_DEG}")
    _flush_print(f"# Configs: A=1Lor, B=2Lor  Thicknesses: {THICKNESSES} A")
    _flush_print("")

    # ----- Generate (do this once per case to surface any db-load errors early)
    _flush_print("## Generate phase")
    for cfg, t in cases:
        film_t = _build_film_truth(cfg["oscillators"], t)
        stack_t = Structure([sub_t, film_t, layer_air()])
        t0 = time.perf_counter()
        psi, delta = forward_psi_delta(stack_t, wl, AOI_DEG)
        gen_ms = (time.perf_counter() - t0) * 1000
        _flush_print(
            f"  {cfg['name']:8s} t={t:5.1f}A  psi.shape={psi.shape} "
            f"finite={np.all(np.isfinite(psi))}  gen={gen_ms:.1f}ms"
        )

    # ----- Add small noise once per case
    rng = np.random.default_rng(42)

    _flush_print("")
    _flush_print("## Fit phase (n_starts=2, max_nfev=80; Lorentz -> Cauchy extras SKIPPED)")
    _flush_print(f"{'config':<8s} {'t/A':>6s} {'time/s':>8s} "
                 f"{'nfev':>5s} {'status':>6s} {'RMSE_psi':>10s} "
                 f"{'RMSE_del':>10s} {'verdict':>6s}")

    for cfg, t in cases:
        film_t = _build_film_truth(cfg["oscillators"], t)
        stack_t = Structure([sub_t, film_t, layer_air()])
        psi_t, delta_t = forward_psi_delta(stack_t, wl, AOI_DEG)
        psi_m = psi_t + rng.normal(scale=0.02, size=psi_t.shape)
        delta_m = delta_t + rng.normal(scale=0.02, size=delta_t.shape)

        # Build fit structure (perturbed initial guess)
        sub_f = _build_substrate()  # same db page, no vary params
        film_f = _build_film_fit(cfg["oscillators"], t)
        stack_f = Structure([sub_f, film_f, layer_air()])

        # Quick check: which fast path will fit() use?
        from se_ellipsometry.fitting import (
            can_use_batched, can_use_batched_film, fit,
        )
        fast_bare = can_use_batched(stack_f)
        fast_film = can_use_batched_film(stack_f)

        var_info = collect_varying_params(stack_f)
        t0 = time.perf_counter()
        result = fit(stack_f, wl, psi_m, delta_m, AOI_DEG,
                     n_starts=2, max_nfev=80)
        elapsed = time.perf_counter() - t0

        results.append({
            "config": cfg["name"],
            "thickness": t,
            "fast_bare": fast_bare,
            "fast_film": fast_film,
            "time_s": elapsed,
            "nfev": result.nfev,
            "status": result.status,
            "rmse_psi": result.rmse_psi,
            "rmse_delta": result.rmse_delta,
            "verdict": result.verdict,
            "result": result,
        })

        _flush_print(
            f"  {cfg['name']:8s} {t:6.1f} {elapsed:8.2f} "
            f"{result.nfev:5d} {result.status:6d} "
            f"{result.rmse_psi:10.4e} {result.rmse_delta:10.4e} "
            f"{result.verdict:>6s}"
        )

    # ----- Recovery summary
    _flush_print("")
    _flush_print("## Recovery summary (truth vs fitted)")
    for r in results:
        _flush_print(f"\n  {r['config']} t={r['thickness']}A:")
        # Param info
        for p in r["result"].param_info:
            _flush_print(f"    {p['name']}: {p['value']:.6g}")

    # ----- Fast-path coverage
    _flush_print("")
    _flush_print("## Fast-path dispatch")
    for r in results:
        path = "bare" if r["fast_bare"] else ("film" if r["fast_film"] else "refellips")
        _flush_print(f"  {r['config']} t={r['thickness']}A -> {path}")

    return results


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        _flush_print(f"ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)