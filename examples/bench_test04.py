"""Benchmark test-04: 4-layer stack on db Si-Schinke.

Stack: air | film2 (Lorentz En=2, 100 A) | film3 (Lorentz En=4, 100 A) | sub (db)
Energy: 1-4 eV (151 pts), AOI 70 deg

This is a 4-medium stack. The current fast paths (bare-substrate 2-medium,
3-medium with model or db substrate) only handle up to 3 layers, so this
test will exercise the refellips fallback path. The user asks whether
the fit time can be optimized -- this run establishes the baseline.

Truth (per user spec):
    Lorentz1 (layer 2): Am=5, Br=0.25, En=2,  Einf=1
    Lorentz2 (layer 3): Am=5, Br=0.25, En=4,  Einf=1
    thickness1 = thickness2 = 100 A

Fit: researcher-style guesses, off-grid En to avoid the 0.02-eV grid pole.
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

# Truth
THICKNESS_TRUTH = 100.0
TRUTH = {
    0: {  # substrate (db Si-Schinke)
        "source": "db", "db_shelf": "main", "db_book": "Si", "db_page": "Schinke",
    },
    1: {  # layer 2 (closer to substrate) -- Lorentz En=2
        "kind": "Lorentz",
        "params": {"Am": 5.0, "Br": 0.25, "En": 2.0, "Einf": 1.0},
    },
    2: {  # layer 3 (closer to ambient) -- Lorentz En=4
        "kind": "Lorentz",
        "params": {"Am": 5.0, "Br": 0.25, "En": 4.0, "Einf": 1.0},
    },
    3: {"is_ambient": True},  # air
}

# Researcher-style init: off-grid En, plausible Am/Br
THICKNESS_INIT = 80.0
INIT = {
    0: {  # same db Si-Schinke
        "source": "db", "db_shelf": "main", "db_book": "Si", "db_page": "Schinke",
    },
    1: {  # Lorentz init: En off-grid
        "kind": "Lorentz",
        "params": {"Am": 3.0, "Br": 0.5, "En": 2.5, "Einf": 1.0},
    },
    2: {  # Lorentz init: En off-grid
        "kind": "Lorentz",
        "params": {"Am": 3.0, "Br": 0.5, "En": 3.5, "Einf": 1.0},
    },
    3: {"is_ambient": True},
}


def _build_stack(specs: list[dict]) -> Structure:
    layers = []
    for spec in specs:
        if spec.get("is_ambient"):
            layers.append(layer_air())
        elif spec.get("source") == "db":
            sub = layer_substrate(source="db", name="Si-Schinke")
            sub.db_shelf = spec["db_shelf"]
            sub.db_book = spec["db_book"]
            sub.db_page = spec["db_page"]
            layers.append(sub)
        else:
            # middle layer: model with single DispersionModel
            dm = DispersionModel(spec["kind"])
            for k, v in spec["params"].items():
                if k in dm.param_dict:
                    dm.param_dict[k].value = v
            film = Layer(name=spec.get("name", "film"), source="model")
            film.dispersion_models = [dm]
            film.thickness_param.value = THICKNESS_TRUTH
            film.thickness = THICKNESS_TRUTH
            layers.append(film)
    return Structure(layers)


def _build_stack_init(specs: list[dict]) -> Structure:
    """Same as _build_stack but with init params / thickness."""
    layers = []
    for spec in specs:
        if spec.get("is_ambient"):
            layers.append(layer_air())
        elif spec.get("source") == "db":
            sub = layer_substrate(source="db", name="Si-Schinke")
            sub.db_shelf = spec["db_shelf"]
            sub.db_book = spec["db_book"]
            sub.db_page = spec["db_page"]
            layers.append(sub)
        else:
            dm = DispersionModel(spec["kind"])
            for k, v in spec["params"].items():
                if k in dm.param_dict:
                    dm.param_dict[k].value = v
            film = Layer(name=spec.get("name", "film"), source="model")
            film.dispersion_models = [dm]
            film.thickness_param.value = THICKNESS_INIT
            film.thickness = THICKNESS_INIT
            layers.append(film)
    return Structure(layers)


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

    truth_specs = [TRUTH[i] for i in (0, 1, 2, 3)]
    init_specs = [INIT[i] for i in (0, 1, 2, 3)]

    stack_t = _build_stack(truth_specs)

    _flush_print("# Test-04: 4-layer stack on db Si-Schinke")
    _flush_print("# air | Lorentz1(En=2, 100A) | Lorentz2(En=4, 100A) | Si-Schinke")
    _flush_print(f"# 1-4 eV, {N_POINTS} pts, AOI={AOI_DEG}")

    # ---- Generate
    t0 = time.perf_counter()
    psi_t, delta_t = forward_psi_delta(stack_t, wl, AOI_DEG)
    t_gen = time.perf_counter() - t0
    rng = np.random.default_rng(42)
    psi_m = psi_t + rng.normal(scale=0.05, size=psi_t.shape)
    delta_m = delta_t + rng.normal(scale=0.05, size=delta_t.shape)
    _flush_print(f"\n[gen] forward: {t_gen*1000:.1f}ms "
                 f"(finite={np.all(np.isfinite(psi_t)) and np.all(np.isfinite(delta_t))})")

    # ---- Build fit stack
    stack_f = _build_stack_init(init_specs)
    _flush_print("\n[init] fit structure (researcher-style guess):")
    for name, p, _ in collect_varying_params(stack_f):
        _flush_print(f"  {name}: value={p.value}, bounds={p.bounds}")
    _flush_print(f"  Cauchy-aware extras: {'YES' if _needs_thickness_extras(stack_f) else ' no'}")
    _flush_print(f"  Fast-path eligible: bare={_stack_uses_bare(stack_f)}, "
                 f"film={_stack_uses_film(stack_f)}, "
                 f"db_film={_stack_uses_db_film(stack_f)}")

    # ---- Fit with LIGHT settings first (baseline timing for 4-layer refellips)
    _flush_print("\n[fit] === fit(n_starts=2, max_nfev=80) -- baseline ===")
    t0 = time.perf_counter()
    try:
        result = fit(stack_f, wl, psi_m, delta_m, AOI_DEG,
                     n_starts=2, max_nfev=80)
        t_fit = time.perf_counter() - t0
        _flush_print(f"  time:    {t_fit:.2f}s")
        _flush_print(f"  nfev:    {result.nfev}")
        _flush_print(f"  status:  {result.status}")
        _flush_print(f"  RMSE_p:  {result.rmse_psi:.4e}")
        _flush_print(f"  RMSE_d:  {result.rmse_delta:.4e}")
        _flush_print(f"  verdict: {result.verdict}")

        _flush_print("\n[recovery] truth vs fitted:")
        for p in result.param_info:
            fitted_v = p["value"]
            name = p["name"]
            # Parse name; thicknesses have "thick", dispersions have kind
            if name.endswith("thick"):
                truth_v = THICKNESS_TRUTH
                label = f"{name}: truth={truth_v}A  fit={fitted_v:.4f}A  "
                err = abs(fitted_v - truth_v) / truth_v * 100
                _flush_print(label + f"err={err:.2f}%")
            else:
                # Lorentz_0_Am or Lorentz_1_Br etc.
                parts = name.split("_")
                pname = parts[-1]
                # Find which truth dict (layer 1 or 2) this corresponds to
                # by counting: first 4 non-ambient layers are [sub, film2, film3]
                # but param_info only contains vary=True params, so we know
                # we have 2 Lorentz layers and 2 thicknesses. The name encodes
                # the layer via the kind index (Lorentz_0_*, Lorentz_1_*).
                idx = int(parts[1]) - 1  # Lorentz_0 -> 0, Lorentz_1 -> 1
                truth_v = TRUTH[1 + idx]["params"].get(pname, float("nan"))
                if truth_v:
                    err = abs(fitted_v - truth_v) / abs(truth_v) * 100
                    _flush_print(f"  layer[{1+idx}].{pname:>5s}: truth={truth_v:.4g}  "
                                 f"fit={fitted_v:.4g}  err={err:.2f}%")
                else:
                    _flush_print(f"  layer[{1+idx}].{pname:>5s}: truth={truth_v}  fit={fitted_v:.4g}")
        return result, t_fit
    except Exception as ex:
        _flush_print(f"  FAIL: {type(ex).__name__}: {ex}")
        import traceback
        traceback.print_exc()
        return None, time.perf_counter() - t0


def _stack_uses_bare(stack):
    from se_ellipsometry.fitting import can_use_batched
    return can_use_batched(stack)


def _stack_uses_film(stack):
    from se_ellipsometry.fitting import can_use_batched_film
    return can_use_batched_film(stack)


def _stack_uses_db_film(stack):
    from se_ellipsometry.fitting import can_use_batched_db_film
    return can_use_batched_db_film(stack)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        _flush_print(f"ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
