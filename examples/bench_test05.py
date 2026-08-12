"""Benchmark test-05: 4-layer stack (2 Lorentz films + db Si-Schinke + air).

Same physics as test-04 but with a fixed recovery parser so we get
truth-vs-fit numbers, plus explicit reporting of which fast path
(bare / film / db_film / stack) was eligible and which was actually used.

Stack (bottom -> top, per user spec): sub(layer0) | layer2 Lorentz En=2
                                          | layer3 Lorentz En=4
                                          | air (ambient)
"""
import sys
import time
import re
import numpy as np

from se_ellipsometry.core.layer import (
    DispersionModel, Layer, layer_air, layer_substrate,
)
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.fitting import (
    collect_varying_params, fit,
    can_use_batched, can_use_batched_film, can_use_batched_db_film,
    can_use_batched_stack,
)
from se_ellipsometry.fitting.optimizer import _needs_thickness_extras
from se_ellipsometry.optics.se_forward import forward_psi_delta


THICKNESS_TRUTH = 100.0

# layer 1: Lorentz En=2 (closer to substrate)
# layer 2: Lorentz En=4 (closer to ambient)
TRUTH_LAYERS = [
    {  # substrate
        "source": "db", "db_shelf": "main", "db_book": "Si", "db_page": "Schinke",
    },
    {  # layer 2 (Lorentz En=2)
        "kind": "Lorentz",
        "params": {"Am": 5.0, "Br": 0.25, "En": 2.0, "Einf": 1.0},
        "tag": "L2",
    },
    {  # layer 3 (Lorentz En=4)
        "kind": "Lorentz",
        "params": {"Am": 5.0, "Br": 0.25, "En": 4.0, "Einf": 1.0},
        "tag": "L3",
    },
    {"is_ambient": True},
]

THICKNESS_INIT = 80.0
# Researcher-style off-grid init to avoid the 0.02-eV grid pole
INIT_LAYERS = [
    {"source": "db", "db_shelf": "main", "db_book": "Si", "db_page": "Schinke"},
    {"kind": "Lorentz",
     "params": {"Am": 3.0, "Br": 0.5, "En": 2.5, "Einf": 1.0}, "tag": "L2"},
    {"kind": "Lorentz",
     "params": {"Am": 3.0, "Br": 0.5, "En": 3.5, "Einf": 1.0}, "tag": "L3"},
    {"is_ambient": True},
]


def _build(specs):
    layers = []
    for spec in specs:
        if spec.get("is_ambient"):
            layers.append(layer_air())
        elif spec.get("source") == "db":
            s = layer_substrate(source="db", name="Si-Schinke")
            s.db_shelf, s.db_book, s.db_page = spec["db_shelf"], spec["db_book"], spec["db_page"]
            layers.append(s)
        else:
            dm = DispersionModel(spec["kind"])
            for k, v in spec["params"].items():
                if k in dm.param_dict:
                    dm.param_dict[k].value = v
            f = Layer(name=spec.get("name", "film"), source="model")
            f.dispersion_models = [dm]
            f.thickness_param.value = spec.get("_thk",
                                              THICKNESS_TRUTH if "_thk" not in spec
                                              else spec["_thk"])
            f.thickness = f.thickness_param.value
            layers.append(f)
    return Structure(layers)


def _build_truth():
    return _build(TRUTH_LAYERS)


def _build_init():
    specs = []
    for s in INIT_LAYERS:
        s = dict(s)
        s["_thk"] = THICKNESS_INIT
        specs.append(s)
    return _build(specs)


def _wl(E_lo, E_hi, n):
    E = np.linspace(E_lo, E_hi, n)
    return 1240.0 / E[::-1]


# Regex to extract (layer_tag, param) from fitted param name
# We tag layers L2/L3 in build; param name is like "film_Lorentz_0_Am"
# map back via layer.tag.
def _parse_param(name):
    """Return (truth_layer_dict, param_name, fitted_value)."""
    m = re.match(r"film_(Lorentz)_(\d+)_(Am|Br|En|Einf|thick)", name)
    if not m:
        return None
    kind, idx_str, pname = m.group(1), int(m.group(2)), m.group(3)
    # idx=0 -> layer 1 in TRUTH_LAYERS (=L2), idx=1 -> layer 2 (=L3)
    truth_layer = TRUTH_LAYERS[1 + idx_str]
    return truth_layer, pname


def main():
    E_LO, E_HI, N_PTS, AOI = 1.0, 4.0, 151, 70.0
    wl = _wl(E_LO, E_HI, N_PTS)

    print("# Test-05: 4-layer stack (2 Lorentz films + db Si-Schinke + air)")
    print("# bottom->top: sub | L2 Lorentz(En=2,100A) | L3 Lorentz(En=4,100A) | air")
    print(f"# {E_LO}-{E_HI} eV, {N_PTS} pts, AOI={AOI}")

    stack_t = _build_truth()
    stack_f = _build_init()

    print("\n[stack] layers:")
    for i, L in enumerate(stack_t.layers):
        print(f"  [{i}] {L.name!r}  src={L.source}  thk={getattr(L,'thickness',None)}")

    print("\n[eligibility]")
    print(f"  can_use_batched       (bare sub 2-layer):    {can_use_batched(stack_t)}")
    print(f"  can_use_batched_film  (3-layer model film):  {can_use_batched_film(stack_t)}")
    print(f"  can_use_batched_db_film(3-layer db film):    {can_use_batched_db_film(stack_t)}")
    print(f"  can_use_batched_stack (N-layer):             {can_use_batched_stack(stack_t)}")

    # ---- Generate
    print("\n[gen]")
    t0 = time.perf_counter()
    psi_t, delta_t = forward_psi_delta(stack_t, wl, AOI)
    t_gen = time.perf_counter() - t0
    rng = np.random.default_rng(42)
    NOISE = 0.05
    psi_m = psi_t + rng.normal(scale=NOISE, size=psi_t.shape)
    delta_m = delta_t + rng.normal(scale=NOISE, size=delta_t.shape)
    print(f"  forward: {t_gen*1000:.1f}ms  finite={np.all(np.isfinite(psi_t)) and np.all(np.isfinite(delta_t))}")
    print(f"  noise:   {NOISE} deg on Psi/Delta")

    print("\n[init] vary params:")
    for name, p, _ in collect_varying_params(stack_f):
        print(f"  {name:24s} val={p.value:<8g} bounds={p.bounds}")
    print(f"  Cauchy-aware extras: {'YES' if _needs_thickness_extras(stack_f) else 'no'}")

    # ---- Fit with the settings the baseline used
    print("\n[fit] === n_starts=2, max_nfev=80 ===")
    t0 = time.perf_counter()
    try:
        result = fit(stack_f, wl, psi_m, delta_m, AOI,
                     n_starts=2, max_nfev=80)
        t_fit = time.perf_counter() - t0
        print(f"  time:    {t_fit:.2f}s")
        print(f"  nfev:    {result.nfev}")
        print(f"  status:  {result.status}")
        print(f"  RMSE_p:  {result.rmse_psi:.4e}")
        print(f"  RMSE_d:  {result.rmse_delta:.4e}")
        print(f"  verdict: {result.verdict}")

        print("\n[recovery] truth vs fit:")
        print(f"  {'param':24s} {'truth':>10s} {'fit':>12s} {'err%':>8s}")
        # Position-based disambiguation: each film emits [thickness, then 4
        # Lorentz params]. Thickness marks the start of a new film; the
        # following Lorentz params all belong to that same film.
        # (Param names don't disambiguate the two films -- both use
        # "Lorentz_0" because each film has only one dispersion model.)
        film_idx = -1  # incremented when a thickness is seen
        n_films = len(TRUTH_LAYERS) - 2  # minus substrate & ambient
        for pinfo in result.param_info:
            name = pinfo["name"]
            fit_v = pinfo["value"]
            if name == "film_thick":
                film_idx += 1
                if film_idx >= n_films:
                    tag, truth_v = "film[?]", float("nan")
                else:
                    tag = TRUTH_LAYERS[1 + film_idx].get("tag", f"film[{film_idx}]")
                    truth_v = THICKNESS_TRUTH
                err = abs(fit_v - truth_v) / max(abs(truth_v), 1e-12) * 100
                print(f"  {tag}.thickness:        {truth_v:>10.4g}A {fit_v:>10.4f}A  {err:>7.2f}%")
            elif m := re.match(r"film_Lorentz_\d+_(Am|Br|En|Einf)", name):
                pname = m.group(1)
                if 0 <= film_idx < n_films:
                    tag = TRUTH_LAYERS[1 + film_idx].get("tag", f"film[{film_idx}]")
                    truth_v = TRUTH_LAYERS[1 + film_idx]["params"][pname]
                else:
                    tag, truth_v = "film[?]", float("nan")
                err = abs(fit_v - truth_v) / max(abs(truth_v), 1e-12) * 100
                print(f"  {tag}.{pname:<5s}:           {truth_v:>10.4g} {fit_v:>12.4g}  {err:>7.2f}%")
            else:
                print(f"  {name}: (unparsed)")

        # ---- Try DEFAULT settings to see the realistic fit cost
        print("\n[fit] === n_starts=5, max_nfev=300 (default GUI) ===")
        # rebuild fit stack with init (consume varying_params to reset any
        # mutating side effects)
        stack_f2 = _build_init()
        t0 = time.perf_counter()
        try:
            res2 = fit(stack_f2, wl, psi_m, delta_m, AOI,
                       n_starts=5, max_nfev=300)
            t_fit2 = time.perf_counter() - t0
            print(f"  time:    {t_fit2:.2f}s")
            print(f"  nfev:    {res2.nfev}")
            print(f"  status:  {res2.status}")
            print(f"  RMSE_p:  {res2.rmse_psi:.4e}")
            print(f"  RMSE_d:  {res2.rmse_delta:.4e}")
            print(f"  verdict: {res2.verdict}")
        except Exception as ex:
            print(f"  FAIL: {type(ex).__name__}: {ex}")

        return result, t_fit
    except Exception as ex:
        import traceback
        traceback.print_exc()
        return None, time.perf_counter() - t0


if __name__ == "__main__":
    main()