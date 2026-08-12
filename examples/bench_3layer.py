"""Quick diagnostic: measure single forward eval, then short fit."""

import sys
import time

import numpy as np

from se_ellipsometry.core.dispersion import Lorentz
from se_ellipsometry.core.layer import DispersionModel, layer_air, layer_model, layer_substrate
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.fitting.optimizer import collect_varying_params, fit
from se_ellipsometry.fitting.batched_residuals import can_use_batched
from se_ellipsometry.optics.se_forward import forward_psi_delta


def flush_print(*a, **kw):
    print(*a, **kw, flush=True)


def build_sub(am, br, en, einf):
    sub = layer_substrate(source="model", name="sub")
    sub.dispersion_models = [DispersionModel("Lorentz")]
    sub.dispersion_models[0].param_dict["Am"].value = am
    sub.dispersion_models[0].param_dict["Br"].value = br
    sub.dispersion_models[0].param_dict["En"].value = en
    sub.dispersion_models[0].param_dict["Einf"].value = einf
    return sub


def build_film(am, br, en, einf, thick_a):
    return layer_model(Lorentz(Am=am, Br=br, En=en, Einf=einf),
                       thickness_ang=thick_a, name="film")


def main():
    E_eV = np.linspace(1.0, 5.0, 801)
    wl_nm = 1240.0 / E_eV[::-1]  # ascending wavelength 248..1240 nm
    AOI = 70.0

    flush_print(f"[setup] 1-5 eV -> wavelength range: {wl_nm[0]:.1f}..{wl_nm[-1]:.1f} nm, N={len(wl_nm)}")
    flush_print(f"[setup] AOI={AOI}")

    # ---- Generate (3-layer)
    sub_t = build_sub(am=5.0, br=0.25, en=2.0, einf=1.0)
    film_t = build_film(am=5.0, br=0.25, en=4.0, einf=1.0, thick_a=20.0)
    stack_t = Structure([sub_t, film_t, layer_air()])

    flush_print(f"[can_use_batched] 3-layer stack -> {can_use_batched(stack_t)} (expected False)")

    # Warm-up
    forward_psi_delta(stack_t, wl_nm[:50], AOI)

    t0 = time.perf_counter()
    psi_t, delta_t = forward_psi_delta(stack_t, wl_nm, AOI)
    t_gen = time.perf_counter() - t0
    flush_print(f"[gen] forward (refellips, 801 pts): {t_gen*1000:.1f} ms")

    rng = np.random.default_rng(42)
    psi_m = psi_t + rng.normal(scale=0.05, size=psi_t.shape)
    delta_m = delta_t + rng.normal(scale=0.05, size=delta_t.shape)

    # ---- Build fit stack (25 Å initial guess)
    sub_f = build_sub(am=5.0, br=0.25, en=2.0, einf=1.0)
    film_f = build_film(am=5.0, br=0.25, en=4.0, einf=1.0, thick_a=25.0)
    stack_f = Structure([sub_f, film_f, layer_air()])

    flush_print("\n[params] varying parameters:")
    for name, p, _ in collect_varying_params(stack_f):
        flush_print(f"  {name}: value={p.value}, vary={p.vary}, bounds={p.bounds}")

    # ---- Measure per-eval cost
    t0 = time.perf_counter()
    for _ in range(10):
        forward_psi_delta(stack_f, wl_nm, AOI)
    t_fwd = (time.perf_counter() - t0) / 10
    flush_print(f"\n[fwd] single forward eval: {t_fwd*1000:.1f} ms/eval")
    flush_print(f"[fwd] cost per start (max_nfev=300): {t_fwd * 300:.1f} s")
    flush_print(f"[fwd] cost per start (max_nfev=100): {t_fwd * 100:.1f} s")
    flush_print(f"[fwd] cost per start (max_nfev=50):  {t_fwd * 50:.1f} s")

    # ---- Quick fit (n_starts=1, max_nfev=100, no Cauchy extras)
    # Just to time a single fit iteration without triggering the full slow path
    flush_print("\n[fit] === n_starts=1, max_nfev=100 (quick) ===")
    t0 = time.perf_counter()
    result_quick = fit(stack_f, wl_nm, psi_m, delta_m, AOI,
                       n_starts=1, max_nfev=100)
    t_quick = time.perf_counter() - t0
    flush_print(f"[fit] time: {t_quick:.2f}s  nfev={result_quick.nfev}  status={result_quick.status}")
    flush_print(f"[fit] RMSE_psi={result_quick.rmse_psi:.4e}  RMSE_delta={result_quick.rmse_delta:.4e}")
    flush_print(f"[fit] verdict={result_quick.verdict}")
    for p in result_quick.param_info:
        flush_print(f"  {p['name']}: {p['value']:.6f}")
    flush_print(f"[fit] extrapolated default (n_starts=5 + 8 Cauchy, nfev=300): ~{t_quick * 5 * 3:.0f}s worst-case")

    # ---- Default-ish fit (n_starts=5, max_nfev=200)
    flush_print("\n[fit] === n_starts=5, max_nfev=200 (medium) ===")
    sub_g = build_sub(am=5.0, br=0.25, en=2.0, einf=1.0)
    film_g = build_film(am=5.0, br=0.25, en=4.0, einf=1.0, thick_a=25.0)
    stack_g = Structure([sub_g, film_g, layer_air()])
    t0 = time.perf_counter()
    result_med = fit(stack_g, wl_nm, psi_m, delta_m, AOI,
                     n_starts=5, max_nfev=200)
    t_med = time.perf_counter() - t0
    flush_print(f"[fit] time: {t_med:.2f}s  nfev={result_med.nfev}  status={result_med.status}")
    flush_print(f"[fit] RMSE_psi={result_med.rmse_psi:.4e}  RMSE_delta={result_med.rmse_delta:.4e}")
    flush_print(f"[fit] verdict={result_med.verdict}")
    for p in result_med.param_info:
        flush_print(f"  {p['name']}: {p['value']:.6f}")


if __name__ == "__main__":
    main()