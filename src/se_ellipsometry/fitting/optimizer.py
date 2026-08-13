"""fitting/optimizer -- multi-start least-squares fit of Psi/Delta.

Phase 3: extracted from the legacy scripts.

Provenance:
    multi_start_least_squares   <- SE_GUIFit_v0.9.8.py:1143-1158 (linear sweep +
                                 Cauchy-aware thickness starts)
    fit()                        <- SE_GUIFit_v0.9.8.py:1113-1270 (multi-start +
                                 Delta wrap + 1-sigma + per-component RMSE)
    fit_de()                     <- SE_GUIFit_v0.9.8.py:1271-1384 (DE global search)

Default `n_starts=5` (was 21 in legacy code; reduced in v0.9.7 -- bare-sub
Lorentz fits only need ~5 starts to escape local minima). `max_nfev=300`.

The fast batched residual path (fitting.batched_residuals) is used
automatically when the stack is bare-substrate + analytic dispersion.
For multi-layer / EMA / CSV / DB, the refellips fallback is mandatory.

Delta convention: residuals wrap Delta to [-180, 180] (matches v0.5.1
patch -- multi-start would be fooled by the 360-degree branch cut
otherwise).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.optimize import differential_evolution, least_squares

from se_ellipsometry.core.structure import Structure
from se_ellipsometry.fitting.batched_residuals import (
    bare_film_db_residuals,
    bare_film_residuals,
    bare_film_stack_residuals,
    bare_substrate_residuals,
    can_use_batched,
    can_use_batched_db_film,
    can_use_batched_film,
    can_use_batched_stack,
)
from se_ellipsometry.fitting.results import (
    FitResult,
    _compute_param_std,
)
from se_ellipsometry.optics.se_forward import forward_psi_delta

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _b_lo(p) -> float:
    b = p.bounds
    return b.lb if hasattr(b, "lb") else b[0]


def _b_hi(p) -> float:
    b = p.bounds
    return b.ub if hasattr(b, "ub") else b[1]


# Kinds whose (d, A, B / d, Am, Br, En, ...) landscape has the classical
# Cauchy-Si interference degeneracy, so multi-start needs the explicit
# 8-multiplier thickness sweep to escape it. Absorbing / band-edge models
# (Lorentz, Drude, TaucLorentz, Gauss) don't share this degeneracy and
# get the extras skipped to avoid ~2.6x wasted starts.
_CAUCHY_LIKE_KINDS = frozenset({"Cauchy", "Sellmeier"})


def _needs_thickness_extras(structure: Structure) -> bool:
    """True iff any model layer uses Cauchy / Sellmeier (or family).

    The 8-multiplier thickness-sweep extras only pay off on stacks where
    a near-constant-index model (Cauchy / Sellmeier) creates the
    (d, A, B) interference degeneracy against the substrate. Lorentz /
    Drude / TaucLorentz / Gauss absorb or band-edge their way out of the
    degeneracy, so the extras become wasted compute there.

    Only ``source == "model"`` layers contribute -- csv / db / mixed
    sources don't have a `dispersion_models` list to inspect (mixed
    layers wrap their own EMA stack).
    """
    return any(
        dm.kind in _CAUCHY_LIKE_KINDS
        for layer in structure.layers
        if getattr(layer, "source", None) == "model"
        for dm in (getattr(layer, "dispersion_models", None) or [])
    )


def collect_varying_params(
    structure: Structure,
) -> list[tuple[str, Any, callable]]:
    """Collect (name, refnx.Parameter, setter) tuples from a Structure.

    Only parameters with `vary=True` are included. Setter is a closure
    capturing the specific Parameter object so the optimizer can mutate it.

    Provenance: SE_GUIFit_v0.9.8.py:1105-1112 (all_varying_params).
    """
    out: list[tuple[str, Any, callable]] = []
    for layer in structure.layers:
        if layer.thickness_param is not None and layer.thickness_param.vary:
            tp = layer.thickness_param
            out.append(
                (
                    f"{layer.name}_thick",
                    tp,
                    (lambda v, _tp=tp: _tp.__setattr__("value", v)),
                )
            )
        if layer.source in ("model", "csv_osi"):
            if layer.source == "csv_osi":
                # Ensure the oscillator-parameter CSV has been loaded into
                # dispersion_models so the fitter sees the same Parameter
                # objects that build_ri() uses.
                layer._ensure_osi_models()
            for dm_idx, dm in enumerate(layer.dispersion_models):
                for pname, p in dm.param_dict.items():
                    if not p.vary:
                        continue
                    out.append(
                        (
                            f"{layer.name}_{dm.kind}_{dm_idx}_{pname}",
                            p,
                            (
                                lambda v, _dm=dm, _pname=pname: _dm.param_dict[_pname].__setattr__(
                                    "value", v
                                )
                            ),
                        )
                    )
    return out


def _build_residual_fn(
    structure: Structure,
    wavelength_nm: np.ndarray,
    aoi_deg: np.ndarray | float,
    psi_meas: np.ndarray,
    delta_meas: np.ndarray,
    var_info: list[tuple[str, Any, callable]],
):
    """Build a residual function suitable for scipy.optimize.least_squares.

    Priority:
        1. ``can_use_batched(stack)`` -> bare-substrate 2-medium vectorized
        2. ``can_use_batched_film(stack)`` -> air|film|substrate 3-medium
           vectorized (model substrate)
        3. ``can_use_batched_db_film(stack)`` -> air|film|db-substrate
           vectorized (db substrate, refractiveindex.info lookup cached
           on the layer after the first call)
        4. refellips fallback (Python for-loop over wavelengths)

    All three fast paths are fully vectorized across wavelengths and are
    ~50-300x faster than refellips per forward eval.
    """
    setters = [s for _, _, s in var_info]

    if can_use_batched(structure):
        substrate = structure.layers[0]

        def residuals_fast(x):
            return bare_substrate_residuals(
                x,
                substrate=substrate,
                wavelength_nm=wavelength_nm,
                aoi_deg=aoi_deg,
                psi_meas=psi_meas,
                delta_meas=delta_meas,
                varying_param_setters=setters,
            )

        return residuals_fast

    if can_use_batched_film(structure):
        substrate = structure.layers[0]
        film = structure.layers[1]

        def residuals_film(x):
            return bare_film_residuals(
                x,
                film=film,
                substrate=substrate,
                wavelength_nm=wavelength_nm,
                aoi_deg=aoi_deg,
                psi_meas=psi_meas,
                delta_meas=delta_meas,
                varying_param_setters=setters,
            )

        return residuals_film

    if can_use_batched_db_film(structure):
        substrate = structure.layers[0]
        film = structure.layers[1]

        def residuals_db_film(x):
            return bare_film_db_residuals(
                x,
                film=film,
                substrate=substrate,
                wavelength_nm=wavelength_nm,
                aoi_deg=aoi_deg,
                psi_meas=psi_meas,
                delta_meas=delta_meas,
                varying_param_setters=setters,
            )

        return residuals_db_film

    if can_use_batched_stack(structure):
        substrate = structure.layers[0]
        films = structure.layers[1:-1]

        def residuals_stack(x):
            return bare_film_stack_residuals(
                x,
                films=films,
                substrate=substrate,
                wavelength_nm=wavelength_nm,
                aoi_deg=aoi_deg,
                psi_meas=psi_meas,
                delta_meas=delta_meas,
                varying_param_setters=setters,
            )

        return residuals_stack

    # Fallback: refellips Python for-loop (slow but works for any stack)
    def residuals_slow(x):
        for (_, _, setter), v in zip(var_info, x, strict=False):
            setter(v)
        psi_pred, delta_pred = forward_psi_delta(structure, wavelength_nm, aoi_deg)
        r_psi = psi_pred - psi_meas
        r_del = (delta_pred - delta_meas + 180.0) % 360.0 - 180.0
        return np.concatenate([r_psi, r_del])

    return residuals_slow


def multi_start_least_squares(
    residual_fn: callable,
    x0: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    n_starts: int = 5,
    max_nfev: int = 300,
    extra_starts: list[np.ndarray] | None = None,
    xtol: float = 1e-10,
    ftol: float = 1e-10,
) -> tuple[Any, np.ndarray, np.ndarray, float]:
    """Run scipy.optimize.least_squares from multiple starting points.

    Returns
    -------
    best_result : scipy.optimize.OptimizeResult
        Best (lowest-cost) result across all starts.
    x0_starts : ndarray, shape (n_starts + n_extra, n_params)
        Starting points used.
    costs : ndarray, shape (n_starts + n_extra,)
        Final cost for each start.
    total_time : float
        Wall-clock seconds.
    """
    lb, ub = bounds
    n_starts = max(1, int(n_starts))
    rel = np.linspace(0.02, 0.98, n_starts).reshape(-1, 1)
    x0_starts = lb + rel * (ub - lb)
    # Put current best guess in the middle.
    mid_idx = min(n_starts // 2, len(x0_starts) - 1)
    x0_starts[mid_idx] = np.clip(x0, lb + 1e-9, ub - 1e-9)
    if extra_starts:
        for xs in extra_starts:
            xs_clip = np.clip(np.asarray(xs, dtype=float), lb + 1e-9, ub - 1e-9)
            x0_starts = np.vstack([x0_starts, xs_clip.reshape(1, -1)])

    best_result = None
    best_cost = np.inf
    costs = []
    t0 = time.perf_counter()
    for x0_try in x0_starts:
        try:
            r = least_squares(
                residual_fn,
                x0=x0_try,
                bounds=(lb, ub),
                method="trf",
                xtol=xtol,
                ftol=ftol,
                max_nfev=max_nfev,
            )
            costs.append(float(r.cost))
            if r.cost < best_cost:
                best_cost = r.cost
                best_result = r
        except Exception:
            costs.append(np.inf)
    return best_result, x0_starts, np.array(costs), time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Public fit functions
# ---------------------------------------------------------------------------


def fit(
    structure: Structure,
    wavelength_nm: np.ndarray,
    psi_meas: np.ndarray,
    delta_meas: np.ndarray,
    aoi_deg: np.ndarray | float = 70.0,
    *,
    n_starts: int = 5,
    max_nfev: int = 300,
    fast: bool = True,
    aoi: np.ndarray | float | None = None,
) -> FitResult:
    """Fit Psi/Delta data to a stack.

    Parameters
    ----------
    structure : Structure
        Multi-layer stack. Layers with vary=True parameters contribute to fit.
    wavelength_nm : ndarray, shape (N,)
    psi_meas, delta_meas : ndarray, shape (N,)
    aoi_deg : ndarray or float
        Angle of incidence. May also be passed as `aoi=` keyword.
    n_starts, max_nfev, fast : see module docstring.

    Returns
    -------
    FitResult
        Structured result (see fitting.results.FitResult).
    """
    var_info = collect_varying_params(structure)
    if not var_info:
        raise ValueError("No varying parameters in the structure")

    # Allow `aoi=` keyword as an alias for `aoi_deg=`
    if aoi is not None:
        aoi_deg = aoi

    # Initial guess from current Parameter values
    x0 = np.array([p.value for _, p, _ in var_info], dtype=float)
    lb = np.array([_b_lo(p) for _, p, _ in var_info], dtype=float)
    ub = np.array([_b_hi(p) for _, p, _ in var_info], dtype=float)

    fast and can_use_batched(structure)
    residual_fn = _build_residual_fn(
        structure, wavelength_nm, aoi_deg, psi_meas, delta_meas, var_info
    )

    # Cauchy-aware thickness starts (log-spaced multiples around current
    # value). v0.7/v0.8/v0.9.7 patch for Cauchy-Si interference degeneracy.
    # Only relevant when at least one layer uses a model with the Cauchy /
    # Sellmeier-style (n + k ≈ 0) near-constant dispersion family — those
    # are the only models where (d, A, B) live in a degenerate interference
    # basin and need an explicit thickness sweep. For Lorentz / Drude /
    # TaucLorentz / Gauss models, the absorption / band-edge breaks the
    # degeneracy, so the extras are pure wasted compute.
    needs_thickness_extras = _needs_thickness_extras(structure)
    extra_starts: list[np.ndarray] = []
    if needs_thickness_extras:
        for vi, (name, p, _) in enumerate(var_info):
            if "thick" in name.lower() and p.value > 0:
                for mult in (0.2, 0.5, 0.7, 1.0, 1.3, 1.7, 2.5, 5.0):
                    x_new = x0.copy()
                    x_new[vi] = mult * p.value
                    extra_starts.append(x_new)

    best_result, _x0_starts, _costs, _elapsed = multi_start_least_squares(
        residual_fn, x0, (lb, ub), n_starts=n_starts, max_nfev=max_nfev,
        extra_starts=extra_starts,
    )
    if best_result is None:
        raise RuntimeError("All multi-starts failed to converge")

    # Write best values back into the parameters
    for (_, _, setter), v in zip(var_info, best_result.x, strict=False):
        setter(v)

    # Re-evaluate for per-component RMSE (Delta wrap)
    psi_b, delta_b = forward_psi_delta(structure, wavelength_nm, aoi_deg)
    r_psi = psi_b - psi_meas
    r_del = (delta_b - delta_meas + 180.0) % 360.0 - 180.0
    rmse_psi = float(np.sqrt(np.mean(r_psi ** 2)))
    rmse_delta = float(np.sqrt(np.mean(r_del ** 2)))

    n_data = 2 * len(wavelength_nm)
    n_vary = len(var_info)
    dof = n_data - n_vary
    sse = float(np.sum(best_result.fun ** 2))
    chi2_red = sse / max(dof, 1)
    param_err = _compute_param_std(best_result)

    return FitResult(
        best_result=best_result,
        param_info=[
            {"name": name, "param": p, "value": float(v)}
            for (name, p, _), v in zip(var_info, best_result.x, strict=False)
        ],
        param_err=list(param_err) if param_err is not None else [],
        rmse_psi=rmse_psi,
        rmse_delta=rmse_delta,
        n_data=n_data,
        n_vary=n_vary,
        dof=dof,
        nfev=int(best_result.nfev),
        status=int(best_result.status),
        message=str(getattr(best_result, "message", "")),
        chi2_red=chi2_red,
        layer_groups=[],
        verdict="GOOD" if max(rmse_psi, rmse_delta) < 0.5 else
                 "OK" if max(rmse_psi, rmse_delta) < 5.0 else "WARN",
    )


def fit_de(
    structure: Structure,
    wavelength_nm: np.ndarray,
    psi_meas: np.ndarray,
    delta_meas: np.ndarray,
    aoi_deg: np.ndarray | float = 70.0,
    *,
    maxiter: int = 200,
    popsize: int = 15,
    seed: int = 42,
    aoi: np.ndarray | float | None = None,
) -> FitResult:
    """Differential evolution global search (fallback for hard landscapes)."""
    var_info = collect_varying_params(structure)
    if not var_info:
        raise ValueError("No varying parameters in the structure")

    # Allow `aoi=` keyword as an alias for `aoi_deg=`
    if aoi is not None:
        aoi_deg = aoi

    lb = np.array([_b_lo(p) for _, p, _ in var_info], dtype=float)
    ub = np.array([_b_hi(p) for _, p, _ in var_info], dtype=float)
    bounds = list(zip(lb, ub, strict=False))

    def objective(x):
        for (_, _, setter), v in zip(var_info, x, strict=False):
            setter(v)
        psi_pred, delta_pred = forward_psi_delta(structure, wavelength_nm, aoi_deg)
        r_psi = psi_pred - psi_meas
        r_del = (delta_pred - delta_meas + 180.0) % 360.0 - 180.0
        r = np.concatenate([r_psi, r_del])
        return float(np.sum(r ** 2))

    result = differential_evolution(
        objective,
        bounds=bounds,
        strategy="best1bin",
        maxiter=maxiter,
        tol=1e-4,
        popsize=popsize,
        mutation=(0.5, 1.0),
        recombination=0.7,
        seed=seed,
        polish=True,
        workers=1,
        updating="deferred",
    )

    for (_, _, setter), v in zip(var_info, result.x, strict=False):
        setter(v)

    psi_b, delta_b = forward_psi_delta(structure, wavelength_nm, aoi_deg)
    r_psi = psi_b - psi_meas
    r_del = (delta_b - delta_meas + 180.0) % 360.0 - 180.0
    rmse_psi = float(np.sqrt(np.mean(r_psi ** 2)))
    rmse_delta = float(np.sqrt(np.mean(r_del ** 2)))

    n_data = 2 * len(wavelength_nm)
    n_vary = len(var_info)
    dof = n_data - n_vary
    sse = float(result.fun)
    chi2_red = sse / max(dof, 1)

    return FitResult(
        best_result=result,
        param_info=[
            {"name": name, "param": p, "value": float(v)}
            for (name, p, _), v in zip(var_info, result.x, strict=False)
        ],
        param_err=[],
        rmse_psi=rmse_psi,
        rmse_delta=rmse_delta,
        n_data=n_data,
        n_vary=n_vary,
        dof=dof,
        nfev=int(getattr(result, "nfev", 0)),
        status=0,
        message=str(getattr(result, "message", "")),
        chi2_red=chi2_red,
        layer_groups=[],
        verdict="GOOD" if max(rmse_psi, rmse_delta) < 0.5 else
                 "OK" if max(rmse_psi, rmse_delta) < 5.0 else "WARN",
    )


__all__ = [
    "collect_varying_params",
    "fit",
    "fit_de",
    "multi_start_least_squares",
]


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from se_ellipsometry.core.layer import DispersionModel, layer_air, layer_substrate
    from se_ellipsometry.optics.se_forward import generate

    # Generate synthetic data with KNOWN parameters
    Am_true, Br_true, En_true, Einf_true = 8.0, 0.4, 2.5, 1.5
    sub_true = layer_substrate(source="model")
    dm_true = DispersionModel("Lorentz")
    dm_true.param_dict["Am"].value = Am_true
    dm_true.param_dict["Br"].value = Br_true
    dm_true.param_dict["En"].value = En_true
    dm_true.param_dict["Einf"].value = Einf_true
    sub_true.dispersion_models = [dm_true]
    s_true = Structure([sub_true, layer_air()])

    wl, psi, delta = generate(s_true, 70.0, (400, 800))
    rng = np.random.default_rng(42)
    psi_meas = psi + rng.normal(scale=0.01, size=psi.shape)
    delta_meas = delta + rng.normal(scale=0.01, size=delta.shape)

    # Build a fit stack with INITIAL GUESS slightly off from truth
    sub_fit = layer_substrate(source="model")
    dm_fit = DispersionModel("Lorentz")
    dm_fit.param_dict["Am"].value = 4.0
    dm_fit.param_dict["Br"].value = 0.2
    dm_fit.param_dict["En"].value = 2.0
    dm_fit.param_dict["Einf"].value = 1.0
    sub_fit.dispersion_models = [dm_fit]
    s_fit = Structure([sub_fit, layer_air()])

    result = fit(s_fit, wl, psi_meas, delta_meas, n_starts=3, max_nfev=200)
    print(f"RMSE Psi:   {result.rmse_psi:.4e}")
    print(f"RMSE Delta: {result.rmse_delta:.4e}")
    print(f"chi2_red:   {result.chi2_red:.4e}")
    print(f"verdict:    {result.verdict}")
    print(f"param names: {[p['name'] for p in result.param_info]}")
    print(f"param values: {[p['value'] for p in result.param_info]}")
    vals = {p["name"].split("_")[-1]: p["value"] for p in result.param_info}
    assert abs(vals["Am"] - Am_true) / Am_true < 0.10
    assert abs(vals["Br"] - Br_true) / Br_true < 0.10
    assert abs(vals["En"] - En_true) / En_true < 0.05
    print("optimizer self-test PASS")
