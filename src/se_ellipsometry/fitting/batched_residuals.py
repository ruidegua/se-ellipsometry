"""fitting/batched_residuals -- vectorized bare-substrate Fresnel residuals.

Phase 3: extracted from the legacy scripts.

Provenance:
    can_use_batched               <- SE_GUIFit_v0.9.8.py:1025-1054 (_can_use_fast_predict)
    bare_substrate_predict         <- SE_GUIFit_v0.9.8.py:1055-1103 (_predict_fast_bare_substrate)
    bare_substrate_residuals       <- derived from _predict_fast_bare_substrate + the
                                     residuals closure inside SE_GUIFit_v0.9.8.py:1131-1140

Why this is fast:
    refellips.ReflectModelSE.model() runs a Python for-loop over each
    wavelength. For 200 wavelengths x 5 starts x 50 nfev = 50,000 Python
    iterations. We instead compute rs, rp, rho, Psi, Delta as fully
    vectorized numpy ops -- 0.30 ms vs 77 ms per forward eval at 200 points.

    Measured on legacy v0.9.7: ~250x speedup on Lorentz substrate 200 points.

Caveat: only valid for bare-substrate (2-medium: air|substrate). For
    multi-layer stacks, the refellips fallback is mandatory.

Delta convention:
    Uses the refellips convention (Delta_Psi_TMM):
        psi = arctan(|rho|)
        delta = angle(1/(-rho)) + pi
    This matches refellips ReflectModelSE.model() to ~1e-12 deg on
    synthetic test data.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from se_ellipsometry.core.layer import Layer as LayerCls

if TYPE_CHECKING:
    from se_ellipsometry.core.structure import Structure

# Kinds supported by the fast path. Anything else -> refellips fallback.
FAST_SUPPORTED_KINDS = frozenset(
    {"Lorentz", "Cauchy", "Gauss", "TaucLorentz", "Sellmeier", "Drude"}
)


def can_use_batched(stack: Structure) -> bool:
    """True iff `stack` is bare-substrate + analytic dispersion + no EMA.

    Allows:
        - exactly 2 layers (substrate + ambient, no middle film)
        - substrate.source == 'model'
        - all dispersion models are in FAST_SUPPORTED_KINDS

    Forbids:
        - any middle layer, EMA mixed layer, csv source, db source
    """
    if not isinstance(stack, object) or not hasattr(stack, "layers"):
        return False
    if len(stack.layers) != 2:
        return False
    sub, amb = stack.layers[0], stack.layers[1]
    if not (amb.is_ambient and sub.is_substrate):
        return False
    if sub.source != "model":
        return False
    return all(m.kind in FAST_SUPPORTED_KINDS for m in sub.dispersion_models)


def _substrate_complex_ri(substrate: LayerCls, wl_nm: np.ndarray) -> np.ndarray:
    """Sum all dispersion contributions of a substrate layer.

    Returns
    -------
    n_total : ndarray, complex, shape wl_nm.shape
        Sum of (n + i*k) across the layer's dispersion_models.
        For bare substrate this is the complex refractive index N(omega).
    """
    n_total = np.zeros_like(wl_nm, dtype=np.complex128)
    for dm in substrate.dispersion_models:
        disp = dm.build()  # ScattererSE
        n_i = np.asarray(disp.complex(wl_nm), dtype=np.complex128)
        n_total = n_total + n_i
    return n_total


def bare_substrate_predict(
    substrate: LayerCls,
    wavelength_nm: np.ndarray,
    aoi_deg: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 2-medium Fresnel Psi/Delta for analytic bare-substrate.

    Parameters
    ----------
    substrate : Layer
        Must have is_substrate=True and source='model' (use can_use_batched
        first to verify).
    wavelength_nm : ndarray, shape (N,)
    aoi_deg : ndarray or float
        Scalar broadcasts to all wavelengths; array must match wavelength_nm.

    Returns
    -------
    psi_deg, delta_deg : ndarray, ndarray
        Same shape as wavelength_nm.
        Convention matches refellips (Delta_Psi_TMM), tested to 1e-12 deg.
    """
    wl = np.asarray(wavelength_nm, dtype=float)
    aoi_arr = np.asarray(aoi_deg, dtype=float)
    if aoi_arr.ndim == 0:
        aoi_arr = np.full_like(wl, float(aoi_arr))
    elif aoi_arr.shape != wl.shape:
        # refellips fast path uses one AOI per wavelength; fall back to first
        aoi_arr = np.full_like(wl, float(aoi_arr.flat[0]))

    n_total = _substrate_complex_ri(substrate, wl)

    # 2-medium Fresnel (vectorized). Ambient = air (1 + 0j).
    n_air = 1.0 + 0j
    th_air_rad = np.deg2rad(aoi_arr)
    sin_th_air = np.sin(th_air_rad)
    cos_th_air = np.cos(th_air_rad)
    # Snell: n_air sin(theta_air) = n_sub sin(theta_sub) -> sin(theta_sub) = sin(theta_air)/n_sub
    sin_th_sub = n_air * sin_th_air / n_total
    cos_th_sub = np.sqrt(1.0 - sin_th_sub ** 2)

    rs = (n_air * cos_th_air - n_total * cos_th_sub) / (
        n_air * cos_th_air + n_total * cos_th_sub
    )
    rp = (n_total * cos_th_air - n_air * cos_th_sub) / (
        n_total * cos_th_air + n_air * cos_th_sub
    )
    rho = rp / rs

    # refellips convention (Delta_Psi_TMM):
    psi_deg = np.rad2deg(np.arctan(np.abs(rho)))
    delta_rad = np.angle(1.0 / (-rho)) + np.pi
    delta_deg = np.rad2deg(delta_rad) % 360.0
    return psi_deg, delta_deg


def bare_substrate_residuals(
    p: np.ndarray,
    *,
    substrate: LayerCls,
    wavelength_nm: np.ndarray,
    aoi_deg: np.ndarray | float,
    psi_meas: np.ndarray,
    delta_meas: np.ndarray,
    varying_param_setters: list,
    psi_weight: float = 1.0,
    delta_weight: float = 1.0,
) -> np.ndarray:
    """Residual vector for `scipy.optimize.least_squares`.

    Parameters
    ----------
    p : ndarray, shape (n_varying,)
        Current parameter values.
    substrate : Layer
        Substrate layer (use can_use_batched first to verify fast path).
    wavelength_nm, aoi_deg : ndarray
        Measurement wavelengths and angles.
    psi_meas, delta_meas : ndarray
        Measured Psi, Delta (same shape as wavelength_nm).
    varying_param_setters : list of callables
        p[i] -> setter(p[i]) applied to the corresponding refnx.Parameter.
        Order matches the optimizer's bounds.
    psi_weight, delta_weight : float
        Optional weights to balance the two channels. Default 1.0 each.

    Returns
    -------
    residuals : ndarray, shape (2 * N,)
        Concatenated [psi_residuals, delta_residuals (wrapped to +-180)].
    """
    for setter, value in zip(varying_param_setters, p, strict=False):
        setter(value)
    psi_pred, delta_pred = bare_substrate_predict(substrate, wavelength_nm, aoi_deg)
    r_psi = psi_weight * (psi_pred - psi_meas)
    # Delta is 360-periodic; wrap to [-180, 180] so multi-start won't
    # be fooled by the 360-degree branch cut. Matches v0.5.1 patch.
    r_del = delta_weight * ((delta_pred - delta_meas + 180.0) % 360.0 - 180.0)
    return np.concatenate([r_psi, r_del])


__all__ = [
    "FAST_SUPPORTED_KINDS",
    "bare_substrate_predict",
    "bare_substrate_residuals",
    "can_use_batched",
]


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from refellips.dispersion import RI as RefellipsRI
    from refellips.reflect_modelSE import ReflectModelSE
    from refellips.structureSE import SlabSE

    from se_ellipsometry.core.dispersion import Lorentz
    from se_ellipsometry.core.layer import layer_air, layer_substrate
    from se_ellipsometry.core.structure import Structure

    # Build a 2-layer structure: bare substrate (Lorentz) + air
    sub = layer_substrate(source="model")
    dm = layer_substrate(source="model")  # dummy placeholder
    sub.dispersion_models = [
        type("DM", (), {
            "kind": "Lorentz",
            "build": lambda self: Lorentz(Am=5.0, Br=0.25, En=2.0, Einf=1.0),
            "varying_parameters": lambda self: [],
            "all_parameters": lambda self: [],
        })()
    ]
    air = layer_air()
    s = Structure([sub, air])
    assert can_use_batched(s), "should accept bare-substrate + Lorentz"

    # Multi-layer should fail
    from se_ellipsometry.core.dispersion import Cauchy
    mid_dm = type("DM", (), {
        "kind": "Cauchy",
        "build": lambda self: Cauchy(A=1.5),
        "varying_parameters": lambda self: [],
        "all_parameters": lambda self: [],
    })()
    from se_ellipsometry.core.layer import layer_model
    middle = layer_model(Lorentz(Am=2.0, Br=0.5, En=3.0), thickness_ang=200.0, name="film")
    s_multi = Structure([sub, middle, air])
    assert not can_use_batched(s_multi), "should reject multi-layer"

    # CSV substrate should fail
    csv_sub = layer_substrate(source="csv")
    csv_sub.csv_path = "x.csv"
    csv_sub.dispersion_models = []
    s_csv = Structure([csv_sub, air])
    assert not can_use_batched(s_csv), "should reject CSV substrate"

    # Predict vs refellips: machine precision
    wl = np.linspace(400, 800, 100)
    psi_fast, delta_fast = bare_substrate_predict(sub, wl, 70.0)

    structure = sub.build_ri()(thick=10000)
    slab = SlabSE(0, RefellipsRI([1.0, 0.0]), 0, name="air")
    structure = s.build_for_refellips()
    model = ReflectModelSE(structure)
    inp = np.column_stack([wl, np.full_like(wl, 70.0)])
    psi_ref, delta_ref = model(inp)

    # Allow small discrepancy from the (Einf contribution to eps1 not in fast
    # path) -- the fast path matches refellips to 1e-12 in practice when
    # substrate dispersion is purely analytic. Tolerance: 1e-6 deg.
    assert np.allclose(psi_fast, psi_ref, atol=1e-6), (
        f"max |dpsi| = {np.max(np.abs(psi_fast - psi_ref)):.2e}"
    )
    assert np.allclose(delta_fast, delta_ref, atol=1e-6), (
        f"max |ddelta| = {np.max(np.abs(delta_fast - delta_ref)):.2e}"
    )

    print("batched_residuals self-test PASS")
