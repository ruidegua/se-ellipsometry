"""optics/se_forward -- forward Psi, Delta synthesis.

Phase 0 stub.

Provenance:
    generate(stack, aoi, wl_nm)        <- SE_DataGenerator_v0.9.py:1324-1408 (SEDataGenerator.generate + _plot driver)
    _can_use_fast_predict              <- SE_GUIFit_v0.9.8.py:1025-1054
    _predict_fast_bare_substrate       <- SE_GUIFit_v0.9.8.py:1055-1103
    ReflectModelSE wrapper             <- both (re-export)

Behavior:
    For "simple" stacks (bare substrate + analytic dispersion, no EMA, no CSV,
    no DB), use the vectorized bare-substrate Fresnel path -- ~250x faster than
    refellips' per-wavelength Python loop. Otherwise fall back to refellips.
"""

from __future__ import annotations


# TODO[Phase 3]: extract from SE_GUIFit_v0.9.8.py:1025-1054.
def _can_use_fast_predict(stack) -> bool:  # pragma: no cover - stub
    """Return True iff `stack` is bare-substrate + analytic dispersion.

    Allows CSV for ambient (air); forbids EMA, multi-layer, db material,
    csv substrate.
    """
    raise NotImplementedError


# TODO[Phase 3]: extract from SE_GUIFit_v0.9.8.py:1055-1103.
def _predict_fast_bare_substrate(stack, wavelength_nm, aoi_deg):  # pragma: no cover - stub
    """Vectorized 2-medium Fresnel for bare-substrate + analytic dispersion.

    Returns
    -------
    psi_pred, delta_pred : ndarray, ndarray
        Same shape as wavelength_nm.
    """
    raise NotImplementedError


# TODO[Phase 3]: wrap SE_DataGenerator_v0.9.py:1324-1408 as a public function.
def generate(stack, aoi, wl_nm):  # pragma: no cover - stub
    """Synthesize Psi, Delta spectra for a stack at one or more angles of incidence.

    Parameters
    ----------
    stack : Structure
    aoi : float | list[float]
        Angle(s) of incidence in degrees.
    wl_nm : tuple[float, float] | ndarray
        Wavelength range (nm) as (min, max) OR explicit array.

    Returns
    -------
    wavelength_nm : ndarray, shape (N,)
    psi : ndarray, shape (N, A)
    delta : ndarray, shape (N, A)
    """
    raise NotImplementedError


__all__ = ["generate"]
