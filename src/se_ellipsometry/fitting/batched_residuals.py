"""fitting/batched_residuals -- vectorized bare-substrate Fresnel residuals.

Phase 0 stub. This is the ~250x speedup piece (added in v0.9.7).

Provenance:
    _can_use_batched               <- SE_GUIFit_v0.9.8.py:1025-1054
    bare_substrate_predict         <- SE_GUIFit_v0.9.8.py:1055-1103
    Per-dispersion analytic eps(omega) <- same (vectorized via numpy)

Why this is fast:
    refellips.ReflectModelSE.model() runs a Python for-loop over each
    wavelength. For 200 wavelengths x 5 starts x 50 nfev, that's 50,000
    Python iterations. We instead compute rs, rp, rho, Psi, Delta as fully
    vectorized numpy ops -- 0.30 ms vs 77 ms per forward eval at 200 points.

Caveat: only valid for bare-substrate (2-medium). For multi-layer stacks,
    the refellips fallback is mandatory.
"""

from __future__ import annotations


# TODO[Phase 3]: extract from SE_GUIFit_v0.9.8.py:1025-1054.
def can_use_batched(stack) -> bool:  # pragma: no cover - stub
    """True iff `stack` is bare-substrate + analytic dispersion + no EMA."""
    raise NotImplementedError("Phase 3: extract from SE_GUIFit_v0.9.8.py")


# TODO[Phase 3]: extract from SE_GUIFit_v0.9.8.py:1055-1103.
def bare_substrate_predict(stack, wavelength_nm, aoi_deg):  # pragma: no cover - stub
    """Vectorized 2-medium Fresnel Psi, Delta.

    Returns
    -------
    psi_pred, delta_pred : ndarray, ndarray
        Same shape as wavelength_nm.
    """
    raise NotImplementedError


# TODO[Phase 3]: implement as r = (psi_pred - psi_meas, delta_pred - delta_meas),
#   with delta residual wrapped to [-180, 180] (matches the v0.5.1 patch -- see
#   changelogs/SE_GUIFit_v0.5.1.md for why).
def bare_substrate_residuals(p, stack, wavelength_nm, aoi_deg, psi_meas, delta_meas):  # pragma: no cover - stub
    """Residual vector for scipy.optimize.least_squares."""
    raise NotImplementedError


__all__ = ["bare_substrate_predict", "bare_substrate_residuals", "can_use_batched"]
