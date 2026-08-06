"""fitting/optimizer -- multi-start least-squares fit of Psi, Delta.

Phase 0 stub.

Provenance:
    fit() and fit_de()              <- SE_GUIFit_v0.9.8.py:1113-1384
    multi_start_least_squares       <- (extract from fit)

Default `n_starts` is 5 (was 21 in legacy code; reduced in v0.9.7 -- bare-sub
Lorentz fits only need ~5 starts to escape local minima). `max_nfev` is 300.
"""

from __future__ import annotations

from dataclasses import dataclass  # noqa: F401  -- used by stubs below


# TODO[Phase 3]: lift from SE_GUIFit_v0.9.8.py:1113-1384.
def multi_start_least_squares(residual_fn, p0_list, bounds, max_nfev=300):  # pragma: no cover - stub
    """Run scipy.optimize.least_squares from each starting point, return best.

    Parameters
    ----------
    residual_fn : callable(p) -> ndarray
        Residual vector.
    p0_list : list[ndarray]
        Starting points.
    bounds : tuple[ndarray, ndarray]
        (lower, upper) per parameter.

    Returns
    -------
    scipy.optimize.OptimizeResult
        The best result (lowest cost).
    """
    raise NotImplementedError("Phase 3: extract from SE_GUIFit_v0.9.8.py")


# TODO[Phase 3]: wrap SE_GUIFit_v0.9.8.py:1113-1270.
def fit(  # pragma: no cover - stub
    wavelength_nm,
    psi_meas,
    delta_meas,
    stack,
    *,
    n_starts: int = 5,
    max_nfev: int = 300,
    fast: bool = True,
):
    """Fit Psi, Delta data to a stack.

    Parameters
    ----------
    wavelength_nm : ndarray, shape (N,)
    psi_meas, delta_meas : ndarray, shape (N,) or (N, A)
    stack : Structure
        Layers with vary=True parameters will be fit.
    n_starts : int
        Number of multi-start perturbations.
    max_nfev : int
    fast : bool
        If True and stack is bare-substrate + analytic dispersion, use the
        vectorized bare-sub Fresnel path (~250x faster).

    Returns
    -------
    FitResult
    """
    raise NotImplementedError


def fit_de(  # pragma: no cover - stub
    wavelength_nm,
    psi_meas,
    delta_meas,
    stack,
    *,
    maxiter: int = 200,
    popsize: int = 15,
):
    """Differential-evolution fallback for hard landscapes (global search)."""
    raise NotImplementedError("Phase 3: extract from SE_GUIFit_v0.9.8.py")


# TODO[Phase 4]: define the FitResult dataclass here too (currently in results.py).
# from .results import FitResult  # re-export


__all__ = ["fit", "fit_de", "multi_start_least_squares"]
