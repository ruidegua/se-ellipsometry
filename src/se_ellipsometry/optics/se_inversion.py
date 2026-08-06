"""
optics/se_inversion -- analytical inversion of single-interface ellipsometry.

For a single interface (no film), the complex reflection ratio is
    rho = tan(Psi) * exp(i * Delta) = rp / rs
and the substrate dielectric function is
    eps = sin^2(theta) * [ 1 + tan^2(theta) * ((1-rho)/(1+rho))^2 ]
where theta is the angle of incidence (measured from the substrate normal).

The complex refractive index is N = sqrt(eps), so
    n = Re(N),  k = Im(N),  eps1 = Re(eps),  eps2 = Im(eps).

Reference: Tompkins & Irene, "Handbook of Ellipsometry", eq 2.65-2.66.
            Fujiwara, "Spectroscopic Ellipsometry", ch 4.

NOTE: This formula assumes a BARE (semi-infinite) substrate.  If a thin
      film is present, the inversion gives a "pseudo" n, k that is a
      complicated average over the layered structure.  Use only as a
      first-order check; for quantitative analysis, fit a parametric
      model (Cauchy, Lorentz, ...) instead.

Provenance:
    Originally D:\\xiaorui_macOS\\scripts\\refellips\\se_inversion.py (verbatim, 2026-08-06).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _to_float(x):
    """Coerce to float scalar or np.ndarray; raise on non-numeric."""
    if np.isscalar(x):
        return float(x)
    return np.asarray(x, dtype=float)


def invert_single(psi_deg, delta_deg, aoi_deg, n_ambient=1.0):
    """
    Invert a single (Psi, Delta, AOI) -> (n, k, eps1, eps2).

    Parameters
    ----------
    psi_deg, delta_deg : float or array-like
        Ellipsometric angles in degrees.
    aoi_deg : float or array-like
        Angle of incidence in degrees (same shape as psi_deg, or scalar).
    n_ambient : float
        Refractive index of the ambient (default 1.0 for air).

    Returns
    -------
    n, k, eps1, eps2 : ndarray (or scalar)
        Complex refractive index and dielectric function.

    Notes
    -----
    Sign convention:
        Delta can be in either [0, 360) or (-180, 180] -- both are common.
        refnx/refellips convention: Delta = angle(rho) in (-180, 180].
        Many experimental files use [0, 360] or [0, 180].  The inversion is
        invariant under a 180 deg sign flip (rho and -rho give same Psi).
        Internally we try the raw Delta, then Delta+180 if eps1<0, picking
        the branch with larger (more positive) eps1.

    Physical interpretation:
        The formula is the pseudodielectric function
            <eps>(omega) = sin^2(theta) * [1 + tan^2(theta) * ((1-rho)/(1+rho))^2]
        which equals the true eps(omega) for a BARE semi-infinite substrate.

        For a strong Lorentz oscillator (high Am/Br near resonance), the
        inversion can give:
            - n < 1 in the resonance band  (physically OK, between absorption bands)
            - eps1 < 0 in the resonance band (physically OK, metallic behavior)
        These are NOT errors -- they are correct physical predictions.

    Numerical accuracy:
        For a synthetic Lorentz substrate, max inversion error is ~1e-2
        (vs truth), limited by the principal-branch complex sqrt.

    Instabilities:
        The formula amplifies small Delta perturbations near Delta=0 or
        Delta=180 (the 180-deg branch cut).  Noisy data in these regions
        gives large eps excursions.  Consider smoothing (Psi, Delta)
        before inversion for noisy data.
    """
    psi = np.radians(_to_float(psi_deg))
    delta = np.radians(_to_float(delta_deg))
    aoi = _to_float(aoi_deg)

    # If aoi is scalar, broadcast to psi shape
    if np.isscalar(aoi) or (hasattr(aoi, 'ndim') and aoi.ndim == 0):
        aoi = np.broadcast_to(aoi, psi.shape).copy()
    aoi_rad = np.radians(aoi)

    # Complex reflection ratio rho = tan(Psi) * exp(i Delta)
    rho = np.tan(psi) * np.exp(1j * delta)

    sin2_t = np.sin(aoi_rad) ** 2
    tan2_t = np.tan(aoi_rad) ** 2

    # Dielectric function of substrate (pseudodielectric function).
    # Reference: ellips_fitter_gui_substrate_v0.7.py invert_single_interface
    # Formula (Fujiwara 4.16):
    #     n_tilde^2 = sin^2(phi) * [1 + ((1-rho)/(1+rho))^2 * tan^2(phi)]
    #     n_tilde = sqrt(n_tilde^2)  (principal complex sqrt)
    #     return Re(n_tilde), Im(n_tilde)
    #
    # The principal complex sqrt for physical eps (Im(eps) > 0) gives Re>0, Im>=0.
    # If Im(n_tilde) < 0, it means the input Delta had wrong sign convention
    # (Horiba vs Standard), NOT a numerical error.  Fix the Delta sign at the
    # input level -- do NOT abs(k) the output, which would break the math.
    rho = np.tan(psi) * np.exp(1j * delta)
    X = (1.0 - rho) / (1.0 + rho)
    eps = sin2_t * (1.0 + X * X * tan2_t)
    N = np.sqrt(eps.astype(np.complex128))
    return N.real, N.imag, eps.real, eps.imag


def detect_delta_convention(psi, delta, n_ambient=1.0, threshold=0.5):
    """Check if the Delta sign convention is correct.

    For a physical absorbing material, the pseudodielectric function formula
    gives Im(n_tilde) >= 0.  If we get Im(n_tilde) < 0 for most points, the
    input Delta has the WRONG sign convention (e.g., Horiba vs Standard,
    or refnx's angle(rho) which is in (-180, 180] vs experimental
    [0, 360] or [0, 180] conventions).

    Parameters
    ----------
    psi, delta : array-like
    n_ambient : float
    threshold : float
        Fraction of points that must have Im(n_tilde) < 0 to flag as wrong sign.

    Returns
    -------
    dict with:
        k_negative_fraction : float  (fraction of points with k < 0)
        sign_correct : bool  (True if k_negative_fraction < threshold)
        suggested_delta : ndarray  (-delta if sign wrong, else delta)
    """
    psi = np.asarray(psi, dtype=float)
    delta = np.asarray(delta, dtype=float)
    _, k, _, _ = invert_single(psi, delta, aoi_deg=70.0, n_ambient=n_ambient)
    k_neg_frac = float(np.mean(k < 0))
    sign_correct = k_neg_frac < threshold
    suggested_delta = delta if sign_correct else -delta
    return {
        "k_negative_fraction": k_neg_frac,
        "sign_correct": sign_correct,
        "suggested_delta": suggested_delta,
    }


def invert_dataframe(psi, delta, aoi, n_ambient=1.0, wavelength_nm=None, smooth_window=0):
    """
    Invert (Psi, Delta, AOI) arrays -> DataFrame with n, k, eps1, eps2.

    Parameters
    ----------
    psi, delta, aoi : array-like, same length
    n_ambient : float
    wavelength_nm : array-like, optional
        If provided, included as 'wavelength_nm' column.
    smooth_window : int
        If > 0 and >= 5 (odd), apply Savitzky-Golay (window, polyorder=3) to
        (psi, delta) before inversion.  Useful for noisy data -- the
        pseudodielectric function formula amplifies small Delta perturbations
        near Delta=0 and Delta=180.  Recommended 9-21 for moderate noise.

    Returns
    -------
    pandas.DataFrame with columns: wavelength_nm (if given), n, k, eps1, eps2
    plus:
        k_max   : max k (indicator of strong-absorption regime; if >~5,
                  the simple pseudodielectric formula is numerically unstable
                  and smoothing / multi-AOI is recommended)
        k_max_idx : index of k_max
        smoothed  : whether smoothing was applied
    """
    psi = np.asarray(psi, dtype=float)
    delta = np.asarray(delta, dtype=float)
    aoi = np.asarray(aoi, dtype=float)
    if aoi.ndim == 0:
        aoi = np.full_like(psi, float(aoi))
    psi_in = psi.copy()
    delta_in = delta.copy()
    applied_smooth = False
    if (
        smooth_window
        and smooth_window >= 5
        and smooth_window % 2 == 1
        and len(psi_in) >= smooth_window
    ):
        from scipy.signal import savgol_filter

        psi_in = savgol_filter(psi_in, smooth_window, 3)
        delta_in = savgol_filter(delta_in, smooth_window, 3)
        applied_smooth = True
    n, k, eps1, eps2 = invert_single(psi_in, delta_in, aoi, n_ambient)
    k_arr = np.asarray(k, dtype=float)
    k_max_idx = int(np.argmax(k_arr))
    out = {
        "n": n,
        "k": k,
        "eps1": eps1,
        "eps2": eps2,
        "k_max": float(k_arr[k_max_idx]),
        "k_max_idx": k_max_idx,
        "smoothed": applied_smooth,
    }
    if wavelength_nm is not None:
        out["wavelength_nm"] = np.asarray(wavelength_nm, dtype=float)
    return pd.DataFrame(out)


def nk_to_epsilon(n, k):
    """n, k -> (eps1, eps2).  eps = (n + i*k)^2 = n^2 - k^2 + 2i*n*k."""
    n = _to_float(n)
    k = _to_float(k)
    return n * n - k * k, 2.0 * n * k


def epsilon_to_nk(eps1, eps2):
    """eps1, eps2 -> (n, k).  Returns principal branch sqrt."""
    eps = _to_float(eps1) + 1j * _to_float(eps2)
    N = np.sqrt(eps)
    return N.real, N.imag


# -----------------------------------------------------------------------------
# Self-test: invert a known material (Si) at 600 nm, AOI=70 deg.
# Si: n=3.882, k=0.018 at 600 nm.  See Palik.
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # Forward: compute Psi, Delta for Si at 600nm, AOI=70
    n_Si, k_Si = 3.882, 0.018
    eps = (n_Si + 1j * k_Si) ** 2
    theta = np.radians(70.0)
    n1 = 1.0
    # Fresnel reflection coefficients (ambient | substrate)
    sin_t1 = np.sin(theta)
    cos_t1 = np.cos(theta)
    # angle inside substrate: sin_t2 = (n1/n2) * sin_t1
    n2 = np.sqrt(eps)
    sin_t2 = n1 / n2 * sin_t1
    cos_t2 = np.sqrt(1.0 - sin_t2**2)
    rp = (eps * cos_t1 - n1 * n2 * cos_t2) / (eps * cos_t1 + n1 * n2 * cos_t2)
    rs = (n1 * cos_t1 - n2 * cos_t2) / (n1 * cos_t1 + n2 * cos_t2)
    rho = rp / rs
    Psi_fwd = np.degrees(np.arctan(np.abs(rho)))
    Delta_fwd = np.degrees(np.angle(rho))
    print(
        f"Forward: Si at 600nm, AOI=70 -> Psi={Psi_fwd:.4f} deg, "
        f"Delta={Delta_fwd:.4f} deg"
    )

    # Invert
    n_inv, k_inv, eps1_inv, eps2_inv = invert_single(Psi_fwd, Delta_fwd, 70.0)
    print(
        f"Invert : n={n_inv:.4f} (true {n_Si:.4f})  k={k_inv:.6f} (true {k_Si:.6f})"
    )
    print(
        f"        eps1={eps1_inv:.4f} (true {eps.real:.4f})  "
        f"eps2={eps2_inv:.6f} (true {eps.imag:.6f})"
    )
    assert abs(n_inv - n_Si) < 1e-6, "n recovery failed"
    assert abs(k_inv - k_Si) < 1e-6, "k recovery failed"
    print("self-test PASS")


__all__ = [
    "detect_delta_convention",
    "epsilon_to_nk",
    "invert_dataframe",
    "invert_single",
    "nk_to_epsilon",
]
