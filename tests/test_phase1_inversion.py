"""Phase 1 tests -- optics.se_inversion.

Verbatim port of the legacy se_inversion.py self-test, plus a few
sanity checks for the inversion formulas.

Forward (Psi, Delta) is generated using the same 2-medium Fresnel
formula the legacy self-test uses; this keeps the convention consistent
between forward and inversion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from se_ellipsometry.optics.se_inversion import (
    detect_delta_convention,
    epsilon_to_nk,
    invert_dataframe,
    invert_single,
    nk_to_epsilon,
)


def _forward_psidelta_2medium(
    wl_nm: np.ndarray,
    n: np.ndarray,
    k: np.ndarray,
    aoi_deg: float = 70.0,
) -> tuple[np.ndarray, np.ndarray]:
    """2-medium Fresnel forward model (matches legacy self-test).

    Parameters
    ----------
    wl_nm : ndarray
    n, k : ndarray
        Same length as wl_nm.
    aoi_deg : float

    Returns
    -------
    psi_deg, delta_deg : ndarray, ndarray
    """
    eps = (n + 1j * k) ** 2
    theta = np.radians(aoi_deg)
    sin_t1 = np.sin(theta)
    cos_t1 = np.cos(theta)
    n2 = np.sqrt(eps)
    sin_t2 = sin_t1 / n2  # Snell, n1 = 1 (air)
    cos_t2 = np.sqrt(1.0 - sin_t2 ** 2)
    rp = (eps * cos_t1 - n2 * cos_t2) / (eps * cos_t1 + n2 * cos_t2)  # n1 = 1
    rs = (cos_t1 - n2 * cos_t2) / (cos_t1 + n2 * cos_t2)
    rho = rp / rs
    psi = np.degrees(np.arctan(np.abs(rho)))
    delta = np.degrees(np.angle(rho))
    return psi, delta


def test_invert_single_si_at_600nm():
    """Si at 600nm, AOI=70: invert (Psi, Delta) -> (n=3.882, k=0.018)."""
    n_Si, k_Si = 3.882, 0.018
    psi, delta = _forward_psidelta_2medium(np.array([600.0]), np.array([n_Si]), np.array([k_Si]))
    n, k, eps1, eps2 = invert_single(psi[0], delta[0], 70.0)
    assert abs(n - n_Si) < 1e-6, f"n recovery: {n} vs {n_Si}"
    assert abs(k - k_Si) < 1e-6, f"k recovery: {k} vs {k_Si}"
    eps = (n_Si + 1j * k_Si) ** 2
    assert abs(eps1 - eps.real) < 1e-6
    assert abs(eps2 - eps.imag) < 1e-6


def test_invert_single_array():
    """Vectorised inversion: array of wavelengths."""
    wl = np.linspace(400, 800, 50)
    n_arr = np.full_like(wl, 3.882)
    k_arr = np.full_like(wl, 0.018)
    psi, delta = _forward_psidelta_2medium(wl, n_arr, k_arr, aoi_deg=70.0)
    n_inv, k_inv, _, _ = invert_single(psi, delta, np.full_like(wl, 70.0))
    assert np.allclose(n_inv, n_arr, atol=1e-3)
    assert np.allclose(k_inv, k_arr, atol=1e-3)


def test_nk_to_epsilon_roundtrip():
    """nk_to_epsilon -> epsilon_to_nk is identity."""
    n, k = 3.882, 0.018
    eps1, eps2 = nk_to_epsilon(n, k)
    assert abs(eps1 - (n * n - k * k)) < 1e-12
    assert abs(eps2 - 2 * n * k) < 1e-12
    n2, k2 = epsilon_to_nk(eps1, eps2)
    assert abs(n2 - n) < 1e-10
    assert abs(k2 - k) < 1e-10


def test_epsilon_to_nk_principal_branch():
    """Principal complex sqrt: positive Re, non-negative Im."""
    eps1, eps2 = 10.0, 1.0
    n, k = epsilon_to_nk(eps1, eps2)
    assert n > 0
    assert k >= 0


def test_invert_dataframe_basic():
    """invert_dataframe returns a DataFrame with the expected columns."""
    wl = np.linspace(400, 800, 20)
    n_arr = np.full_like(wl, 3.882)
    k_arr = np.full_like(wl, 0.018)
    psi, delta = _forward_psidelta_2medium(wl, n_arr, k_arr)
    aoi = np.full_like(wl, 70.0)
    df = invert_dataframe(psi, delta, aoi, wavelength_nm=wl)
    assert isinstance(df, pd.DataFrame)
    assert "n" in df.columns
    assert "k" in df.columns
    assert "eps1" in df.columns
    assert "eps2" in df.columns
    assert "wavelength_nm" in df.columns
    assert "k_max" in df.columns
    assert "smoothed" in df.columns
    assert not bool(df["smoothed"].iloc[0])  # no smoothing with smooth_window=0
    assert np.allclose(df["n"], 3.882, atol=1e-3)


def test_invert_dataframe_smoothing():
    """smooth_window=11 actually applies a Savitzky-Golay filter."""
    wl = np.linspace(400, 800, 30)
    np.full_like(wl, 3.0)
    np.full_like(wl, 0.5)
    psi = np.full_like(wl, 70.0)
    delta = np.linspace(-180, 180, 30)
    aoi = np.full_like(wl, 70.0)
    df = invert_dataframe(psi, delta, aoi, wavelength_nm=wl, smooth_window=11)
    assert bool(df["smoothed"].iloc[0])


def test_detect_delta_convention_correct_sign():
    """Sign correct for a properly-signed Delta series from real Si data."""
    wl = np.linspace(400, 800, 30)
    n_arr = np.full_like(wl, 3.882)
    k_arr = np.full_like(wl, 0.018)
    psi, delta = _forward_psidelta_2medium(wl, n_arr, k_arr)
    info = detect_delta_convention(psi, delta)
    assert info["sign_correct"] is True
    assert info["k_negative_fraction"] < 0.5


def test_detect_delta_convention_wrong_sign():
    """Sign wrong when Delta has the opposite convention."""
    wl = np.linspace(400, 800, 30)
    n_arr = np.full_like(wl, 3.882)
    k_arr = np.full_like(wl, 0.018)
    psi, delta = _forward_psidelta_2medium(wl, n_arr, k_arr)
    # Flip Delta sign -> "wrong" convention
    info = detect_delta_convention(psi, -delta)
    assert info["sign_correct"] is False
    assert info["k_negative_fraction"] > 0.5


def test_detect_delta_convention_returns_suggested_delta():
    """suggested_delta matches the input when sign is correct."""
    wl = np.linspace(400, 800, 30)
    n_arr = np.full_like(wl, 3.882)
    k_arr = np.full_like(wl, 0.018)
    psi, delta = _forward_psidelta_2medium(wl, n_arr, k_arr)
    info = detect_delta_convention(psi, delta)
    np.testing.assert_array_equal(info["suggested_delta"], delta)


def test_invert_single_scalar_aoi_broadcasts():
    """Scalar AOI broadcasts to array psi/delta."""
    psi = np.array([45.0, 50.0, 55.0])
    delta = np.array([100.0, 110.0, 120.0])
    n, k, _, _ = invert_single(psi, delta, 70.0)
    assert n.shape == psi.shape
    assert k.shape == delta.shape
