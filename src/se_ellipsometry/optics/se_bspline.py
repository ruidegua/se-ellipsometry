"""optics/se_bspline -- B-spline inversion of (Psi, Delta) for bare substrate.

For a bare substrate (single interface, no film), this module fits
the dielectric function ε(ω) = ε1(ω) + i*ε2(ω) as two independent
B-splines, given measured (Psi, Delta, AOI) at N wavelengths.

Why "decoupled" ε1/ε2 parameterization?
    The standard "Kramers-Kronig-consistent" approach parameterizes
    ε2(ω) as a spline and derives ε1(ω) via the K-K Hilbert transform
    (a matrix-vector product K @ ε2). In practice, the K-K matrix is
    hard to discretize accurately on finite grids near a Lorentz
    resonance -- the trapezoidal rule has O(1) error near the singular
    kernel, and adding analytic P.V. corrections only marginally helps.

    Instead, we parameterize ε1 and ε2 independently as splines:
        ε1(ω) = B1(ω) @ c1            (linear, can be negative in
                                         metallic regime -- this is
                                         allowed and physically correct)
        ε2(ω) = exp(B2(ω) @ c2)        (always >= 0; passive medium)
    Total parameters: 2 * (n_internal_knots + degree + 1). The optimizer
    has enough freedom to fit arbitrary ε shapes.

    K-K consistency can be added as an OPTIONAL soft penalty:
        cost = data_fit + lambda_kk * ||K @ eps2 - (eps1 - eps_inf)||^2
    but the `kk_weight` parameter is OFF (lambda_kk=0) by default because
    the K-K matrix is itself approximate. Setting lambda_kk>0 is useful
    when you want a K-K-flavored regularization; expect ~5% K-K residual.

The smoothing effect of the B-spline (vs the noisy analytical point-
by-point pseudodielectric function in se_inversion) is the main benefit:
a small number of spline coefficients (typically 10-20) prevents the
inversion from overfitting measurement noise.

This is the "General Oscillator" approach used in commercial SE
software (WVASE, SpectraRay) for cases where the dispersion form is
unknown. After inversion, the user typically fits a parametric model
(Lorentz, TaucLorentz, etc.) to the inverted curve.

Scope: bare substrate only (no film). For a film of known thickness
on a known substrate, the eps of the film can also be inverted by
replacing the 2-medium Fresnel with an Abeles matrix -- this is a
natural extension in v0.2.x.

Provenance:
    New in v0.2.0 (2026-08-20).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import least_squares

__all__ = [
    "BSplineEpsilon",
    "BSplineFitResult",
    "build_kk_matrix",
    "energy_eV_to_wavelength_nm",
    "fit_bspline_epsilon",
    "forward_psi_delta_from_eps",
    "wavelength_nm_to_energy_eV",
]

# ---------------------------------------------------------------------------
# Unit conversions
# ---------------------------------------------------------------------------

# hc in eV*nm
_HC_EV_NM = 1239.84193


def wavelength_nm_to_energy_eV(wavelength_nm):
    """Convert wavelength (nm) -> photon energy (eV). E = hc / lambda."""
    wl = np.asarray(wavelength_nm, dtype=float)
    return _HC_EV_NM / wl


def energy_eV_to_wavelength_nm(energy_eV):
    """Convert photon energy (eV) -> wavelength (nm). lambda = hc / E."""
    E = np.asarray(energy_eV, dtype=float)
    return _HC_EV_NM / E


# ---------------------------------------------------------------------------
# Kramers-Kronig Hilbert transform matrix (provided for OPTIONAL use)
# ---------------------------------------------------------------------------


def build_kk_matrix(omega_eV):
    """Build a discretized Kramers-Kronig Hilbert transform matrix.

    For a function f(omega), the K-K transform is
        H[f](omega) = (2/pi) P int_0^infty omega' f(omega') /
                                          (omega'^2 - omega^2) d omega'
    On a discrete grid {omega_j} with trapezoidal weights {w_j},
        H[f]_i = sum_{j != i} (2/pi) * omega_j * w_j /
                                       (omega_j^2 - omega_i^2) * f(omega_j)
    The j == i term is the Cauchy principal value, which is zero by the
    odd symmetry of the integrand (omega' / (omega'^2 - omega^2) is an
    odd function of (omega' - omega) when omega' ~ omega).

    Parameters
    ----------
    omega_eV : ndarray, shape (N,)
        Photon energies in eV (must be sorted ascending).

    Returns
    -------
    K : ndarray, shape (N, N)
        K @ f  ~=  H[f]  (K-K Hilbert transform on the grid).
        Diagonal is 0 (principal value).

    Notes
    -----
    This is an APPROXIMATION. The discretization has significant error
    (~0.5-1.0 RMS in eps1) near sharp Lorentzian resonances because
    the trapezoidal rule is only O(h) accurate on the singular kernel
    `omega'/(omega'^2 - omega^2)`. Fine grids do not help because the
    error is dominated by the singular neighborhood, not the smooth
    parts.

    Recommended use: as a SOFT penalty in a cost function, not as a
    hard constraint. Set `kk_weight=0` (default) for accurate fits,
    or `kk_weight=0.1-1.0` for K-K-flavored regularization (expect
    ~5% K-K residual even at the converged solution).
    """
    omega = np.asarray(omega_eV, dtype=float)
    N = len(omega)
    # Trapezoidal weights
    d_omega = np.diff(omega)
    w = np.zeros(N)
    if N >= 2:
        w[0] = d_omega[0] / 2.0
        w[-1] = d_omega[-1] / 2.0
        w[1:-1] = (d_omega[:-1] + d_omega[1:]) / 2.0
    omega_i = omega[:, None]
    omega_j = omega[None, :]
    w_j = w[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = omega_j ** 2 - omega_i ** 2
        K = (2.0 / np.pi) * omega_j * w_j / denom
    np.fill_diagonal(K, 0.0)
    return K


# ---------------------------------------------------------------------------
# B-spline epsilon model
# ---------------------------------------------------------------------------


class BSplineEpsilon:
    """B-spline parameterization of a passive material's dielectric function.

    Parameterizes
        eps1(omega) = B(omega) @ c1                (linear in coeffs)
        eps2(omega) = exp(B(omega) @ c2)           (always >= 0)

    B is the B-spline basis matrix on the given grid (energy-uniform
    knots by default). The fit parameters are the concatenated vector
    (c1, c2) of length 2 * n_coeffs.

    Properties
    ----------
    - eps2(omega) > 0 enforced by exp reparameterization.
    - eps1(omega) is unconstrained (can be negative in metallic regime).
    - Smooth (cubic B-spline default).
    - Optional K-K regularization via `kk_weight` in fit_bspline_epsilon.

    Parameters
    ----------
    omega_eV : ndarray, shape (N,)
        Photon energies in eV (must be sorted ascending).
    n_internal_knots : int
        Number of internal knots (default 8).
    degree : int
        Spline degree (default 3, i.e. cubic).
    eps_inf : int
        High-frequency limit of eps1 used in K-K regularization (default 1.0).
        Not used in the forward model directly; only relevant when the
        caller adds a K-K penalty.
    """

    def __init__(
        self,
        omega_eV,
        n_internal_knots: int = 8,
        degree: int = 3,
        eps_inf: float = 1.0,
    ):
        omega = np.asarray(omega_eV, dtype=float)
        if omega.ndim != 1:
            raise ValueError("omega_eV must be 1D")
        if np.any(np.diff(omega) <= 0):
            raise ValueError("omega_eV must be strictly increasing")
        if n_internal_knots < 0:
            raise ValueError("n_internal_knots must be >= 0")
        if degree < 1:
            raise ValueError("degree must be >= 1")

        self.omega = omega
        self.degree = degree
        self.eps_inf = float(eps_inf)
        self.n_internal_knots = int(n_internal_knots)

        # Internal knots uniformly inside [omega[0], omega[-1]]
        if n_internal_knots > 0:
            knots_internal = np.linspace(
                omega[0], omega[-1], n_internal_knots + 2
            )[1:-1]
        else:
            knots_internal = np.array([])
        # Full knot vector: (degree+1)-fold boundary + internal + boundary
        t = np.concatenate(
            [
                np.repeat(omega[0], degree + 1),
                knots_internal,
                np.repeat(omega[-1], degree + 1),
            ]
        )
        self.t = t
        self.n_coeffs = len(t) - degree - 1

        # Build basis matrix: B[i, k] = B_k(omega_i)
        N = len(omega)
        B = np.zeros((N, self.n_coeffs))
        for k in range(self.n_coeffs):
            ck = np.zeros(self.n_coeffs)
            ck[k] = 1.0
            spl = BSpline(t, ck, degree, extrapolate=False)
            B[:, k] = spl(omega)
        self.B = B

        # Optional K-K matrix (used by kk_weight>0)
        self.K = build_kk_matrix(omega)

    def eps1(self, c1):
        """Compute eps1(omega) = B @ c1."""
        c1 = np.asarray(c1, dtype=float)
        return self.B @ c1

    def eps2(self, c2):
        """Compute eps2(omega) = exp(B @ c2). Always >= 0."""
        c2 = np.asarray(c2, dtype=float)
        return np.exp(self.B @ c2)

    def eps_complex(self, c1, c2):
        """Compute eps(omega) = eps1 + i*eps2."""
        return self.eps1(c1) + 1j * self.eps2(c2)

    def n_k_complex(self, c1, c2):
        """Compute complex refractive index N = sqrt(eps). Principal branch."""
        return np.sqrt(self.eps_complex(c1, c2))


# ---------------------------------------------------------------------------
# 2-medium Fresnel from arbitrary eps(omega)
# ---------------------------------------------------------------------------


def forward_psi_delta_from_eps(eps1, eps2, aoi_deg):
    """2-medium Fresnel Psi/Delta from a dielectric function (eps1, eps2).

    Ambient = air (n = 1). Convention matches refellips (Delta_Psi_TMM).

    Parameters
    ----------
    eps1, eps2 : ndarray, shape (N,)
        Real and imaginary parts of the substrate dielectric function.
    aoi_deg : float or ndarray
        Angle of incidence in degrees. Scalar broadcasts to all wavelengths.

    Returns
    -------
    psi_deg, delta_deg : ndarray, shape (N,)
    """
    eps1 = np.asarray(eps1, dtype=float)
    eps2 = np.asarray(eps2, dtype=float)
    aoi_arr = np.asarray(aoi_deg, dtype=float)
    if aoi_arr.ndim == 0:
        aoi_arr = np.full_like(eps1, float(aoi_arr))
    elif aoi_arr.shape != eps1.shape:
        aoi_arr = np.full_like(eps1, float(aoi_arr.flat[0]))

    with np.errstate(divide="ignore", invalid="ignore"):
        eps = eps1 + 1j * eps2
        N = np.sqrt(eps)
        n_air = 1.0 + 0j
        th_air_rad = np.deg2rad(aoi_arr)
        sin_th_air = np.sin(th_air_rad)
        cos_th_air = np.cos(th_air_rad)
        sin_th_sub = n_air * sin_th_air / N
        cos_th_sub = np.sqrt(1.0 - sin_th_sub ** 2)
        rs = (n_air * cos_th_air - N * cos_th_sub) / (
            n_air * cos_th_air + N * cos_th_sub
        )
        rp = (N * cos_th_air - n_air * cos_th_sub) / (
            N * cos_th_air + n_air * cos_th_sub
        )
        rho = rp / rs
        psi_deg = np.rad2deg(np.arctan(np.abs(rho)))
        delta_rad = np.angle(1.0 / (-rho)) + np.pi
        delta_deg = np.rad2deg(delta_rad) % 360.0
    return psi_deg, delta_deg


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


def _wrap_delta(delta_deg):
    """Wrap delta to [-180, 180)."""
    return ((np.asarray(delta_deg, dtype=float) + 180.0) % 360.0) - 180.0


@dataclass
class BSplineFitResult:
    """Result of a B-spline inversion of (Psi, Delta).

    Attributes
    ----------
    c1, c2 : ndarray, shape (n_coeffs,)
        Spline coefficients for eps1 and eps2.
    omega_eV, eps1_fit, eps2_fit : ndarray
        Fitted dielectric function on the evaluation grid.
    psi_fit, delta_fit : ndarray
        Forward-modeled Psi, Delta at the data wavelengths.
    rmse_psi, rmse_delta : float
        RMSE in degrees.
    chi2_red : float
        Reduced chi-squared.
    nfev : int
        Number of function evaluations.
    success : bool
        Optimizer convergence.
    message : str
        Optimizer message.
    n_data, n_vary : int
        Number of data points (= 2*N) and varying parameters.
    spline : BSplineEpsilon
        The fitted spline object.
    kk_residual : float
        Final K-K residual if kk_weight > 0; else 0.
    """
    c1: np.ndarray
    c2: np.ndarray
    omega_eV: np.ndarray
    eps1_fit: np.ndarray
    eps2_fit: np.ndarray
    psi_fit: np.ndarray
    delta_fit: np.ndarray
    rmse_psi: float
    rmse_delta: float
    chi2_red: float
    nfev: int
    success: bool
    message: str
    n_data: int
    n_vary: int
    spline: "BSplineEpsilon"
    kk_residual: float = 0.0


def _initial_coeffs_from_inversion(spline_obj, psi_meas, delta_meas, aoi):
    """Build initial spline coefficients (c1, c2) from analytical pseudodielectric.

    For c2 (eps2 spline), use log(eps2_inversion) -- clamped to 1e-6
    to handle negative eps2 from principal-branch ambiguity.

    For c1 (eps1 spline), use eps1_inversion directly (linear).
    """
    from .se_inversion import invert_single

    aoi_init = float(np.asarray(aoi).flat[0])
    n_arr, k_arr, eps1_inv, eps2_inv = invert_single(
        psi_meas, delta_meas, aoi_init, n_ambient=1.0
    )
    eps1_arr = np.asarray(eps1_inv, dtype=float)
    eps2_arr = np.asarray(eps2_inv, dtype=float)
    # Use |eps2| for the log-fit (Delta-sign ambiguity: refellips vs Horiba
    # convention can flip Im(N) sign; the magnitude is the same).
    eps2_abs = np.maximum(np.abs(eps2_arr), 1e-6)
    log_eps2 = np.log(eps2_abs)
    # Solve B @ c2 = log_eps2 in least-squares sense
    c2_0, *_ = np.linalg.lstsq(spline_obj.B, log_eps2, rcond=None)
    # Solve B @ c1 = eps1 in least-squares sense
    c1_0, *_ = np.linalg.lstsq(spline_obj.B, eps1_arr, rcond=None)
    return c1_0, c2_0


def fit_bspline_epsilon(
    psi_meas,
    delta_meas,
    aoi,
    omega_eV,
    n_internal_knots: int = 8,
    degree: int = 3,
    eps_inf: float = 1.0,
    kk_weight: float = 0.0,
    max_nfev: int = 500,
    seed_from_inversion: bool = True,
    c1_0: Optional[np.ndarray] = None,
    c2_0: Optional[np.ndarray] = None,
    verbose: bool = False,
):
    """Fit a B-spline model to (Psi, Delta) data (bare substrate).

    Parameters
    ----------
    psi_meas, delta_meas : ndarray, shape (N,)
        Measured ellipsometric angles in degrees.
    aoi : float or ndarray
        Angle of incidence in degrees.
    omega_eV : ndarray, shape (N,)
        Photon energies in eV. May be in any order: the fit auto-sorts
        all inputs (omega_eV, psi_meas, delta_meas, aoi) by ascending
        omega_eV before constructing the B-spline basis. The returned
        BSplineFitResult.omega_eV (and the aligned eps1_fit, eps2_fit,
        psi_fit, delta_fit arrays) is always strictly ascending
        regardless of the order in which you supplied omega_eV.
    n_internal_knots : int
        Number of internal B-spline knots (default 8).
    degree : int
        Spline degree (default 3, cubic).
    eps_inf : float
        High-frequency limit of eps1 (default 1.0).
    kk_weight : float
        Optional K-K regularization weight (default 0). If > 0, adds
        a penalty ||eps1 - (eps_inf + K @ eps2)||^2 scaled by kk_weight
        to the cost. Setting to 0 (default) gives pure data fit.
    max_nfev : int
        Maximum LM iterations.
    seed_from_inversion : bool
        Use analytical pseudodielectric function as initial guess
        (default True). Ignored if c1_0/c2_0 are given.
    c1_0, c2_0 : ndarray, optional
        Initial spline coefficients. If None and seed_from_inversion,
        use analytical inversion. If None and not seed_from_inversion,
        use a flat eps2 = 0.01 / eps1 = 0 guess.

    Returns
    -------
    BSplineFitResult
    """
    psi_meas = np.asarray(psi_meas, dtype=float)
    delta_meas = np.asarray(delta_meas, dtype=float)
    omega = np.asarray(omega_eV, dtype=float)

    if psi_meas.shape != omega.shape or delta_meas.shape != omega.shape:
        raise ValueError(
            f"psi_meas ({psi_meas.shape}), delta_meas ({delta_meas.shape}), "
            f"omega_eV ({omega.shape}) must have the same shape"
        )

    # Auto-sort by ascending omega_eV. Real SE data files are typically
    # sorted by ascending wavelength (244 -> 1700 nm), so
    # omega_eV = 1240 / wavelength is DESCENDING -- exactly the order
    # that BSplineEpsilon rejects with "must be strictly increasing".
    # Sorting all four arrays (omega + psi/delta/aoi) once at the entry
    # point lets the standard fit pipeline accept data in either order.
    # The result is reported on the ascending grid. Stable merge-sort is
    # a no-op on already-ascending inputs, so this is a free robustness
    # fix for "natural" real-world data without changing the result for
    # demo / test data that is already sorted.
    order = np.argsort(omega, kind="mergesort")
    omega = omega[order]
    psi_meas = psi_meas[order]
    delta_meas = delta_meas[order]
    aoi_in = np.asarray(aoi, dtype=float)
    if aoi_in.ndim == 0:
        aoi = float(aoi_in)
    else:
        aoi = aoi_in[order]

    spline = BSplineEpsilon(
        omega,
        n_internal_knots=n_internal_knots,
        degree=degree,
        eps_inf=eps_inf,
    )
    n_coeffs = spline.n_coeffs

    # Initial guess
    if c1_0 is None or c2_0 is None:
        if seed_from_inversion:
            c1_init, c2_init = _initial_coeffs_from_inversion(
                spline, psi_meas, delta_meas, aoi
            )
        else:
            c1_init = np.zeros(n_coeffs)
            c2_init = np.full(n_coeffs, np.log(0.01))
        if c1_0 is None:
            c1_0 = c1_init
        if c2_0 is None:
            c2_0 = c2_init

    c1_0 = np.asarray(c1_0, dtype=float)
    c2_0 = np.asarray(c2_0, dtype=float)
    if c1_0.shape != (n_coeffs,):
        raise ValueError(f"c1_0 shape {c1_0.shape} != ({n_coeffs},)")
    if c2_0.shape != (n_coeffs,):
        raise ValueError(f"c2_0 shape {c2_0.shape} != ({n_coeffs},)")

    coeffs_init = np.concatenate([c1_0, c2_0])
    B = spline.B
    K = spline.K
    eps_inf_val = spline.eps_inf

    def split_params(p):
        return p[:n_coeffs], p[n_coeffs:]

    def residuals(p):
        c1, c2 = split_params(p)
        with np.errstate(over="ignore", invalid="ignore"):
            e2 = np.exp(B @ c2)
        # Guard NaN/Inf: large c2 → e2 ~ inf → bad forward. Replace with large constant.
        bad = ~np.isfinite(e2)
        if np.any(bad):
            e2 = np.where(bad, 1e10, e2)
        e1 = B @ c1
        psi_pred, delta_pred = forward_psi_delta_from_eps(e1, e2, aoi)
        # Guard bad predictions
        bad_pred = ~np.isfinite(psi_pred) | ~np.isfinite(delta_pred)
        if np.any(bad_pred):
            psi_pred = np.where(bad_pred, 1e3, psi_pred)
            delta_pred = np.where(bad_pred, 1e3, delta_pred)
        dres = _wrap_delta(delta_pred - delta_meas)
        res_data = np.concatenate([(psi_pred - psi_meas), dres])
        if kk_weight > 0.0:
            # K-K penalty: eps1 should equal eps_inf + K @ eps2
            with np.errstate(invalid="ignore"):
                kk_res = e1 - (eps_inf_val + K @ e2)
            return np.concatenate([res_data, np.sqrt(kk_weight) * kk_res])
        return res_data

    result = least_squares(
        residuals,
        coeffs_init,
        method="lm",
        max_nfev=max_nfev,
        verbose=2 if verbose else 0,
    )

    c1_fit, c2_fit = split_params(result.x)
    with np.errstate(over="ignore", invalid="ignore"):
        eps2_fit = spline.eps2(c2_fit)
        eps1_fit = spline.eps1(c1_fit)
    # Guard NaN/Inf in fitted eps -- can happen if LM ran into overflow region
    bad_eps = ~np.isfinite(eps1_fit) | ~np.isfinite(eps2_fit)
    if np.any(bad_eps):
        eps2_fit = np.where(bad_eps, 1.0, eps2_fit)
        eps1_fit = np.where(bad_eps, 1.0, eps1_fit)
    psi_fit, delta_fit = forward_psi_delta_from_eps(eps1_fit, eps2_fit, aoi)
    # Guard NaN in forward output
    bad_pred = ~np.isfinite(psi_fit) | ~np.isfinite(delta_fit)
    psi_fit = np.where(bad_pred, 0.0, psi_fit)
    delta_fit = np.where(bad_pred, 0.0, delta_fit)

    n_data = 2 * len(psi_meas)
    n_vary = 2 * n_coeffs
    dof = n_data - n_vary
    res_psi = psi_fit - psi_meas
    res_delta = _wrap_delta(delta_fit - delta_meas)
    if dof <= 0:
        chi2_red = float("inf")
    else:
        ss_res = float(np.sum(res_psi ** 2) + np.sum(res_delta ** 2))
        chi2_red = ss_res / dof
    rmse_psi = float(np.sqrt(np.nanmean(res_psi ** 2)))
    rmse_delta = float(np.sqrt(np.nanmean(res_delta ** 2)))

    kk_residual = 0.0
    if kk_weight > 0.0:
        with np.errstate(invalid="ignore"):
            kk_diff = eps1_fit - eps_inf_val - K @ eps2_fit
        kk_residual = float(np.sqrt(np.nanmean(kk_diff ** 2)))

    return BSplineFitResult(
        c1=c1_fit,
        c2=c2_fit,
        omega_eV=omega,
        eps1_fit=eps1_fit,
        eps2_fit=eps2_fit,
        psi_fit=psi_fit,
        delta_fit=delta_fit,
        rmse_psi=rmse_psi,
        rmse_delta=rmse_delta,
        chi2_red=chi2_red,
        nfev=int(result.nfev),
        success=bool(result.success),
        message=str(result.message),
        n_data=n_data,
        n_vary=n_vary,
        spline=spline,
        kk_residual=kk_residual,
    )


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Synthetic Lorentz substrate
    eps_inf_test = 1.0
    Am, Br, En = 10.0, 0.5, 3.0
    omega_test = np.linspace(1.0, 5.0, 81)
    eps_truth = eps_inf_test + Am * Br * omega_test / (
        En ** 2 - omega_test ** 2 - 1j * Br * omega_test
    )
    eps1_truth = eps_truth.real
    eps2_truth = eps_truth.imag

    psi_meas, delta_meas = forward_psi_delta_from_eps(
        eps1_truth, eps2_truth, 70.0
    )

    # Add small noise
    rng = np.random.default_rng(42)
    psi_meas_n = psi_meas + rng.normal(0, 0.05, psi_meas.shape)
    delta_meas_n = delta_meas + rng.normal(0, 0.05, delta_meas.shape)

    print("--- No-noise fit ---")
    result = fit_bspline_epsilon(
        psi_meas, delta_meas, 70.0, omega_test,
        n_internal_knots=20, degree=3, eps_inf=eps_inf_test,
        kk_weight=0.0, max_nfev=2000, seed_from_inversion=True,
    )
    print(f"nfev: {result.nfev}, success: {result.success}")
    print(f"RMSE psi:   {result.rmse_psi:.4e} deg")
    print(f"RMSE delta: {result.rmse_delta:.4e} deg")
    print(f"chi2_red:   {result.chi2_red:.4e}")
    eps2_rms = np.sqrt(np.mean((result.eps2_fit - eps2_truth) ** 2))
    eps1_rms = np.sqrt(np.mean((result.eps1_fit - eps1_truth) ** 2))
    print(f"RMS eps1 error: {eps1_rms:.4e}")
    print(f"RMS eps2 error: {eps2_rms:.4e}")

    print("\n--- Noisy fit (0.05 deg noise) ---")
    result_n = fit_bspline_epsilon(
        psi_meas_n, delta_meas_n, 70.0, omega_test,
        n_internal_knots=20, degree=3, eps_inf=eps_inf_test,
        kk_weight=0.0, max_nfev=2000, seed_from_inversion=True,
    )
    print(f"nfev: {result_n.nfev}, success: {result_n.success}")
    print(f"RMSE psi:   {result_n.rmse_psi:.4e} deg")
    print(f"RMSE delta: {result_n.rmse_delta:.4e} deg")
    eps2_rms = np.sqrt(np.mean((result_n.eps2_fit - eps2_truth) ** 2))
    eps1_rms = np.sqrt(np.mean((result_n.eps1_fit - eps1_truth) ** 2))
    print(f"RMS eps1 error: {eps1_rms:.4e}")
    print(f"RMS eps2 error: {eps2_rms:.4e}")

    # K-K regularized fit
    print("\n--- K-K regularized fit (kk_weight=1.0) ---")
    result_kk = fit_bspline_epsilon(
        psi_meas_n, delta_meas_n, 70.0, omega_test,
        n_internal_knots=20, degree=3, eps_inf=eps_inf_test,
        kk_weight=1.0, max_nfev=2000, seed_from_inversion=True,
    )
    print(f"nfev: {result_kk.nfev}, success: {result_kk.success}")
    print(f"RMSE psi:   {result_kk.rmse_psi:.4e} deg")
    print(f"RMSE delta: {result_kk.rmse_delta:.4e} deg")
    print(f"KK residual: {result_kk.kk_residual:.4e}")
    eps2_rms = np.sqrt(np.mean((result_kk.eps2_fit - eps2_truth) ** 2))
    eps1_rms = np.sqrt(np.mean((result_kk.eps1_fit - eps1_truth) ** 2))
    print(f"RMS eps1 error: {eps1_rms:.4e}")
    print(f"RMS eps2 error: {eps2_rms:.4e}")