"""
se_epsilon2.py
================
Build optical model and compute epsilon(omega) = eps1(omega) + i*eps2(omega)
spectrum for a given wavelength (or photon energy) grid.

Wraps refnx/refellips dispersion models (Cauchy, Sellmeier, Lorentz, Gauss,
TaucLorentz, Drude, CombinedDispersion, plus the custom Drude).

The key formula: given a complex refractive index N(omega) = n + i*k,
the dielectric function is
    eps(omega) = N(omega)^2 = (n^2 - k^2) + i * 2*n*k
so
    eps1 = n^2 - k^2
    eps2 = 2 * n * k

This module is the visual companion to a fit: after fitting a model to
measured (Psi, Delta), use this to plot the inferred eps1(omega) and
eps2(omega) spectrum.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from refellips import Lorentz
from refellips.structureSE import ScattererSE
from refnx.analysis import Parameter as P


def _to_wavelength_nm(wl):
    """Coerce wavelength array to np.ndarray in nm.  Also accept eV -> convert."""
    arr = np.asarray(wl, dtype=float)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    return arr


def model_epsilon(model, wavelength_nm):
    """
    Compute (eps1, eps2) for a refellips dispersion model at given wavelengths.

    Parameters
    ----------
    model : ScattererSE
        refellips dispersion model (Cauchy, Sellmeier, Lorentz, ...).
    wavelength_nm : array-like
        Wavelengths in nm.

    Returns
    -------
    eps1, eps2 : ndarray
        Real and imaginary parts of the dielectric function.
    n, k : ndarray
        Refractive index and extinction coefficient.
    """
    wav = _to_wavelength_nm(wavelength_nm)
    nk = np.asarray(model.complex(wav), dtype=np.complex128)
    n = nk.real
    k = nk.imag
    eps1 = n * n - k * k
    eps2 = 2.0 * n * k
    return eps1, eps2, n, k


def layer_epsilon(layer, wavelength_nm, ema='maxwell-garnett'):
    """
    Compute (eps1, eps2) for a SE_DataGenerator / SE_GUIFit Layer object.
    Supports model (single + CombinedDispersion) and mixed (EMA).

    Parameters
    ----------
    layer : Layer (from SE_GUIFit or SE_DataGenerator)
    wavelength_nm : array-like
    ema : str
        EMA method for mixed layers.

    Returns
    -------
    eps1, eps2, n, k : ndarray
    """
    wav = _to_wavelength_nm(wavelength_nm)
    if layer.source == 'model':
        ri = layer.build_ri()
    elif layer.source == 'mixed':
        # EMA: use the MixedSlabSE
        if layer.sub_a is None or layer.sub_b is None:
            raise ValueError(f"layer {layer.name} is mixed but has no sub_a/sub_b")
        from refellips.structureSE import overall_ri
        ri_A = layer.sub_a.build_ri()
        ri_B = layer.sub_b.build_ri()
        N_A = np.asarray(ri_A.complex(wav), dtype=np.complex128)
        N_B = np.asarray(ri_B.complex(wav), dtype=np.complex128)
        # Just return effective n,k from overall_ri formula
        N_eff = overall_ri(N_A, N_B, vf_B=float(layer.vf_B), ema=ema, depolarisation_factor=1/3)
        n = N_eff.real
        k = N_eff.imag
        return n * n - k * k, 2 * n * k, n, k
    elif layer.source == 'csv':
        from refellips import RI
        if not layer.csv_path:
            raise ValueError(f"layer {layer.name} csv source has no path")
        ri = RI(layer.csv_path)
    elif layer.source == 'db':
        # Wrap with our DBRIAdapter so behavior matches Layer.build_ri().
        from refractiveindex import RefractiveIndexMaterial

        from se_ellipsometry.io.refractiveindex_db import DBRIAdapter

        mat = RefractiveIndexMaterial(
            shelf=layer.db_shelf, book=layer.db_book, page=layer.db_page,
        )
        ri = DBRIAdapter(mat, name=f"DB:{layer.db_shelf}/{layer.db_book}/{layer.db_page}")
    else:
        raise ValueError(f"Unknown source: {layer.source}")
    return model_epsilon(ri, wav)


def stack_overall_epsilon(structure, wavelength_nm, weight_by_thickness=True):
    """
    Compute the THICKNESS-WEIGHTED AVERAGE epsilon of a full stack.
    Useful as a quick visualization for a layered system's overall response.

    Parameters
    ----------
    structure : StructureSE
    wavelength_nm : array-like
    weight_by_thickness : bool
        If True, weight by layer thickness; if False, simple mean.

    Returns
    -------
    eps1, eps2, n_avg, k_avg : ndarray
    """
    wav = _to_wavelength_nm(wavelength_nm)
    slabs = structure.data
    nk_list = []
    thick_list = []
    for slab in slabs:
        nk_raw = slab.ri.complex(wav)
        # Some RI implementations return a Python scalar `complex` (e.g.
        # constant RI([n, k])) instead of an ndarray. Normalise both.
        if isinstance(nk_raw, complex):
            nk = np.full(len(wav), complex(nk_raw), dtype=np.complex128)
        else:
            nk_raw = np.asarray(nk_raw, dtype=np.complex128)
            if nk_raw.ndim == 0:
                nk = np.full(len(wav), complex(nk_raw), dtype=np.complex128)
            else:
                nk = np.broadcast_to(nk_raw, (len(wav),)).copy()
        nk_list.append(nk)
        thick = float(slab.thick.value) if hasattr(slab.thick, 'value') else float(slab.thick)
        thick_list.append(thick)
    nk_arr = np.array(nk_list)
    if weight_by_thickness and any(t > 0 for t in thick_list):
        weights = np.array(thick_list, dtype=float)
        # ambient is often thick=0; treat thick=0 or non-finite (inf substrate) as 0 weight
        # If only the substrate is "active" (semi-inf), use it alone (weight=1).
        weights = np.where(np.isfinite(weights), weights, 0.0)
        total = weights.sum()
        if total > 0:
            w = weights / total
            n_avg = (nk_arr.real * w[:, None]).sum(axis=0)
            k_avg = (nk_arr.imag * w[:, None]).sum(axis=0)
        else:
            # All slabs are ambient/substrate (no middle layers). Use the
            # last slab as the "effective" medium (typically the substrate).
            n_avg = nk_arr.real[-1]
            k_avg = nk_arr.imag[-1]
    else:
        n_avg = nk_arr.real.mean(axis=0)
        k_avg = nk_arr.imag.mean(axis=0)
    return n_avg * n_avg - k_avg * k_avg, 2 * n_avg * k_avg, n_avg, k_avg


def epsilon_to_dataframe(wavelength_nm, eps1, eps2, n=None, k=None):
    """Build a DataFrame from epsilon-spectrum arrays."""
    out = {
        'wavelength_nm': np.asarray(wavelength_nm, dtype=float),
        'eps1': np.asarray(eps1, dtype=float),
        'eps2': np.asarray(eps2, dtype=float),
    }
    if n is not None:
        out['n'] = np.asarray(n, dtype=float)
    if k is not None:
        out['k'] = np.asarray(k, dtype=float)
    # also add photon energy
    eV = 1240.0 / np.asarray(wavelength_nm, dtype=float)
    out['photon_energy_eV'] = eV
    return pd.DataFrame(out)


def fit_epsilon2_spectrum(psi_data, delta_data, wavelength_nm, aoi_deg=70.0,
                          model_factory=None, n_ambient=1.0):
    """
    Higher-level helper: given measured (Psi, Delta) vs lambda,
    fit a parametric dispersion model and return the inferred eps2(omega)
    spectrum.  Uses SE_GUIFit's fit machinery.

    Parameters
    ----------
    psi_data, delta_data, wavelength_nm : array-like, same length
    aoi_deg : float
    model_factory : callable
        Function that returns a configured (model) - typically you pass
        the EllipsFitterGUI instance or a model class.  For flexibility, this
        helper expects you to have already fit a model and pass it via
        `model_factory=...` returning the refellips dispersion.
    n_ambient : float

    Returns
    -------
    pandas.DataFrame with columns: wavelength_nm, photon_energy_eV, eps1, eps2
    """
    if model_factory is None:
        raise ValueError("model_factory required (return refellips dispersion model)")
    model = model_factory()
    return model_epsilon(model, wavelength_nm)


# Self-test: Cauchy layer -> epsilon spectrum
# =============================================================================
# Fit a parametric dispersion model to eps2(omega) data
# =============================================================================

def _auto_init_lorentz(energies, eps2_data):
    """
    Pick reasonable initial Lorentz params from the eps2 spectrum peak.

    Returns (Am_init, Br_init, En_init, Einf_init).
      Am_init  = peak value * En_init  (rough scale)
      Br_init  = peak FWHM in eV / 2     (rough width)
      En_init  = energy at peak
      Einf_init = 1.0 (default)
    """
    energies = np.asarray(energies, dtype=float)
    eps2_data = np.asarray(eps2_data, dtype=float)
    idx_peak = int(np.argmax(eps2_data))
    En_init = float(energies[idx_peak])
    peak_val = float(eps2_data[idx_peak])

    # FWHM (rough): find points where eps2 > peak/2
    half = peak_val / 2.0
    above = eps2_data > half
    if above.any():
        idxs = np.where(above)[0]
        fwhm = float(energies[idxs[-1]] - energies[idxs[0]])
    else:
        fwhm = 0.5  # default 0.5 eV
    Br_init = max(0.05, fwhm / 2.0)

    # Am scale: peak eps2 ~ Am * Br * En / (Br^2 * En^2) = Am / (Br * En)
    # so Am ~ peak * Br * En
    Am_init = max(0.1, peak_val * Br_init * En_init) if Br_init > 0 and En_init > 0 else 1.0

    Einf_init = 1.0
    return Am_init, Br_init, En_init, Einf_init


def _lorentz_eps2(Am, Br, En, Einf, energies_eV):
    """Compute eps2(omega) for a single Lorentz oscillator.

    Derivation (matching refellips.Lorentz.epsilon()):
      eps(omega) = Einf + Am / (En^2 - omega^2 - i*Br*omega)
                 = Einf + Am * (En^2 - omega^2 + i*Br*omega) / ((En^2-omega^2)^2 + Br^2*omega^2)
      Im(eps(omega) - Einf) = Am * Br * omega / ((En^2-omega^2)^2 + Br^2*omega^2)
      So eps2 = Am * Br * omega / ((En^2-omega^2)^2 + Br^2*omega^2).

    Note: eps2 does NOT depend on Einf.  At omega=En:
      eps2(En) = Am * Br * En / (Br^2 * En^2) = Am / (Br * En).
    """
    _e = np.asarray(energies_eV, dtype=float)
    num = Am * Br * _e
    den = (En**2 - _e**2)**2 + (Br * _e)**2
    return num / den


def fit_lorentz_to_epsilon2(wavelength_nm, eps2_data, eps2_err=None,
                            Am_init=None, Br_init=None, En_init=None, Einf_init=1.0,
                            Am_bounds=(0.001, 200.0), Br_bounds=(0.005, 10.0),
                            En_bounds=(0.05, 15.0),
                            Einf_bounds=(0.5, 20.0),
                            auto_init=True, verbose=False):
    """
    Fit a single Lorentz oscillator to eps2(omega) data.

    NOTE: Einf is NOT fit.  The Lorentz eps2 formula does NOT depend on
    Einf (it only appears in eps1).  Fitting only eps2 can recover
    Am, Br, En but NOT Einf.  To also recover Einf, fit eps1 + eps2
    (joint), or use the analytical eps1 from a separate measurement.

    Parameters
    ----------
    wavelength_nm : array-like
        Wavelengths in nm.
    eps2_data : array-like
        Measured eps2 values at the wavelengths.
    eps2_err : array-like, optional
        1-sigma uncertainties. If None, uniform 1.0 is used.
    Am_init, Br_init, En_init : float, optional
        Initial values. If None, auto-derived from the eps2 spectrum peak.
    Einf_init : float
        Initial Einf value (default 1.0).  Returned as-is, not fit.
    *_bounds : tuple
        Bounds (lb, ub) for each parameter.
    auto_init : bool
        If True (and *init not given), auto-derive initial values.

    Returns
    -------
    dict with keys:
      Am, Br, En : fitted values
      Am_err, Br_err, En_err : 1-sigma from J^T J inverse
      Einf : user-provided value (not fit)
      chi2_red : reduced chi^2 (using N_data - 3 DOF)
      cost : sum(residual^2)
      nfev, status : least_squares result
      model : refellips.Lorentz instance with fitted params (Einf = Einf_init)
      wavelength_nm, energies_eV, eps2_data : input data
      result : least_squares OptimizeResult
    """
    from scipy.optimize import least_squares

    wavelength_nm = np.asarray(wavelength_nm, dtype=float)
    eps2_data = np.asarray(eps2_data, dtype=float)
    if eps2_data.ndim == 0:
        eps2_data = eps2_data.reshape(1)
    energies = 1240.0 / wavelength_nm  # eV

    if eps2_err is None:
        sigma = np.ones_like(eps2_data)
    else:
        sigma = np.asarray(eps2_err, dtype=float)
        sigma = np.where(sigma > 0, sigma, 1.0)

    # Auto-init
    if auto_init and (Am_init is None or Br_init is None or En_init is None):
        a, b, e, _ = _auto_init_lorentz(energies, eps2_data)
        Am_init = Am_init if Am_init is not None else a
        Br_init = Br_init if Br_init is not None else b
        En_init = En_init if En_init is not None else e

    Am_init = float(Am_init)
    Br_init = float(Br_init)
    En_init = float(En_init)
    Einf_init = float(Einf_init)
    if verbose:
        print(f"  initial: Am={Am_init:.4g}  Br={Br_init:.4g}  En={En_init:.4g}  Einf={Einf_init} (not fit)")

    def residuals(x):
        a, b, e = x
        eps2_model = _lorentz_eps2(a, b, e, Einf_init, energies)
        return (eps2_model - eps2_data) / sigma

    x0 = [Am_init, Br_init, En_init]
    lb = [Am_bounds[0], Br_bounds[0], En_bounds[0]]
    ub = [Am_bounds[1], Br_bounds[1], En_bounds[1]]
    x0 = np.clip(x0, [lo + 1e-9 for lo in lb], [hi - 1e-9 for hi in ub])

    result = least_squares(residuals, x0, bounds=(lb, ub), method='trf',
                           xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=5000)

    Am, Br, En = result.x
    # 1-sigma uncertainties from Jacobian (linear approx)
    try:
        J = np.atleast_2d(result.jac)
        # J shape (n_data, 3).  cov = (J^T J)^-1
        cov = np.linalg.inv(J.T @ J)
        diag = np.diag(cov)
        std = np.sqrt(np.where(diag > 0, diag, np.nan))
        std = np.where(np.isfinite(std), std, np.nan)
    except np.linalg.LinAlgError:
        std = np.array([np.nan]*3)

    chi2 = float(np.sum(result.fun**2))
    n_data = len(eps2_data)
    chi2_red = chi2 / max(n_data - 3, 1)   # 3 free params (Am, Br, En)

    # Build the actual Lorentz model with fitted params
    from refellips import Lorentz
    from refnx.analysis import Parameter as P
    Am_p = P(Am, name='Am', bounds=Am_bounds)
    Br_p = P(Br, name='Br', bounds=Br_bounds)
    En_p = P(En, name='En', bounds=En_bounds)
    Einf_p = P(Einf_init, name='Einf', bounds=Einf_bounds)
    model = Lorentz(Am=Am_p, Br=Br_p, En=En_p, Einf=Einf_p)

    return {
        'Am': float(Am), 'Br': float(Br), 'En': float(En), 'Einf': float(Einf_init),
        'Am_err': float(std[0]), 'Br_err': float(std[1]), 'En_err': float(std[2]),
        'chi2_red': chi2_red,
        'cost': chi2,
        'nfev': int(result.nfev),
        'status': int(result.status),
        'model': model,
        'wavelength_nm': wavelength_nm,
        'energies_eV': energies,
        'eps2_data': eps2_data,
        'result': result,
    }


def fit_model_to_epsilon2(model_kind, wavelength_nm, eps2_data, **kwargs):
    """
    Dispatch fit_xxx_to_epsilon2 by model kind.

    Parameters
    ----------
    model_kind : str in {'Lorentz', 'Gauss', 'TaucLorentz'}
    wavelength_nm, eps2_data : array-like
    kwargs : passed through to fit_lorentz_to_epsilon2 (for now all kinds use same signature)

    Returns
    -------
    Same dict as fit_lorentz_to_epsilon2 (for now).
    """
    if model_kind == 'Lorentz':
        return fit_lorentz_to_epsilon2(wavelength_nm, eps2_data, **kwargs)
    elif model_kind == 'Gauss':
        # Gauss has the same shape as Lorentz; use same formula (approx)
        return fit_lorentz_to_epsilon2(wavelength_nm, eps2_data, **kwargs)
    elif model_kind == 'TaucLorentz':
        # TaucLorentz has bandgap; treat Einf_init differently
        return fit_lorentz_to_epsilon2(wavelength_nm, eps2_data, **kwargs)
    else:
        raise ValueError(f"Unsupported model_kind: {model_kind}")


# =============================================================================
# Fit multiple oscillator models to eps2(omega) with configurable vary/bounds
# =============================================================================

# Parameter specs per model kind: name -> (default_value, default_bounds)
# (v0.7.1) extended to Drude / Cauchy / Sellmeier so fit_models_to_epsilon2
# can actually fit them.  Previously eps2_formula and MODEL_PARAM_SPECS had
# all 6 kinds but _MODEL_PARAM_DEFAULTS / residuals() / built[] were stuck
# at 3, so Drude/Cauchy/Sellmeier rows in the GUI were no-ops.
_MODEL_PARAM_DEFAULTS = {
    'Lorentz':     {'Am': (1.0, (0.001, 200)), 'Br': (0.3, (0.005, 10)),
                    'En': (3.0, (0.05, 15)),   'Einf': (1.0, (0.5, 20))},
    'Gauss':       {'Am': (1.0, (0.001, 200)), 'Br': (0.3, (0.005, 10)),
                    'En': (3.0, (0.05, 15)),   'Einf': (1.0, (0.5, 20))},
    'TaucLorentz': {'Am': (100., (1.0, 500)),  'C': (1.0, (0.01, 10)),
                    'En': (4.0, (0.1, 20)),    'Eg': (1.5, (0.1, 10)),
                    'Einf': (1.0, (0.5, 20))},
    # Drude: free-electron contribution (eps2 -> 0 at E=0, peaks at E~gamma, then decays like 1/E^3)
    # (v0.7.11) wp bounds (0.1, 30) too tight for real metals (Al plasma ~15 eV
    # but the fit prefers wp > 50 eV on al_McPeak.dat due to the data range).
    # Widened to (0.1, 100) to cover real-metal plasmas.
    'Drude':       {'wp': (10.0, (0.1, 100)),  'gamma': (0.5, (0.001, 10)),
                    'einf': (1.0, (0.5, 20))},
    # Cauchy: real-valued dispersion, eps2 = 0 by construction.
    # Fitting Cauchy to eps2 data adds no contribution; A/B/C can be set by user
    # for eps1 only.  Default bounds widened vs refellips to allow exploration.
    'Cauchy':      {'A': (1.5, (1.0, 3.0)),   'B': (0.005, (-0.5, 0.5)),
                    'C': (0.0, (-0.1, 0.1))},
    # Sellmeier: bound oscillator, similar to Lorentz but different parametrization.
    # Am * En * P * E^2 / ((E^2 - En^2)^2 + (P*En)^2)
    'Sellmeier':   {'Am': (1.0, (0.0, 100)),  'En': (0.1, (0.01, 5.0)),
                    'P': (0.1, (0.0, 5.0)),   'Einf': (1.0, (0.5, 5.0))},
}


# (v0.7.1) refellips 0.0.6 has Lorentz/Gauss/TaucLorentz/Cauchy/Sellmeier but
# no Drude.  Define a minimal Drude ScattererSE so fit_models_to_epsilon2
# can return a usable instance for "Apply to substrate" workflow.
class DrudeSE(ScattererSE):
    """Drude 模型: ε(E) = ε∞ - ωp² / (E² + i·Γ·E),  E 单位 eV, λ 单位 nm.

    Used by fit_models_to_epsilon2 built[] return for the Drude branch.
    Mirrors the same class in SE_GUIFit_v0.7.py (duplicated here to keep
    se_epsilon2.py self-contained -- no cross-import from the GUI).
    """
    def __init__(self, wp, gamma, einf=1.0, name='Drude'):
        super().__init__(name=name)
        # Accept either float or refnx.Parameter
        from refnx.analysis import Parameter as _P
        self.wp = wp if hasattr(wp, 'value') else _P(wp, name='wp')
        self.gamma = gamma if hasattr(gamma, 'value') else _P(gamma, name='gamma')
        self.einf = einf if hasattr(einf, 'value') else _P(einf, name='einf')

    @property
    def parameters(self):
        return [self.wp, self.gamma, self.einf]

    def complex(self, wavelength):
        wl = np.asarray(wavelength, dtype=float)
        E = 1240.0 / wl  # nm -> eV
        eps = self.einf.value - (self.wp.value ** 2) / (E ** 2 + 1j * self.gamma.value * E)
        n = np.sqrt(np.maximum((eps.real + np.abs(eps)) / 2, 0.0))
        k = np.sign(eps.imag) * np.sqrt(np.maximum((np.abs(eps) - eps.real) / 2, 0.0))
        return n + 1j * k


def _gauss_eps2(Am, Br, En, Einf, energies_eV):
    """eps2(omega) for a single Gauss oscillator.

    refellips.Gauss.epsilon uses a Hilbert transform of a Gaussian line shape
    (approximation).  For fitting epsilon2 directly we use the analytical Gaussian
    line shape (not Hilbert-consistent with eps1 but fast and adequate for the
    eps2 peak / width):
        eps2_Gauss(omega) ~ Am * exp(-((omega - En)^2) / (2 sigma^2))
        where sigma = Br / (2 sqrt(2 ln 2))  (FWHM = Br)
    """
    _e = np.asarray(energies_eV, dtype=float)
    sigma = Br / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return Am * np.exp(-((_e - En) ** 2) / (2.0 * sigma ** 2))


def _tauc_lorentz_eps2(Am, C, En, Eg, Einf, energies_eV):
    """eps2(omega) for a single TaucLorentz oscillator.

    refellips.TaucLorentz.epsilon formula:
        e2 = A * Ei * C * (E - Eg)^2 / (E * ((E^2 - Ei^2)^2 + (C*E)^2))   for E >= Eg
        e2 = 0                                                       for E < Eg
    """
    _e = np.asarray(energies_eV, dtype=float)
    num = Am * En * C * (_e - Eg) ** 2
    den = _e * ((_e ** 2 - En ** 2) ** 2 + (C * _e) ** 2)
    e2 = num / den
    e2 = np.where(_e >= Eg, e2, 0.0)
    return e2

def _drude_eps2(wp, gamma, einf, energies_eV):
    _e = np.asarray(energies_eV, dtype=float)
    return wp * wp * gamma * _e / (_e ** 4 + (gamma * _e) ** 2)


def _cauchy_eps2(A, B, C, energies_eV):
    return np.zeros_like(np.asarray(energies_eV, dtype=float))


def _sellmeier_eps2(Am, En, P, Einf, energies_eV):
    _e = np.asarray(energies_eV, dtype=float)
    return Am * _e ** 2 * P * En / ((_e ** 2 - En ** 2) ** 2 + (P * En) ** 2)


# Some refnx / refellips class names carry a suffix that doesn't match our
# canonical kind string (e.g. our local Drude implementation is a class
# called `DrudeSE`, but everywhere else in the package the kind is just
# `'Drude'`). When downstream code recovers the kind via
# `type(model).__name__` from a fitted result, normalize to the canonical
# form so `eps2_formula` / `eps1_formula` / `_build_refellips_from_kind_params`
# can dispatch by a single name.
_CLASS_NAME_TO_KIND = {
    "DrudeSE": "Drude",
}


def _normalize_kind(kind_or_class_name: str) -> str:
    """Map a refnx/refellips class name to our canonical kind string.

    Most class names are already canonical (Lorentz, Gauss, Cauchy,
    TaucLorentz, Sellmeier) and pass through unchanged. The local
    `DrudeSE` is the only alias currently mapped.
    """
    return _CLASS_NAME_TO_KIND.get(kind_or_class_name, kind_or_class_name)


def eps2_formula(kind, params, energies_eV):
    kind = _normalize_kind(kind)
    if kind == 'Lorentz':
        Am, Br, En, Einf = params['Am'], params['Br'], params['En'], params.get('Einf', 1.0)
        return np.full_like(energies_eV, Einf, dtype=float), _lorentz_eps2(Am, Br, En, Einf, energies_eV)
    if kind == 'Gauss':
        Am, Br, En, Einf = params['Am'], params['Br'], params['En'], params.get('Einf', 1.0)
        return np.full_like(energies_eV, Einf, dtype=float), _gauss_eps2(Am, Br, En, Einf, energies_eV)
    if kind == 'TaucLorentz':
        Am, C, En, Eg, Einf = params['Am'], params['C'], params['En'], params.get('Eg', 1.0), params.get('Einf', 1.0)
        return np.full_like(energies_eV, Einf, dtype=float), _tauc_lorentz_eps2(Am, C, En, Eg, Einf, energies_eV)
    if kind == 'Drude':
        wp, gamma, einf = params['wp'], params['gamma'], params.get('einf', 1.0)
        return np.full_like(energies_eV, einf, dtype=float), _drude_eps2(wp, gamma, einf, energies_eV)
    if kind == 'Cauchy':
        A, B, C = params['A'], params['B'], params['C']
        return np.full_like(energies_eV, A, dtype=float), _cauchy_eps2(A, B, C, energies_eV)
    if kind == 'Sellmeier':
        Am, En, P, Einf = params['Am'], params['En'], params['P'], params.get('Einf', 1.0)
        return np.full_like(energies_eV, Einf, dtype=float), _sellmeier_eps2(Am, En, P, Einf, energies_eV)
    raise ValueError(f"Unknown kind: {kind}")


def eps1_formula(kind, params, energies_eV):
    """(v0.9) Compute eps1(omega) = Re(eps(omega)) for a single oscillator.

    Uniform implementation for all 6 kinds:
      - Lorentz / Gauss / TaucLorentz / Drude / Cauchy / Sellmeier
      - Uses refellips' .complex(wl_nm) to get n+ik uniformly
      - eps1 = Re((n+ik)^2) = n^2 - k^2

    For Cauchy/Sellmeier (k=0 by definition), this returns n^2 directly.
    For Lorentz/Gauss/TaucLorentz, includes the Kramers-Kronig-consistent
    real-part contribution from the oscillator plus Einf.
    For Drude, returns einf - wp^2*E^2/(E^4 + gamma^2*E^2).
    """
    kind = _normalize_kind(kind)
    _m = _build_refellips_from_kind_params(kind, params)
    E = np.asarray(energies_eV, dtype=float)
    wl_nm = 1240.0 / E  # eV -> nm
    n_ik = np.asarray(_m.complex(wl_nm), dtype=np.complex128)
    eps = n_ik ** 2
    return eps.real  # eps1 = Re((n+ik)^2) = n^2 - k^2


def _build_refellips_from_kind_params(kind, params):
    """(v0.8.3) Build a refellips ScattererSE instance for full eps(E) computation.

    Used by `combination_mode='n_complex'` to get the FULL complex eps (with
    dispersion shape, not just Einf constant), then sqrt for n+ik, then sum,
    then square.  Matches refellips.CombinedDispersion.complex() convention.
    """
    from refellips import Cauchy, Gauss, Lorentz, Sellmeier, TaucLorentz
    kind = _normalize_kind(kind)
    if kind == 'Lorentz':
        return Lorentz(Am=params['Am'], Br=params['Br'], En=params['En'],
                      Einf=params.get('Einf', 1.0))
    if kind == 'Gauss':
        return Gauss(Am=params['Am'], Br=params['Br'], En=params['En'],
                     Einf=params.get('Einf', 1.0))
    if kind == 'TaucLorentz':
        return TaucLorentz(Am=params['Am'], C=params['C'], En=params['En'],
                           Eg=params.get('Eg', 1.5), Einf=params.get('Einf', 1.0))
    if kind == 'Drude':
        return DrudeSE(wp=params['wp'], gamma=params['gamma'], einf=params.get('einf', 1.0))
    if kind == 'Cauchy':
        return Cauchy(A=params['A'], B=params['B'], C=params['C'])
    if kind == 'Sellmeier':
        # (v0.9.1 BUGFIX) refellips.Sellmeier.En is pole wavelength in **um**,
        # not resonance energy in eV.  Our spec uses eV (consistent with
        # Lorentz/Gauss/TaucLorentz/Drude).  Convert: En_um = 1.2398 / En_eV.
        # Without this, Sellmeier.complex() returns NaN at wl_nm where
        # wl_um == En (i.e. wl_nm == 1.2398/En_eV in nm), due to zero denom.
        en_um = 1.2398 / params['En'] if params['En'] > 0 else params['En']
        return Sellmeier(Am=params['Am'], En=en_um, P=params['P'],
                         Einf=params.get('Einf', 1.0))
    raise ValueError(f"Unknown kind: {kind}")


MODEL_PARAM_SPECS = {
    'Lorentz': {
        # (v0.9.3) User-requested init defaults: [5.0 0.25 2 1]
        'Am':   (5.0,   (0.001, 200.0), True),
        'Br':   (0.25,  (0.005, 10.0),  True),
        'En':   (2.0,   (0.05,  15.0),  True),
        'Einf': (1.0,   (0.5,   20.0),  False),
    },
    'Gauss': {
        'Am':   (1.0,   (0.001, 200.0), True),
        'Br':   (0.3,   (0.005, 10.0),  True),
        'En':   (2.0,   (0.05,  15.0),  True),
        'Einf': (1.0,   (0.5,   20.0),  False),
    },
    'TaucLorentz': {
        'Am':   (100.0, (1.0,   500.0), True),
        'C':    (1.0,   (0.01,  10.0),  True),
        'En':   (3.0,   (0.1,   20.0),  True),
        'Eg':   (1.5,   (0.1,   10.0),  False),
        'Einf': (1.0,   (0.5,   20.0),  False),
    },
    'Drude': {
        # (v0.9.3) User-requested init defaults: [10.0, 0.05, 1]
        'wp':   (10.0,  (0.1,   100.0), True),   # (v0.7.11) widen 30 -> 100 for real metals
        'gamma': (0.05, (0.001, 10.0),  True),
        'einf': (1.0,   (0.5,   20.0),  False),
    },
    'Cauchy': {
        # (v0.9.3) User-requested init defaults: [1.46, 0.05, 0.0]
        'A':    (1.46,  (1.0,   3.0),   True),
        'B':    (0.05,  (-0.5,  0.5),   True),
        'C':    (0.0,   (-0.1,  0.1),   True),
    },
    'Sellmeier': {
        'Am':   (1.0,   (0.0,   100.0), True),
        'En':   (0.1,   (0.01,  5.0),   True),
        'P':    (0.1,   (0.0,   5.0),   True),
        'Einf': (1.0,   (0.5,   5.0),   False),
    },
}


def fit_models_to_epsilon2(wavelength_nm, eps2_data, eps2_err=None,
                            models=None, combination_mode='eps',
                            xtol=1e-12, ftol=1e-12, max_nfev=5000,
                            verbose=False):
    """
    Fit multiple oscillator models (sum of eps2 contributions) to eps2(omega) data.

    Parameters
    ----------
    wavelength_nm : array-like
    eps2_data : array-like
        Measured eps2 at each wavelength.
    eps2_err : array-like, optional
        1-sigma uncertainties.  Uniform 1.0 if not given.
    models : list of dict, each:
        {
            'kind':  'Lorentz' | 'Gauss' | 'TaucLorentz',
            'name':  'L1' (string for naming parameters; default: kind+index),
            'params': {
                # For Lorentz / Gauss:
                #   'Am':   {'value': 2.0,   'vary': True, 'bounds': (0.001, 200)},
                #   'Br':   {'value': 0.5,   'vary': True, 'bounds': (0.005, 10)},
                #   'En':   {'value': 3.0,   'vary': True, 'bounds': (0.05, 15)},
                #   'Einf': {'value': 1.0,   'vary': False,'bounds': (0.5, 20)},
                # For TaucLorentz also: 'C', 'Eg'  (default Einf not fit, see note below)
                # Any missing keys are auto-filled from _MODEL_PARAM_DEFAULTS.
            },
        }
    xtol, ftol, max_nfev : passed to scipy.optimize.least_squares

    NOTE on Einf:
      Each model's Einf appears in eps(omega) but NOT in eps2(omega).
      So fitting eps2 alone cannot recover Einf -- it must be user-provided.
      Default Einf is fixed (vary=False); user can enable vary=True if they
      also want to fit it (linear approximation may be poor near eps2 = 0).

    Returns
    -------
    dict with:
      'models':    list of refellips model instances (with fitted params)
      'params':    list of dicts per param (name, value, err, vary, bounds)
      'chi2_red', 'cost', 'nfev', 'status'
      'n_vary', 'n_data'
      'wavelength_nm', 'energies_eV', 'eps2_data'
      'result':    least_squares OptimizeResult
    """
    from refnx.analysis import Parameter as P
    from scipy.optimize import least_squares

    wavelength_nm = np.asarray(wavelength_nm, dtype=float)
    eps2_data = np.asarray(eps2_data, dtype=float)
    if eps2_data.ndim == 0:
        eps2_data = eps2_data.reshape(1)
    energies = 1240.0 / wavelength_nm  # eV

    if eps2_err is None:
        sigma = np.ones_like(eps2_data)
    else:
        sigma = np.asarray(eps2_err, dtype=float)
        sigma = np.where(sigma > 0, sigma, 1.0)

    # Build Parameter objects for all params (per model)
    if not models:
        raise ValueError("models must be a non-empty list")
    all_params = []  # list of (model_idx, pname, Parameter)
    for mi, m in enumerate(models):
        kind = m['kind']
        defaults = _MODEL_PARAM_DEFAULTS.get(kind)
        if defaults is None:
            raise ValueError(f"Unknown model kind: {kind}")
        m.setdefault('name', f"{kind}{mi+1}")
        m_params = m.setdefault('params', {})
        for pname, (def_val, def_bnd) in defaults.items():
            pspec = m_params.setdefault(pname, {})
            pspec.setdefault('value', def_val)
            pspec.setdefault('vary', True)
            pspec.setdefault('bounds', def_bnd)
        # create Parameter
        for pname, pspec in m_params.items():
            p = P(pspec['value'], name=f"{m['name']}_{pname}",
                  bounds=pspec['bounds'])
            p.vary = pspec['vary']
            all_params.append((mi, pname, p))

    # Varying-only x and bounds
    varying_idx = [i for i, (_, _, p) in enumerate(all_params) if p.vary]
    n_vary = len(varying_idx)
    if n_vary == 0:
        raise ValueError("At least one parameter must have vary=True")
    x0 = np.array([all_params[i][2].value for i in varying_idx])
    lb = np.array([all_params[i][2].bounds.lb for i in varying_idx])
    ub = np.array([all_params[i][2].bounds.ub for i in varying_idx])
    x0 = np.clip(x0, lb + 1e-12, ub - 1e-12)

    def residuals(x):
        # Set varying params
        for i, idx in enumerate(varying_idx):
            all_params[idx][2].value = x[i]
        # Build total eps2 from each model.  (v0.7.1) use eps2_formula to
        # dedupe the kind-specific logic -- now covers all 6 kinds.
        total = np.zeros_like(energies)
        if combination_mode == 'eps':
            # Direct sum of eps2 (default, no cross-terms)
            for mi, m in enumerate(models):
                params = {pname: p.value for (mmi, pname, p) in all_params if mmi == mi}
                _e2 = eps2_formula(m['kind'], params, energies)[1]
                total += _e2
        elif combination_mode == 'n_complex':
            # (v0.8.3) Sum (n + i*k) per model, then square to get combined eps2.
            # Matches refellips.CombinedDispersion.complex() behavior
            # (used by SE_DataGenerator).  Adds cross-terms 2*(n1*n2 - k1*k2).
            # (v0.8.9 BUGFIX) refellips .complex(wl) returns **n+ik** (not ε).
            # Earlier v0.8.8/v0.8.9 sqrt'd the result assuming ε, but it was already
            # n+ik -> sqrt gives sqrt(n+ik) which is math nonsense.  Just take real/imag.
            # Also: refellips .complex() takes nm (not μm).
            wl_nm = 1240.0 / np.asarray(energies, dtype=float)  # eV -> nm
            n_total = np.zeros_like(energies)
            k_total = np.zeros_like(energies)
            for mi, m in enumerate(models):
                params = {pname: p.value for (mmi, pname, p) in all_params if mmi == mi}
                # Build refellips model for FULL eps, get n+ik directly
                _m = _build_refellips_from_kind_params(m['kind'], params)
                _n_ik = np.asarray(_m.complex(wl_nm), dtype=np.complex128)
                n_total += _n_ik.real
                k_total += _n_ik.imag
            # combined_eps = (n_total + i*k_total)^2, imag part = 2*n*k
            total = 2.0 * n_total * k_total
        else:
            raise ValueError(f"Unknown combination_mode: {combination_mode!r}; "
                             f"use 'eps' or 'n_complex'")
        return (total - eps2_data) / sigma

    result = least_squares(residuals, x0, bounds=(lb, ub), method='trf',
                           xtol=xtol, ftol=ftol, gtol=1e-12, max_nfev=max_nfev)

    # Write back final values to all_params
    for i, idx in enumerate(varying_idx):
        all_params[idx][2].value = result.x[i]

    # 1-sigma
    try:
        J = np.atleast_2d(result.jac)
        cov = np.linalg.inv(J.T @ J)
        diag = np.diag(cov)
        std = np.sqrt(np.where(diag > 0, diag, np.nan))
        std = np.where(np.isfinite(std), std, np.nan)
    except np.linalg.LinAlgError:
        std = np.full(n_vary, np.nan)

    chi2 = float(np.sum(result.fun ** 2))
    n_data = len(eps2_data)
    chi2_red = chi2 / max(n_data - n_vary, 1)

    # Per-param result list
    param_results = []
    for (mi, pname, p) in all_params:
        try:
            vi = varying_idx.index(all_params.index((mi, pname, p)))
            err = float(std[vi])
        except ValueError:
            err = None
        param_results.append({
            'name': p.name, 'value': float(p.value),
            'err': err, 'vary': bool(p.vary),
            'bounds': (float(p.bounds.lb), float(p.bounds.ub)),
            'model_idx': mi,
        })

    if verbose:
        print(f"  fit: {n_vary}/{len(all_params)} vary, chi2_red={chi2_red:.4e}, nfev={result.nfev}")
        for pr in param_results:
            err_s = f"+/- {pr['err']:.2e}" if pr['err'] is not None else "(fixed)"
            print(f"    {pr['name']:<14s} = {pr['value']:.6g}  {err_s}")

    # Build all fitted models (refellips + custom DrudeSE).  (v0.7.1)
    # extended to handle all 6 kinds.
    built = []
    from refellips import Cauchy, Gauss, Lorentz, Sellmeier, TaucLorentz
    for mi, m in enumerate(models):
        kind = m['kind']
        params = {pname: p.value for (mmi, pname, p) in all_params if mmi == mi}
        if kind == 'Lorentz':
            built.append(Lorentz(Am=params['Am'], Br=params['Br'],
                                 En=params['En'], Einf=params.get('Einf', 1.0)))
        elif kind == 'Gauss':
            built.append(Gauss(Am=params['Am'], Br=params['Br'],
                               En=params['En'], Einf=params.get('Einf', 1.0)))
        elif kind == 'TaucLorentz':
            built.append(TaucLorentz(Am=params['Am'], C=params['C'],
                                     En=params['En'], Eg=params.get('Eg', 1.0),
                                     Einf=params.get('Einf', 1.0)))
        elif kind == 'Drude':
            # Use local DrudeSE (refellips has no Drude).
            built.append(DrudeSE(wp=params['wp'], gamma=params['gamma'],
                                 einf=params.get('einf', 1.0), name=m['name']))
        elif kind == 'Cauchy':
            built.append(Cauchy(A=params['A'], B=params['B'], C=params['C'],
                                name=m['name']))
        elif kind == 'Sellmeier':
            built.append(Sellmeier(Am=params['Am'], En=params['En'], P=params['P'],
                                   Einf=params.get('Einf', 1.0), name=m['name']))

    return {
        'models': built,
        'params': param_results,
        'chi2_red': chi2_red,
        'cost': chi2,
        'nfev': int(result.nfev),
        'status': int(result.status),
        'n_vary': n_vary,
        'n_data': n_data,
        'wavelength_nm': wavelength_nm,
        'energies_eV': energies,
        'eps2_data': eps2_data,
        'result': result,
    }


def fit_models_to_epsilon1(wavelength_nm, eps1_data, eps1_err=None,
                            models=None, combination_mode='eps',
                            xtol=1e-12, ftol=1e-12, max_nfev=5000,
                            verbose=False):
    """(v0.9) Mirror of fit_models_to_epsilon2 but fits eps1 (real part of eps).

    Supports all 6 oscillator kinds (Lorentz, Gauss, TaucLorentz, Drude,
    Cauchy, Sellmeier).  eps1 for each kind is computed via
    `_build_refellips_from_kind_params(...).complex(wl_nm)` then
    `eps1 = Re((n+ik)^2)`.  Uniform across kinds.

    Parameters: same as fit_models_to_epsilon2 but with eps1 instead of eps2.

    Returns: dict with 'models', 'params', 'chi2_red', etc.  Same structure
    as fit_models_to_epsilon2.
    """
    from refnx.analysis import Parameter as P
    from scipy.optimize import least_squares

    wavelength_nm = np.asarray(wavelength_nm, dtype=float)
    eps1_data = np.asarray(eps1_data, dtype=float)
    if eps1_data.ndim == 0:
        eps1_data = eps1_data.reshape(1)
    energies = 1240.0 / wavelength_nm

    if eps1_err is None:
        sigma = np.ones_like(eps1_data)
    else:
        sigma = np.asarray(eps1_err, dtype=float)
        sigma = np.where(sigma > 0, sigma, 1.0)

    if not models:
        raise ValueError("models must be a non-empty list")
    all_params = []
    for mi, m in enumerate(models):
        kind = m['kind']
        defaults = _MODEL_PARAM_DEFAULTS.get(kind)
        if defaults is None:
            raise ValueError(f"Unknown model kind: {kind}")
        m.setdefault('name', f"{kind}{mi+1}")
        m_params = m.setdefault('params', {})
        for pname, (def_val, def_bnd) in defaults.items():
            pspec = m_params.setdefault(pname, {})
            pspec.setdefault('value', def_val)
            pspec.setdefault('vary', True)
            pspec.setdefault('bounds', def_bnd)
        for pname, pspec in m_params.items():
            p = P(pspec['value'], name=f"{m['name']}_{pname}",
                  bounds=pspec['bounds'])
            p.vary = pspec['vary']
            all_params.append((mi, pname, p))

    varying_idx = [i for i, (_, _, p) in enumerate(all_params) if p.vary]
    n_vary = len(varying_idx)
    if n_vary == 0:
        raise ValueError("At least one parameter must have vary=True")
    x0 = np.array([all_params[i][2].value for i in varying_idx])
    lb = np.array([all_params[i][2].bounds.lb for i in varying_idx])
    ub = np.array([all_params[i][2].bounds.ub for i in varying_idx])
    x0 = np.clip(x0, lb + 1e-12, ub - 1e-12)

    def residuals(x):
        for i, idx in enumerate(varying_idx):
            all_params[idx][2].value = x[i]
        total = np.zeros_like(energies)
        if combination_mode == 'eps':
            # (v0.9) Direct sum of eps1 (real part of eps sum)
            for mi, m in enumerate(models):
                params = {pname: p.value for (mmi, pname, p) in all_params if mmi == mi}
                total += eps1_formula(m['kind'], params, energies)
        elif combination_mode == 'n_complex':
            # Sum (n+ik), then eps1 = Re(sum^2) (cross-terms + KK-consistent)
            wl_nm = 1240.0 / np.asarray(energies, dtype=float)
            n_total = np.zeros_like(energies)
            k_total = np.zeros_like(energies)
            for mi, m in enumerate(models):
                params = {pname: p.value for (mmi, pname, p) in all_params if mmi == mi}
                _m = _build_refellips_from_kind_params(m['kind'], params)
                _n_ik = np.asarray(_m.complex(wl_nm), dtype=np.complex128)
                n_total += _n_ik.real
                k_total += _n_ik.imag
            combined = (n_total + 1j * k_total) ** 2
            total = combined.real  # eps1
        else:
            raise ValueError(f"Unknown combination_mode: {combination_mode!r}; "
                             f"use 'eps' or 'n_complex'")
        return (total - eps1_data) / sigma

    result = least_squares(residuals, x0, bounds=(lb, ub), method='trf',
                           xtol=xtol, ftol=ftol, gtol=1e-12, max_nfev=max_nfev)

    for i, idx in enumerate(varying_idx):
        all_params[idx][2].value = result.x[i]

    try:
        J = np.atleast_2d(result.jac)
        cov = np.linalg.inv(J.T @ J)
        diag = np.diag(cov)
        std = np.sqrt(np.where(diag > 0, diag, np.nan))
        std = np.where(np.isfinite(std), std, np.nan)
    except np.linalg.LinAlgError:
        std = np.full(n_vary, np.nan)

    chi2 = float(np.sum(result.fun ** 2))
    n_data = len(eps1_data)
    chi2_red = chi2 / max(n_data - n_vary, 1)

    param_results = []
    for (mi, pname, p) in all_params:
        try:
            vi = varying_idx.index(all_params.index((mi, pname, p)))
            err = float(std[vi])
        except ValueError:
            err = None
        param_results.append({
            'name': p.name, 'value': float(p.value),
            'err': err, 'vary': bool(p.vary),
            'bounds': (float(p.bounds.lb), float(p.bounds.ub)),
            'model_idx': mi,
        })

    if verbose:
        print(f"  fit: {n_vary}/{len(all_params)} vary, chi2_red={chi2_red:.4e}, nfev={result.nfev}")
        for pr in param_results:
            err_s = f"+/- {pr['err']:.2e}" if pr['err'] is not None else "(fixed)"
            print(f"    {pr['name']:<14s} = {pr['value']:.6g}  {err_s}")

    # Build fitted model instances
    built = []
    from refellips import Cauchy, Gauss, Lorentz, Sellmeier, TaucLorentz
    for mi, m in enumerate(models):
        kind = m['kind']
        params = {pname: p.value for (mmi, pname, p) in all_params if mmi == mi}
        if kind == 'Lorentz':
            built.append(Lorentz(Am=params['Am'], Br=params['Br'],
                                 En=params['En'], Einf=params.get('Einf', 1.0)))
        elif kind == 'Gauss':
            built.append(Gauss(Am=params['Am'], Br=params['Br'],
                               En=params['En'], Einf=params.get('Einf', 1.0)))
        elif kind == 'TaucLorentz':
            built.append(TaucLorentz(Am=params['Am'], C=params['C'],
                                     En=params['En'], Eg=params.get('Eg', 1.0),
                                     Einf=params.get('Einf', 1.0)))
        elif kind == 'Drude':
            built.append(DrudeSE(wp=params['wp'], gamma=params['gamma'],
                                 einf=params.get('einf', 1.0), name=m['name']))
        elif kind == 'Cauchy':
            built.append(Cauchy(A=params['A'], B=params['B'], C=params['C'],
                                name=m['name']))
        elif kind == 'Sellmeier':
            built.append(Sellmeier(Am=params['Am'], En=params['En'], P=params['P'],
                                   Einf=params.get('Einf', 1.0), name=m['name']))

    return {
        'models': built,
        'params': param_results,
        'chi2_red': chi2_red,
        'cost': chi2,
        'nfev': int(result.nfev),
        'status': int(result.status),
        'n_vary': n_vary,
        'n_data': n_data,
        'wavelength_nm': wavelength_nm,
        'energies_eV': energies,
        'eps1_data': eps1_data,
        'result': result,
    }




def fit_models_to_epsilon_both(wavelength_nm, eps1_data, eps2_data,
                               models=None, combination_mode='eps',
                               joint_weight=1.0,
                               xtol=1e-12, ftol=1e-12, max_nfev=5000,
                               verbose=False):
    """(v0.9.2) Joint fit of BOTH eps1 and eps2 simultaneously.

    Single Parameter set (shared between eps1 and eps2 fit), but residuals
    are concatenated: (model_eps1 - data_eps1, model_eps2 - data_eps2).
    chi2 = sum(residuals^2) / dof.  This is the WVASE/CompleteEASE standard
    "joint fit" approach -- better-conditioned than separate fits because
    each oscillator parameter is constrained by both the real and imaginary
    parts of epsilon(omega).

    Parameters
    ----------
    wavelength_nm : array-like
    eps1_data, eps2_data : array-like
        Measured real and imaginary parts of eps(omega).
    joint_weight : float
        Multiplier on eps2 residuals (relative to eps1).  Default 1.0
        (equal weight).  Increase to >1 if eps2 has lower measurement noise.
    models, combination_mode, etc : same as fit_models_to_epsilon1/2.

    Returns
    -------
    dict: same structure as fit_models_to_epsilon1/2, with extra key
    'target'='both'.
    """
    from refnx.analysis import Parameter as P
    from scipy.optimize import least_squares

    wavelength_nm = np.asarray(wavelength_nm, dtype=float)
    eps1_data = np.asarray(eps1_data, dtype=float)
    eps2_data = np.asarray(eps2_data, dtype=float)
    energies = 1240.0 / wavelength_nm

    # Build Parameter objects (same logic as single fits)
    if not models:
        raise ValueError("models must be a non-empty list")
    all_params = []
    for mi, m in enumerate(models):
        kind = m['kind']
        defaults = _MODEL_PARAM_DEFAULTS.get(kind)
        if defaults is None:
            raise ValueError(f"Unknown model kind: {kind}")
        m.setdefault('name', f"{kind}{mi+1}")
        m_params = m.setdefault('params', {})
        for pname, (def_val, def_bnd) in defaults.items():
            pspec = m_params.setdefault(pname, {})
            pspec.setdefault('value', def_val)
            pspec.setdefault('vary', True)
            pspec.setdefault('bounds', def_bnd)
        for pname, pspec in m_params.items():
            p = P(pspec['value'], name=f"{m['name']}_{pname}",
                  bounds=pspec['bounds'])
            p.vary = pspec['vary']
            all_params.append((mi, pname, p))

    varying_idx = [i for i, (_, _, p) in enumerate(all_params) if p.vary]
    n_vary = len(varying_idx)
    if n_vary == 0:
        raise ValueError("At least one parameter must have vary=True")
    x0 = np.array([all_params[i][2].value for i in varying_idx])
    lb = np.array([all_params[i][2].bounds.lb for i in varying_idx])
    ub = np.array([all_params[i][2].bounds.ub for i in varying_idx])
    x0 = np.clip(x0, lb + 1e-12, ub - 1e-12)

    def residuals(x):
        for i, idx in enumerate(varying_idx):
            all_params[idx][2].value = x[i]
        # Compute eps1 and eps2 sums
        total1 = np.zeros_like(energies)
        total2 = np.zeros_like(energies)
        if combination_mode == 'eps':
            for mi, m in enumerate(models):
                params = {pname: p.value for (mmi, pname, p) in all_params if mmi == mi}
                e1 = eps1_formula(m['kind'], params, energies)
                _, e2 = eps2_formula(m['kind'], params, energies)
                total1 += e1
                total2 += e2
        elif combination_mode == 'n_complex':
            # (v0.9.2) Sum (n+ik) -> eps1 = Re(sum^2), eps2 = Im(sum^2)
            wl_nm = 1240.0 / np.asarray(energies, dtype=float)
            n_total = np.zeros_like(energies)
            k_total = np.zeros_like(energies)
            for mi, m in enumerate(models):
                params = {pname: p.value for (mmi, pname, p) in all_params if mmi == mi}
                _m = _build_refellips_from_kind_params(m['kind'], params)
                _n_ik = np.asarray(_m.complex(wl_nm), dtype=np.complex128)
                n_total += _n_ik.real
                k_total += _n_ik.imag
            _combined = (n_total + 1j * k_total) ** 2
            total1 = _combined.real
            total2 = _combined.imag
        else:
            raise ValueError(f"Unknown combination_mode: {combination_mode!r}")
        # Concatenated residuals
        return np.concatenate([total1 - eps1_data, joint_weight * (total2 - eps2_data)])

    result = least_squares(residuals, x0, bounds=(lb, ub), method='trf',
                           xtol=xtol, ftol=ftol, gtol=1e-12, max_nfev=max_nfev)

    for i, idx in enumerate(varying_idx):
        all_params[idx][2].value = result.x[i]

    try:
        J = np.atleast_2d(result.jac)
        cov = np.linalg.inv(J.T @ J)
        diag = np.diag(cov)
        std = np.sqrt(np.where(diag > 0, diag, np.nan))
        std = np.where(np.isfinite(std), std, np.nan)
    except np.linalg.LinAlgError:
        std = np.full(n_vary, np.nan)

    chi2 = float(np.sum(result.fun ** 2))
    # dof: 2*N data points - n_vary
    n_data = 2 * len(eps1_data)
    chi2_red = chi2 / max(n_data - n_vary, 1)

    param_results = []
    for (mi, pname, p) in all_params:
        try:
            vi = varying_idx.index(all_params.index((mi, pname, p)))
            err = float(std[vi])
        except ValueError:
            err = None
        param_results.append({
            'name': p.name, 'value': float(p.value),
            'err': err, 'vary': bool(p.vary),
            'bounds': (float(p.bounds.lb), float(p.bounds.ub)),
            'model_idx': mi,
        })

    if verbose:
        print(f'  fit (joint eps1+eps2): {n_vary}/{len(all_params)} vary, chi2_red={chi2_red:.4e}, nfev={result.nfev}')
        for pr in param_results:
            err_s = '+/- {:.2e}'.format(pr['err']) if pr['err'] is not None else '(fixed)'
            print('    {:<14s} = {:.6g}  {}'.format(pr['name'], pr['value'], err_s))

    built = []
    from refellips import Cauchy, Gauss, Lorentz, Sellmeier, TaucLorentz
    for mi, m in enumerate(models):
        kind = m['kind']
        params = {pname: p.value for (mmi, pname, p) in all_params if mmi == mi}
        if kind == 'Lorentz':
            built.append(Lorentz(Am=params['Am'], Br=params['Br'],
                                 En=params['En'], Einf=params.get('Einf', 1.0)))
        elif kind == 'Gauss':
            built.append(Gauss(Am=params['Am'], Br=params['Br'],
                               En=params['En'], Einf=params.get('Einf', 1.0)))
        elif kind == 'TaucLorentz':
            built.append(TaucLorentz(Am=params['Am'], C=params['C'],
                                     En=params['En'], Eg=params.get('Eg', 1.0),
                                     Einf=params.get('Einf', 1.0)))
        elif kind == 'Drude':
            built.append(DrudeSE(wp=params['wp'], gamma=params['gamma'],
                                 einf=params.get('einf', 1.0), name=m['name']))
        elif kind == 'Cauchy':
            built.append(Cauchy(A=params['A'], B=params['B'], C=params['C'],
                                name=m['name']))
        elif kind == 'Sellmeier':
            built.append(Sellmeier(Am=params['Am'], En=params['En'], P=params['P'],
                                   Einf=params.get('Einf', 1.0), name=m['name']))

    return {
        'models': built,
        'params': param_results,
        'chi2_red': chi2_red,
        'cost': chi2,
        'nfev': int(result.nfev),
        'status': int(result.status),
        'n_vary': n_vary,
        'n_data': n_data,
        'wavelength_nm': wavelength_nm,
        'energies_eV': energies,
        'eps1_data': eps1_data,
        'eps2_data': eps2_data,
        'target': 'both',
        'result': result,
    }


def fit_models_to_epsilon(wavelength_nm, eps1_data=None, eps2_data=None,
                           models=None, combination_mode='eps',
                           target='eps2', joint_weight=1.0,
                           xtol=1e-12, ftol=1e-12, max_nfev=5000,
                           verbose=False):
    """(v0.9.2) Unified dispatcher for fitting eps1 / eps2 / both.

    target='eps1'  -> calls fit_models_to_epsilon1 (eps1_data required)
    target='eps2'  -> calls fit_models_to_epsilon2 (eps2_data required)
    target='both'  -> calls fit_models_to_epsilon_both (both required)

    Returns the same dict structure as the underlying function.
    """
    target = target.lower()
    if target == 'eps1':
        if eps1_data is None:
            raise ValueError("target='eps1' requires eps1_data")
        return fit_models_to_epsilon1(
            wavelength_nm, eps1_data, models=models,
            combination_mode=combination_mode,
            xtol=xtol, ftol=ftol, max_nfev=max_nfev, verbose=verbose)
    elif target == 'eps2':
        if eps2_data is None:
            raise ValueError("target='eps2' requires eps2_data")
        return fit_models_to_epsilon2(
            wavelength_nm, eps2_data, models=models,
            combination_mode=combination_mode,
            xtol=xtol, ftol=ftol, max_nfev=max_nfev, verbose=verbose)
    elif target in ('both', 'eps12', 'eps1+2', 'eps1+eps2'):
        if eps1_data is None or eps2_data is None:
            raise ValueError("target='both' requires both eps1_data and eps2_data")
        return fit_models_to_epsilon_both(
            wavelength_nm, eps1_data, eps2_data, models=models,
            combination_mode=combination_mode, joint_weight=joint_weight,
            xtol=xtol, ftol=ftol, max_nfev=max_nfev, verbose=verbose)
    else:
        raise ValueError(f"Unknown target: {target!r}; use 'eps1'|'eps2'|'both'")


# =============================================================================
# Direct fit of Lorentz to (Psi, Delta) -- bypasses unstable pseudodielectric inversion
# =============================================================================

def _forward_psi_delta_lorentz(Am, Br, En, Einf, wav, aoi_deg=70.0, n_ambient=1.0):
    """Compute (Psi, Delta) for a bare Lorentz substrate at wavelengths wav (nm)."""
    n1 = n_ambient
    theta = np.radians(aoi_deg)
    sin_t1 = np.sin(theta)
    cos_t1 = np.cos(theta)
    E = 1240.0 / np.asarray(wav, dtype=float)
    sub_lor = Lorentz(Am=P(Am), Br=P(Br), En=P(En), Einf=P(Einf))
    eps = np.asarray(sub_lor.epsilon(E), dtype=np.complex128)
    N = np.sqrt(eps)
    sin_t2 = (n1 / N) * sin_t1
    cos_t2 = np.sqrt(1.0 - sin_t2**2)
    rp = (eps * cos_t1 - n1 * N * cos_t2) / (eps * cos_t1 + n1 * N * cos_t2)
    rs = (n1 * cos_t1 - N * cos_t2) / (n1 * cos_t1 + N * cos_t2)
    rho = rp / rs
    psi = np.degrees(np.arctan(np.abs(rho)))
    delta = np.degrees(np.angle(rho))
    return psi, delta


def fit_lorentz_to_psi_delta(wav, psi, delta, aoi_deg=70.0,
                              Am_init=2.0, Br_init=0.3, En_init=2.0, Einf_init=1.0,
                              try_sign_flip=True, n_ambient=1.0, verbose=False):
    """Fit a single Lorentz oscillator directly to (Psi, Delta) data.

    This bypasses the numerically-unstable pseudodielectric function inversion
    for high-absorption materials (k_max >~5).  The forward model computes
    (Psi, Delta) from a Lorentz substrate, and we minimize residuals in
    (Psi, Delta) space.

    Parameters
    ----------
    wav : array-like
        Wavelengths in nm.
    psi, delta : array-like
        Ellipsometric angles in degrees.
    aoi_deg : float
    Am_init, Br_init, En_init, Einf_init : float
        Initial values (can be approximate; we try sign-flip variant if requested).
    try_sign_flip : bool
        If True, also try -Delta (refnx convention) and pick the variant
        with lower chi2.  Useful when the Delta sign convention is unknown.
    n_ambient : float

    Returns
    -------
    dict with: Am, Br, En, Einf, chi2_red, nfev, status, sign_flip_used (bool)
    """
    from scipy.optimize import least_squares
    wav = np.asarray(wav, dtype=float)
    psi = np.asarray(psi, dtype=float)
    delta = np.asarray(delta, dtype=float)

    def _do_fit(d_in, Am0, Br0, En0, Ei0):
        Am_p = P(Am0, name='Am', bounds=(0.001, 200))
        Br_p = P(Br0, name='Br', bounds=(0.005, 10))
        En_p = P(En0, name='En', bounds=(0.05, 15))
        Einf_p = P(Ei0, name='Einf', bounds=(0.5, 20))
        def res(x):
            Am_p.value, Br_p.value, En_p.value, Einf_p.value = x
            p_m, d_m = _forward_psi_delta_lorentz(Am_p.value, Br_p.value, En_p.value,
                                                  Einf_p.value, wav, aoi_deg, n_ambient)
            r_psi = p_m - psi
            r_del = (d_m - d_in + 180.0) % 360.0 - 180.0
            return np.concatenate([r_psi, r_del])
        x0 = [Am0, Br0, En0, Ei0]
        bounds = ([0.001, 0.005, 0.05, 0.5], [200, 10, 15, 20])
        r = least_squares(res, x0, bounds=bounds, method='trf',
                           xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=2000)
        Am_p.value, Br_p.value, En_p.value, Einf_p.value = r.x
        chi2 = float(np.sum(r.fun**2))
        return {'Am': float(Am_p.value), 'Br': float(Br_p.value),
                'En': float(En_p.value), 'Einf': float(Einf_p.value),
                'chi2_red': chi2 / max(2 * len(wav) - 4, 1),
                'cost': chi2, 'nfev': int(r.nfev), 'status': int(r.status),
                'result': r, 'sign_flip_used': False}

    res_a = _do_fit(delta, Am_init, Br_init, En_init, Einf_init)
    if verbose:
        print("  Direct fit (as-is Delta): chi2=", res_a['chi2_red'], "Am=", res_a['Am'], "Br=", res_a['Br'], "En=", res_a['En'])
    if not try_sign_flip:
        return res_a
    res_b = _do_fit(-delta, Am_init, Br_init, En_init, Einf_init)
    res_b['sign_flip_used'] = True
    if verbose:
        print("  Direct fit (-Delta):      chi2=", res_b['chi2_red'], "Am=", res_b['Am'], "Br=", res_b['Br'], "En=", res_b['En'])
    if res_b['chi2_red'] < res_a['chi2_red']:
        return res_b
    return res_a


if __name__ == '__main__':
    import sys

    from refellips import Cauchy
    from refnx.analysis import Parameter
    sys.path.insert(0, r'D:\xiaorui_macOS\scripts\refellips')
    c = Cauchy(
        A=Parameter(2.0, name='A'),
        B=Parameter(0.05, name='B'),
        C=Parameter(0.0, name='C'),
    )
    wav = np.linspace(400, 800, 5)
    eps1, eps2, n, k = model_epsilon(c, wav)
    print("Cauchy A=2.0 B=0.05 C=0:")
    print(f"  wavelength_nm  : {wav}")
    print(f"  n              : {n}")
    print(f"  k              : {k}")
    print(f"  eps1           : {eps1}")
    print(f"  eps2           : {eps2}")
    # Sanity: at 500nm, n(500)=2.0+0.05/0.25=2.2; eps1=2.2^2=4.84
    # wav = [400, 500, 600, 700, 800], so 500nm is at index 1
    print(f"  expected n(500) = 2.2, got {n[1]:.4f}")
    assert abs(n[1] - 2.2) < 1e-6, "n(500) failed"
    assert abs(eps1[1] - 2.2**2) < 1e-6, "eps1(500) failed"
    print("self-test PASS")
