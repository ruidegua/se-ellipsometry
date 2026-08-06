"""optics/se_epsilon -- eps(omega) spectra + eps2/eps1/joint fits.

Phase 0 stub. The legacy se_epsilon2.py (~59 KB) is already a self-contained
module -- relocate as-is and rename to se_epsilon.py (since we now cover
eps1, eps2, and joint).

Provenance:
    model_epsilon, layer_epsilon, stack_overall_epsilon, epsilon_to_dataframe
    fit_lorentz_to_epsilon2, fit_model_to_epsilon2, fit_models_to_epsilon2
    fit_models_to_epsilon1, fit_models_to_epsilon, fit_models_to_epsilon_both
    eps1_formula
    _lorentz_eps2, _gauss_eps2, _tauc_lorentz_eps2
    _build_refellips_from_kind_params
        <- D:\\xiaorui_macOS\\scripts\\refellips\\se_epsilon2.py (entire file)

Critical formula (corrected in v0.6.1):
    eps2(omega) = Am * Br * omega / ((En^2 - omega^2)^2 + Br^2 * omega^2)   (Lorentz, NO En^2 numerator)
"""

from __future__ import annotations

# TODO[Phase 2]: copy in se_epsilon2.py verbatim, rename to se_epsilon.py.
# No code changes -- the file is clean. Just relocate.


def model_epsilon(model, wl):  # pragma: no cover - stub
    """Evaluate eps(omega) from an analytic model (Lorentz/Gauss/TL)."""
    raise NotImplementedError("Phase 2: copy from se_epsilon2.py")


def layer_epsilon(layer, wl, ema="linear"):  # pragma: no cover - stub
    """eps(omega) for a single layer (handles csv/model/db/mixed)."""
    raise NotImplementedError


def stack_overall_epsilon(structure, wl, weight_by_thickness=False):  # pragma: no cover - stub
    """Weighted eps(omega) for the full stack."""
    raise NotImplementedError


def epsilon_to_dataframe(wl, eps1, eps2):  # pragma: no cover - stub
    raise NotImplementedError


def fit_lorentz_to_epsilon2(wl, eps2_data, Am_init=None, Br_init=None, En_init=None, Einf_init=1.0, auto_init=True):  # pragma: no cover - stub
    """Fit a Lorentz oscillator to bare-substrate eps2 spectrum."""
    raise NotImplementedError


def fit_model_to_epsilon2(kind, wl, eps2_data, **kwargs):  # pragma: no cover - stub
    """Dispatcher in {Lorentz, Gauss, TaucLorentz} for eps2 fit."""
    raise NotImplementedError


def fit_models_to_epsilon2(wl, eps2_data, kinds, **kwargs):  # pragma: no cover - stub
    """Multi-oscillator eps2 fit (sum of N models)."""
    raise NotImplementedError


def fit_models_to_epsilon1(wl, eps1_data, **kwargs):  # pragma: no cover - stub
    raise NotImplementedError


def fit_models_to_epsilon(wl, eps_data, **kwargs):  # pragma: no cover - stub
    """Fit to eps1 or eps2 (dispatch)."""
    raise NotImplementedError


def fit_models_to_epsilon_both(wl, eps1_data, eps2_data, **kwargs):  # pragma: no cover - stub
    """Joint eps1+eps2 fit."""
    raise NotImplementedError


def eps1_formula(model, energies):  # pragma: no cover - stub
    """eps1(omega) from a model -- Kramers-Kronig-consistent pair with the model's eps2."""
    raise NotImplementedError


__all__ = [
    "eps1_formula",
    "epsilon_to_dataframe",
    "fit_lorentz_to_epsilon2",
    "fit_model_to_epsilon2",
    "fit_models_to_epsilon",
    "fit_models_to_epsilon1",
    "fit_models_to_epsilon2",
    "fit_models_to_epsilon_both",
    "layer_epsilon",
    "model_epsilon",
    "stack_overall_epsilon",
]
