"""optics -- forward model, inversion, eps(omega) + eps2 fit."""

from se_ellipsometry.optics.db_warnings import check_db_ranges
from se_ellipsometry.optics.se_epsilon import (
    eps1_formula,
    eps2_formula,
    epsilon_to_dataframe,
    fit_lorentz_to_epsilon2,
    fit_lorentz_to_psi_delta,
    fit_model_to_epsilon2,
    fit_models_to_epsilon,
    fit_models_to_epsilon1,
    fit_models_to_epsilon2,
    fit_models_to_epsilon_both,
    layer_epsilon,
    model_epsilon,
    stack_overall_epsilon,
)
from se_ellipsometry.optics.se_forward import forward_psi_delta, generate
from se_ellipsometry.optics.se_inversion import (
    detect_delta_convention,
    epsilon_to_nk,
    invert_dataframe,
    invert_single,
    nk_to_epsilon,
)
from se_ellipsometry.optics.se_bspline import (
    BSplineEpsilon,
    BSplineFitResult,
    build_kk_matrix,
    energy_eV_to_wavelength_nm,
    fit_bspline_epsilon,
    forward_psi_delta_from_eps,
    wavelength_nm_to_energy_eV,
)

__all__ = [
    "BSplineEpsilon",
    "BSplineFitResult",
    "check_db_ranges",
    "detect_delta_convention",
    "energy_eV_to_wavelength_nm",
    "eps1_formula",
    "eps2_formula",
    "epsilon_to_dataframe",
    "epsilon_to_nk",
    "fit_bspline_epsilon",
    "fit_lorentz_to_epsilon2",
    "fit_lorentz_to_psi_delta",
    "fit_model_to_epsilon2",
    "fit_models_to_epsilon",
    "fit_models_to_epsilon1",
    "fit_models_to_epsilon2",
    "fit_models_to_epsilon_both",
    "forward_psi_delta",
    "forward_psi_delta_from_eps",
    "generate",
    "invert_dataframe",
    "invert_single",
    "layer_epsilon",
    "model_epsilon",
    "nk_to_epsilon",
    "stack_overall_epsilon",
    "wavelength_nm_to_energy_eV",
    "build_kk_matrix",
]
