"""se_ellipsometry -- spectroscopic ellipsometry (Psi, Delta) generation, inversion, fitting.

Phase 3: public API stabilized for fitting + forward + inversion + eps(omega).

    from se_ellipsometry import (
        # core
        Layer, Structure, DispersionModel,
        Drude, CombinedDispersion,
        Cauchy, Sellmeier, Lorentz, Gauss, TaucLorentz,
        layer_air, layer_substrate, layer_csv, layer_model,
        # optics
        generate, invert_single, invert_dataframe,
        layer_epsilon, stack_overall_epsilon,
        fit_lorentz_to_epsilon2, fit_models_to_epsilon2,
        # fitting
        fit, fit_de, FitResult,
    )

See CODE_MAP.md for the function-by-function migration plan from the legacy
scripts in D:\\xiaorui_macOS\\scripts\\refellips\\.
"""

__version__ = "0.2.2"

from se_ellipsometry.core import (
    DISPERSION_KINDS,
    DISPERSION_PRESETS,
    # ema
    EMA_METHODS,
    # dispersion
    CombinedDispersion,
    # layer
    DispersionModel,
    Drude,
    Layer,
    # structure
    Range,
    Structure,
    energy_to_wavelength,
    layer_air,
    layer_csv,
    layer_model,
    layer_substrate,
    make_mixed_layer,
    wavelength_to_energy,
)
from se_ellipsometry.fitting import FitResult, fit, fit_de
from se_ellipsometry.io import HAS_RII, scan_database
from se_ellipsometry.optics import (
    BSplineEpsilon,
    BSplineFitResult,
    energy_eV_to_wavelength_nm,
    fit_bspline_epsilon,
    forward_psi_delta_from_eps,
    generate,
    invert_dataframe,
    invert_single,
    wavelength_nm_to_energy_eV,
)

__all__ = [
    "DISPERSION_KINDS",
    "DISPERSION_PRESETS",
    "EMA_METHODS",
    "HAS_RII",
    # optics
    "BSplineEpsilon",
    "BSplineFitResult",
    # core
    "CombinedDispersion",
    "DispersionModel",
    "Drude",
    # fitting
    "FitResult",
    "Layer",
    "Range",
    "Structure",
    "__version__",
    "energy_eV_to_wavelength_nm",
    "energy_to_wavelength",
    "fit",
    "fit_bspline_epsilon",
    "fit_de",
    "forward_psi_delta_from_eps",
    "generate",
    "invert_dataframe",
    "invert_single",
    "layer_air",
    "layer_csv",
    "layer_model",
    "layer_substrate",
    "make_mixed_layer",
    "scan_database",
    "wavelength_nm_to_energy_eV",
    "wavelength_to_energy",
]
