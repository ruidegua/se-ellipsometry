"""se_ellipsometry -- spectroscopic ellipsometry (Psi, Delta) generation, inversion, fitting.

Public API (target for 1.0):

    from se_ellipsometry import (
        # core
        Layer, Structure, Drude, CombinedDispersion,
        Cauchy, Sellmeier, Lorentz, Gauss, TaucLorentz,
        # optics
        generate, invert, layer_epsilon, stack_overall_epsilon,
        fit_lorentz_to_epsilon2, fit_models_to_epsilon2,
        # fitting
        fit, fit_de, FitResult,
    )

See CODE_MAP.md for the function-by-function migration plan from the legacy
scripts in D:\\xiaorui_macOS\\scripts\\refellips\\.
"""

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # filled in during Phase 1+
]
