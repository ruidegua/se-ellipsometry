"""fitting -- multi-start optimizer + fast batched residuals + structured results.

Phase 3: re-exports live.
"""

from se_ellipsometry.fitting.batched_residuals import (
    FAST_SUPPORTED_KINDS,
    bare_film_db_predict,
    bare_film_db_residuals,
    bare_film_predict,
    bare_film_residuals,
    bare_film_stack_predict,
    bare_film_stack_residuals,
    bare_substrate_predict,
    bare_substrate_residuals,
    can_use_batched,
    can_use_batched_db_film,
    can_use_batched_film,
    can_use_batched_stack,
)
from se_ellipsometry.fitting.optimizer import (
    collect_varying_params,
    fit,
    fit_de,
    multi_start_least_squares,
)
from se_ellipsometry.fitting.results import (
    FitResult,
    format_results_table,
)

__all__ = [
    "FAST_SUPPORTED_KINDS",
    "FitResult",
    "bare_film_db_predict",
    "bare_film_db_residuals",
    "bare_film_predict",
    "bare_film_residuals",
    "bare_film_stack_predict",
    "bare_film_stack_residuals",
    "bare_substrate_predict",
    "bare_substrate_residuals",
    "can_use_batched",
    "can_use_batched_db_film",
    "can_use_batched_film",
    "can_use_batched_stack",
    "collect_varying_params",
    "fit",
    "fit_de",
    "format_results_table",
    "multi_start_least_squares",
]
