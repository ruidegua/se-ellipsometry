"""fitting/results -- FitResult dataclass + structured table + 1-sigma estimates.

Phase 0 stub.

Provenance:
    _fmt_num, _fmt_bounds, _parse_param_name, _compute_param_std
        <- SE_GUIFit_v0.9.8.py:155-214
    FitResult fields
        <- SE_GUIFit_v0.9.8.py:1113-1270 (v0.5.2 added split RMSE, status, message)
    update_results_table formatting
        <- SE_GUIFit_v0.9.8.py:1547-1644

1-sigma from `cov = (J^T J)^{-1}` is linear-approximate -- magnitude-correct for
near-linear problems, but underestimates in nonlinear regions. For a proper
nonlinear error bar, use bootstrap or MCMC (not implemented yet, see v0.9.7
follow-ups).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# TODO[Phase 4]: copy from SE_GUIFit_v0.9.8.py:1113-1270.
@dataclass
class FitResult:  # pragma: no cover - stub
    """Structured result of a Psi, Delta fit."""

    best_result: Any  # scipy.optimize.OptimizeResult
    param_info: list[dict]  # per-layer per-param: name, layer_idx, value, vary
    param_err: list[float]  # 1-sigma per varying param
    rmse_psi: float
    rmse_delta: float
    n_data: int
    n_vary: int
    dof: int
    nfev: int
    status: int
    message: str
    layer_groups: list[dict] = field(default_factory=list)
    verdict: str = ""  # "GOOD" / "OK" / "WARN" -- color hint for GUI

    def summary(self) -> str:  # pragma: no cover - stub
        """Return a multi-line, human-readable summary."""
        raise NotImplementedError("Phase 4: extract from SE_GUIFit_v0.9.8.py")


# TODO[Phase 4]: extract from SE_GUIFit_v0.9.8.py:155-179.
def _fmt_num(v, precision: str = "auto") -> str:  # pragma: no cover - stub
    """Format a number with adaptive precision."""
    raise NotImplementedError


# TODO[Phase 4]: extract from SE_GUIFit_v0.9.8.py:181-184.
def _fmt_bounds(p) -> str:  # pragma: no cover - stub
    raise NotImplementedError


# TODO[Phase 4]: extract from SE_GUIFit_v0.9.8.py:186-199.
def _parse_param_name(name: str) -> tuple[int, int, str]:  # pragma: no cover - stub
    """Parse '(layer, osc, pname)' from refnx auto-name like 'L0_m0_En'."""
    raise NotImplementedError


# TODO[Phase 4]: extract from SE_GUIFit_v0.9.8.py:201-214.
def _compute_param_std(result) -> list[float]:  # pragma: no cover - stub
    """1-sigma from J^T J."""
    raise NotImplementedError


# TODO[Phase 4]: new -- pure string builder (separated from GUI treeview logic).
def format_results_table(fit_result: FitResult) -> str:  # pragma: no cover - stub
    """Plain-text version of the GUI results tree.

    Suitable for CLI output, log files, paper-ready tables.
    """
    raise NotImplementedError("Phase 4: rewrite as pure function")


__all__ = ["FitResult", "format_results_table"]
