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

import numpy as np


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
    chi2_red: float = 0.0
    layer_groups: list[dict] = field(default_factory=list)
    verdict: str = ""  # "GOOD" / "OK" / "WARN" -- color hint for GUI

    def summary(self) -> str:
        """Return a multi-line, human-readable summary."""
        lines = [
            "=== Fit Result ===",
            f"Verdict: {self.verdict}",
            f"RMSE Psi:   {self.rmse_psi:.4e} deg",
            f"RMSE Delta: {self.rmse_delta:.4e} deg",
            f"chi2_red:   {self.chi2_red:.4e}",
            f"Nfev: {self.nfev}, Nvary: {self.n_vary}, Ndata: {self.n_data}",
            f"Status: {self.status} - {self.message}",
            "Parameters:",
        ]
        for p in self.param_info:
            name = p.get("name", "?")
            val = p.get("value", float("nan"))
            lines.append(f"  {name:>20s} = {val:.6g}")
        return "\n".join(lines)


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
def _compute_param_std(result) -> list[float] | None:
    """1-sigma from J^T J (linear approximation).

    Returns a list of standard deviations (length = n_params), or None
    if the Jacobian is degenerate / singular.
    """
    try:
        J = np.atleast_2d(result.jac)
        if J.shape[0] == 0 or J.shape[1] == 0:
            return None
        JTJ = J.T @ J
        cov = np.linalg.inv(JTJ)
        diag = np.diag(cov)
        diag = np.where(diag > 0, diag, np.nan)
        return np.sqrt(diag)
    except (np.linalg.LinAlgError, AttributeError):
        return None


# TODO[Phase 4]: new -- pure string builder (separated from GUI treeview logic).
def format_results_table(fit_result: FitResult) -> str:  # pragma: no cover - stub
    """Plain-text version of the GUI results tree.

    Suitable for CLI output, log files, paper-ready tables.
    """
    raise NotImplementedError("Phase 4: rewrite as pure function")


__all__ = ["FitResult", "format_results_table"]
