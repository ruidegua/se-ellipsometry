"""optics/se_inversion -- analytic inversion of (Psi, Delta) -> (n, k, eps1, eps2).

Phase 0 stub. The legacy se_inversion.py (10 KB) is already a self-contained
module; we just relocate it under the package path and add the import-shim
note for backward compatibility.

Provenance:
    invert_single, invert_dataframe, nk_to_epsilon, epsilon_to_nk, detect_delta_convention
        <- D:\\xiaorui_macOS\\scripts\\refellips\\se_inversion.py (entire file)

Reference: Tompkins & Irene, "Handbook of Ellipsometry", eq 2.65-2.66.

Strict assumption: the inversion formula only holds for **bare-substrate**
(no film). With a film present, the inverted n, k is "pseudo" and only
useful as a rough sanity check / starting guess for the multi-layer fit.
"""

from __future__ import annotations

# TODO[Phase 1]: copy in se_inversion.py verbatim, then re-export.
# The file is ~280 lines, fully self-contained, no relative imports.
# Add this docstring at top of the relocated copy.


def invert_single(psi, delta, aoi):  # pragma: no cover - stub
    """Invert a single (Psi, Delta, AOI) measurement to (n, k, eps1, eps2).

    Strictly valid for bare substrate.
    """
    raise NotImplementedError("Phase 1: copy from se_inversion.py")


def invert_dataframe(df):  # pragma: no cover - stub
    raise NotImplementedError


def nk_to_epsilon(n, k):  # pragma: no cover - stub
    """eps = (n + i k)^2."""
    raise NotImplementedError


def epsilon_to_nk(eps1, eps2):  # pragma: no cover - stub
    """(n, k) from (eps1, eps2)."""
    raise NotImplementedError


def detect_delta_convention(delta_values):  # pragma: no cover - stub
    """Heuristic: detect whether Delta is in [0, 360) or [-180, 180)."""
    raise NotImplementedError


__all__ = [
    "detect_delta_convention",
    "epsilon_to_nk",
    "invert_dataframe",
    "invert_single",
    "nk_to_epsilon",
]
