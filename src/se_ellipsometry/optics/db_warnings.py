"""optics/db_warnings -- defense-in-depth checks for refractiveindex DB coverage.

Phase 0 stub.

Provenance:
    _check_db_ranges(layers, wl_nm)    <- SE_DataGenerator_v0.9.py:1567-1597

Why this lives at the optics layer (not io/):
    It's called every time generate() runs, with the current wl range.
    It's an output-path concern (warn before computing) more than an I/O
    concern. Keeps io.refractiveindex_db pure data, no side effects.
"""

from __future__ import annotations

import warnings  # noqa: F401  -- used by stub signature below


# TODO[Phase 1]: extract from SE_DataGenerator_v0.9.py:1567-1597.
def check_db_ranges(layers, wl_nm) -> list[str]:  # pragma: no cover - stub
    """Pre-check every DB-backed layer against the requested wavelength range.

    Returns
    -------
    list[str]
        Human-readable warnings (one per layer x per out-of-range region).
        Empty list if all DB-backed layers are in range.
    """
    raise NotImplementedError("Phase 1: extract from SE_DataGenerator_v0.9.py")


__all__ = ["check_db_ranges"]
