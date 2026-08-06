"""optics/db_warnings -- defense-in-depth checks for refractiveindex DB coverage.

Phase 2: extracted from the legacy scripts.

Provenance:
    check_db_ranges(layers, wl_nm)    <- SE_DataGenerator_v0.9.py:1567-1597

Why this lives at the optics layer (not io/):
    It's called every time generate() runs, with the current wl range.
    It's an output-path concern (warn before computing) more than an I/O
    concern. Keeps io.refractiveindex_db pure data, no side effects.

Why defense-in-depth (when DBRIAdapter already warns on use):
    This pre-check happens BEFORE the actual RI computation. The per-call
    UserWarning from DBRIAdapter fires only when the request actually
    triggers the fallback (and only once per instance). This pre-check
    gives the user a heads-up in the LOG (vs buried in stderr warnings)
    that the planned query range is partly or fully outside the DB.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np


def check_db_ranges(
    layers,
    wl_nm: np.ndarray,
    *,
    on_warn: Callable[[str], None] | None = None,
    mat_loader: Callable | None = None,
) -> list[str]:
    """Pre-check every DB-backed layer against the requested wavelength range.

    Parameters
    ----------
    layers : list[Layer]
        Any object with `.source == 'db'` and `.db_shelf / .db_book / .db_page`
        attributes. (Objects without `.source` are silently skipped.)
    wl_nm : ndarray
        The wavelength grid the user is about to compute over.
    on_warn : callable, optional
        Callback for each warning message (e.g. a GUI log method). If None,
        warnings go to Python's `warnings` module.
    mat_loader : callable, optional
        Function `(shelf, book, page) -> RefractiveIndexMaterial`. If None,
        uses refractiveindex.RefractiveIndexMaterial directly.

    Returns
    -------
    list[str]
        Human-readable warnings, one per DB layer x per out-of-range region.
        Empty list if all DB-backed layers are in range.

    Provenance: SE_DataGenerator_v0.9.py:1567-1597 (canonical).
    """
    out: list[str] = []
    wl_arr = np.asarray(wl_nm, dtype=float)
    if wl_arr.size == 0:
        return out
    if mat_loader is None:
        try:
            from refractiveindex import RefractiveIndexMaterial
        except ImportError:
            return out
        mat_loader = lambda shelf, book, page: RefractiveIndexMaterial(  # noqa: E731
            shelf=shelf, book=book, page=page
        )

    for layer in layers:
        if getattr(layer, "source", None) != "db":
            continue
        try:
            mat = mat_loader(layer.db_shelf, layer.db_book, layer.db_page)
        except Exception as e:
            msg = f"DB pre-check failed for {getattr(layer, 'name', '?')}: {e}"
            _emit(msg, on_warn)
            out.append(msg)
            continue

        n = np.asarray(mat.get_refractive_index(wl_arr), dtype=float)
        try:
            k = np.asarray(mat.get_extinction_coefficient(wl_arr), dtype=float)
        except Exception:
            k = np.zeros_like(n)
        bad_mask = ~np.isfinite(n) | ~np.isfinite(k)
        if np.any(bad_mask):
            bad_wls = wl_arr[bad_mask]
            msg = (
                f"DB range warning [{layer.name}]: "
                f"{int(bad_mask.sum())}/{wl_arr.size} wavelengths out of DB. "
                f"Bad: [{float(bad_wls.min()):.1f}, {float(bad_wls.max()):.1f}] nm. "
                f"Query: [{float(wl_arr.min()):.1f}, {float(wl_arr.max()):.1f}] nm. "
                f"Fallback to air (n=1, k=0)."
            )
            _emit(msg, on_warn)
            out.append(msg)
    return out


def _emit(msg: str, on_warn: Callable[[str], None] | None) -> None:
    if on_warn is not None:
        on_warn(msg)
    else:
        warnings.warn(msg, stacklevel=2)


__all__ = ["check_db_ranges"]


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from se_ellipsometry.io.refractiveindex_db import HAS_RII

    if not HAS_RII:
        print("refractiveindex not installed; skipping self-test")
    else:
        from types import SimpleNamespace

        # Build a fake DB layer pointing at Si/Aspnes
        layer_in_range = SimpleNamespace(
            name="Si_sub",
            source="db",
            db_shelf="main",
            db_book="Si",
            db_page="Aspnes",
        )
        # In-range query (400-800 nm)
        wl_in = np.linspace(400, 800, 50)
        msgs = check_db_ranges([layer_in_range], wl_in)
        assert msgs == [], f"Unexpected warnings: {msgs}"

        # Out-of-range query (5000 nm)
        wl_out = np.array([5000.0])
        msgs = check_db_ranges([layer_in_range], wl_out)
        assert len(msgs) == 1, f"Expected 1 warning, got {len(msgs)}"
        assert "out of DB" in msgs[0]

        # Non-DB layer is skipped
        csv_layer = SimpleNamespace(source="csv", csv_path="x.csv")
        msgs = check_db_ranges([csv_layer], wl_in)
        assert msgs == []

        # on_warn callback
        captured = []
        check_db_ranges([layer_in_range], wl_out, on_warn=captured.append)
        assert len(captured) == 1

        print("db_warnings self-test PASS")
