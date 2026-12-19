"""se_ellipsometry.__main__ -- `python -m se_ellipsometry` entry point.

Thin wrapper: the dispatch itself lives in `se_ellipsometry.cli.__main__` so
that `python -m se_ellipsometry` and the `se-ellipsometry` console script
share one implementation (gui | gen | fit | bspline).

Usage:
    python -m se_ellipsometry          # GUI default
    python -m se_ellipsometry gen ...  # CLI generate
    python -m se_ellipsometry fit ...  # CLI fit
    python -m se_ellipsometry bspline ...  # B-spline inversion
"""

from __future__ import annotations

from se_ellipsometry.cli.__main__ import main

__all__ = ["main"]

if __name__ == "__main__":
    raise SystemExit(main())
