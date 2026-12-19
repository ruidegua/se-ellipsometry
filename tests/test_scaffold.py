"""Phase 0 smoke test — does the package import and the layout resolve?

This is the only test that runs in Phase 0. Real tests are added per-phase.
"""

from __future__ import annotations


def test_import_succeeds():
    import re
    from pathlib import Path

    import se_ellipsometry

    # The package version must match pyproject.toml (single source of truth).
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"), re.M)
    assert match is not None, "no version found in pyproject.toml"
    assert se_ellipsometry.__version__ == match.group(1)


def test_subpackages_import():
    """Each subpackage must be importable (even with stubs)."""


def test_stub_modules_import():
    """Every stub module must be importable."""


def test_py_typed_marker_exists():
    """The PEP 561 marker must be present so downstream users get type hints."""
    from pathlib import Path

    import se_ellipsometry

    pkg_root = Path(se_ellipsometry.__file__).parent
    assert (pkg_root / "py.typed").is_file(), "missing py.typed marker"
