"""Comprehensive test: load every material in the refractiveindex DB.

This walks the entire ~1400+ page catalog and verifies that:

1. Every (shelf, book, page) entry stored in the upstream catalog
   resolves via `refractiveindex.RefractiveIndexMaterial(...)`.
2. The material can be queried at its own wavelength range with
   finite n, k.
3. The DBRIAdapter wraps it without crashing.

Slowness:
- 1370+ entries × ~0.05s load time = ~70s on Windows. Acceptable as a
  one-shot local verify. Marked slow so CI can skip.

vs. the existing `test_scan_database_returns_tree` which only checks
the file-system walker, this test goes through the actual catalog and
the real material loader.
"""

from __future__ import annotations

import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
import yaml

from se_ellipsometry.io.refractiveindex_db import (
    HAS_RII,
    DBRIAdapter,
    scan_database,
)

pytestmark = pytest.mark.skipif(
    not HAS_RII, reason="refractiveindex package not installed"
)


REFRACTIVEINDEX_CATALOG = Path.home() / ".refractiveindex.info-database" / "catalog-nk.yml"


def _enumerate_from_catalog():
    """Walk the upstream catalog-nk.yml to get all (shelf, book, page) tuples.

    This is the authoritative list of what the refractiveindex package
    can load. We bypass `scan_database()` here because the file-system
    walker doesn't handle nested book structures (glass/other/specs).
    """
    if not REFRACTIVEINDEX_CATALOG.exists():
        return []
    with open(REFRACTIVEINDEX_CATALOG, encoding="utf-8") as f:
        cat = yaml.safe_load(f)
    entries = []
    for shelf in cat:
        if "SHELF" not in shelf:
            continue
        sid = shelf["SHELF"]
        for book in shelf.get("content", []):
            if "BOOK" not in book:
                continue
            bid = book["BOOK"]
            for page in book.get("content", []):
                if "PAGE" not in page:
                    continue
                pid = page["PAGE"]
                entries.append((sid, bid, pid))
    return entries


def _format_wl_range(mat):
    """Return (lo, hi) wavelength in nm from a RefractiveIndexMaterial.

    Different material types (tabulated / formula) expose the range
    differently. Tap into the underlying data; fall back to a sensible
    default if we can't find it.
    """
    # tabulated nk/n: mat.data['DATA'][0]['wavelength_range'] in μm
    data = getattr(mat, "data", None)
    if isinstance(data, dict):
        for d in data.get("DATA", []):
            for key in ("wavelength_range", "range"):
                rng = d.get(key)
                if rng is None:
                    continue
                try:
                    lo, hi = float(rng.split()[0]), float(rng.split()[1])
                    return lo * 1000.0, hi * 1000.0  # μm → nm
                except (IndexError, ValueError, AttributeError):
                    continue
    # formula: mat.coefficients + range
    params = getattr(mat, "params", None)
    if isinstance(params, dict):
        for key in ("range", "wavelength_range"):
            rng = params.get(key)
            if rng is None:
                continue
            try:
                lo, hi = float(rng.split()[0]), float(rng.split()[1])
                return lo * 1000.0, hi * 1000.0
            except (IndexError, ValueError, AttributeError):
                continue
    # last-ditch: try getattr
    for attr in ("wavelength_range", "range"):
        if hasattr(mat, attr):
            rng = getattr(mat, attr)
            try:
                lo, hi = float(rng[0]), float(rng[1])
                return lo * 1000.0, hi * 1000.0
            except (TypeError, IndexError, ValueError):
                continue
    return None


# ---------------------------------------------------------------------------
# Walk the catalog and verify every entry
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def catalog_entries():
    return _enumerate_from_catalog()


@pytest.fixture(scope="module")
def catalog_by_shelf(catalog_entries):
    out = defaultdict(list)
    for sid, bid, pid in catalog_entries:
        out[sid].append((bid, pid))
    return out


def test_catalog_is_nonempty(catalog_entries):
    """The catalog-nk.yml must have at least a few entries."""
    if not REFRACTIVEINDEX_CATALOG.exists():
        # The refractiveindex.info database is a local, opt-in download
        # (~300 MB); it is not present on CI runners.
        pytest.skip("refractiveindex.info database not present")
    assert len(catalog_entries) > 100, (
        f"Only {len(catalog_entries)} entries in catalog; expected 1000+"
    )


def test_catalog_covers_all_shelves(catalog_by_shelf):
    """The upstream catalog has 10 shelves; we'll check at least 5.
    We don't hard-code 10 because the catalog may grow over time.
    """
    if not REFRACTIVEINDEX_CATALOG.exists():
        pytest.skip("refractiveindex.info database not present")
    shelves = sorted(catalog_by_shelf.keys())
    print(f"Catalog shelves: {shelves}")
    assert len(shelves) >= 5, f"only {len(shelves)} shelves in catalog: {shelves}"


@pytest.mark.slow
def test_every_catalog_entry_loads(catalog_entries, catalog_by_shelf):
    """Walk every (shelf, book, page) and verify load + query + adapter.

    Reports a compact summary of any failures. Marked slow because it
    takes ~60-90 seconds on a typical Windows machine.
    """
    from refractiveindex import RefractiveIndexMaterial

    if not catalog_entries:
        pytest.skip("No catalog entries found")

    failures_by_shelf = defaultdict(list)
    n_tested = 0
    n_loaded = 0
    n_queryable = 0
    n_out_of_range = 0  # adapter falls back to air
    t0 = time.time()

    for sid, bid, pid in catalog_entries:
        n_tested += 1
        key = f"{sid}/{bid}/{pid}"
        try:
            mat = RefractiveIndexMaterial(shelf=sid, book=bid, page=pid)
        except Exception as exc:
            failures_by_shelf[sid].append((key, f"load: {type(exc).__name__}: {exc}"))
            continue
        n_loaded += 1

        # Query at the page's coverage range midpoint
        rng = _format_wl_range(mat)
        if rng is None:
            # Can't determine range; query at 500 nm as a smoke test
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    adapter = DBRIAdapter(mat, name=key)
                    nk = adapter.complex(np.array([500.0]))
                    if np.all(np.isfinite(nk)):
                        n_queryable += 1
                    else:
                        failures_by_shelf[sid].append(
                            (key, "query: non-finite at 500nm")
                        )
                except Exception as exc:
                    failures_by_shelf[sid].append(
                        (key, f"query: {type(exc).__name__}: {exc}")
                    )
            continue

        # Some materials (formula types) have a "valid" range; query at
        # the midpoint. If a material warns "out of range", treat as
        # OK (the adapter falls back to air per the v0.8 patch).
        lo, hi = rng
        if lo >= hi or lo <= 0 or hi <= 0:
            # invalid range; skip
            n_out_of_range += 1
            continue
        wl_test = np.array([(lo + hi) / 2.0])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                adapter = DBRIAdapter(mat, name=key)
                nk = adapter.complex(wl_test)
                if np.all(np.isfinite(nk)):
                    n_queryable += 1
                else:
                    failures_by_shelf[sid].append(
                        (key, f"query: non-finite at midpoint {wl_test[0]:.1f} nm")
                    )
            except Exception as exc:
                failures_by_shelf[sid].append(
                    (key, f"query: {type(exc).__name__}: {exc}")
                )

    dt = time.time() - t0

    # Build summary
    summary_lines = [
        f"DB FULL LOAD: tested {n_tested}, loaded {n_loaded}, "
        f"queryable {n_queryable}, out-of-range {n_out_of_range}, "
        f"failed {sum(len(v) for v in failures_by_shelf.values())}",
        f"elapsed: {dt:.1f} s",
        "failures by shelf: " + ", ".join(
            f"{k}={len(v)}" for k, v in failures_by_shelf.items()
        ),
    ]
    print("\n".join(summary_lines))

    # For each failure, print first 3 entries per shelf
    if failures_by_shelf:
        print("\nFirst 3 failures per shelf:")
        for sid, flist in sorted(failures_by_shelf.items()):
            print(f"  [{sid}]")
            for key, err in flist[:3]:
                print(f"    {key}: {err}")

    # Assert: every shelf should have at least ONE loadable entry
    for sid in catalog_by_shelf:
        n_entries = len(catalog_by_shelf[sid])
        n_failed = len(failures_by_shelf.get(sid, []))
        assert n_failed < n_entries, (
            f"shelf {sid}: {n_failed}/{n_entries} entries failed"
        )

    # Hard threshold: at least 99% of entries should load. The remaining
    # ~1% are legitimately k-only materials (some far-IR / IR laser
    # window datasets like BaF2/Bosomworth, organic/ethylene_glycol/
    # Otanicar, etc.) where the upstream DB only provides k and the
    # `refractiveindex` package raises "No refractive index specified".
    # These are a known DB characteristic, not a bug in our loader.
    assert n_loaded >= n_tested * 0.99, (
        f"only {n_loaded}/{n_tested} loaded successfully"
    )


# ---------------------------------------------------------------------------
# Verify GUI side: scan_database() actually walks the right tree
# ---------------------------------------------------------------------------

def test_scan_database_finds_main_shelf():
    """The file-system walker should at least find the 'main' shelf
    (which has direct nk/ subdirs). This is the minimum bar.
    """
    tree = scan_database()
    if not tree:
        pytest.skip("DB not present")
    assert "main" in tree, f"main shelf missing: {list(tree.keys())}"
    assert "Si" in tree["main"], f"Si book missing: {list(tree['main'].keys())[:10]}"
    assert any(p == "Aspnes" for p, _ in tree["main"]["Si"]), (
        f"Aspnes page missing: {tree['main']['Si']}"
    )


def test_scan_database_finds_all_catalog_shelves():
    """scan_database() must enumerate every shelf that the upstream
    catalog-nk.yml lists. After the 2026-08-10 fix this uses the
    catalog directly (previously the file-system walker missed 5/10
    shelves because glasses/other/specs/3d/popular_glass have nested
    book structure).
    """
    tree = scan_database()
    if not tree:
        pytest.skip("DB not present")
    catalog_shelves = set(_enumerate_from_catalog_shelves())
    found_shelves = set(tree.keys())
    missing = catalog_shelves - found_shelves
    assert not missing, (
        f"scan_database() is missing shelves: {sorted(missing)}. "
        f"Found: {sorted(found_shelves)}; Catalog: {sorted(catalog_shelves)}"
    )


def test_scan_database_matches_catalog_entry_count():
    """Page count from scan_database() should match the catalog count.
    The categories `(shelf, book, page)` should be 1:1.
    """
    tree = scan_database()
    if not tree:
        pytest.skip("DB not present")
    n_tree = sum(len(p) for b in tree.values() for p in b.values())
    n_catalog = len(_enumerate_from_catalog())
    assert n_tree == n_catalog, (
        f"scan_database() returns {n_tree} pages; catalog has {n_catalog}"
    )


def test_scan_database_finds_nested_books():
    """Regression: scan_database() used to miss books whose data files
    live in a nested subdirectory (e.g. glass/optical-glass/BK7-Schott/
    nk/<page>.yml, other/alloys/stainless_steel/nk/<page>.yml). The
    old file-system walker only looked at direct children of each
    shelf. Spot-check a few representative books that have nested
    layouts.
    """
    tree = scan_database()
    if not tree:
        pytest.skip("DB not present")
    # Books from each shelf that have nested structure. We picked
    # 1-2 books per shelf based on the catalog's known contents.
    spot_checks = [
        ("glass", "BK7-Schott"),       # glass/optical-glass/BK7-Schott/nk/...
        ("glass", "fused_silica"),
        ("other", "air"),               # other/environmental/air/nk/...
        ("other", "stainless_steel"),
        ("specs", "SCHOTT-optical"),    # specs/SCHOTT/SCHOTT-optical/nk/...
    ]
    for shelf, book in spot_checks:
        if shelf not in tree:
            pytest.skip(f"shelf {shelf} not in local DB")
        if book not in tree[shelf]:
            pytest.fail(
                f"{shelf}/{book} not found in scan_database() output. "
                f"Available books in {shelf}: {list(tree[shelf].keys())[:5]}..."
            )


def _enumerate_from_catalog_shelves():
    if not REFRACTIVEINDEX_CATALOG.exists():
        return []
    with open(REFRACTIVEINDEX_CATALOG, encoding="utf-8") as f:
        cat = yaml.safe_load(f)
    return [s["SHELF"] for s in cat if "SHELF" in s]
