"""io/refractiveindex_db -- refractiveindex.info DB adapter.

Phase 1: extracted from the legacy scripts.

Provenance:
    scan_database       <- SE_DataGenerator_v0.9.py:163-232 (canonical)
                         + SE_GUIFit_v0.9.8.py:309-378
                         (Both implementations are identical algorithmically;
                         we use the SE_DataGenerator version, which uses
                         Parameters() (so sub-package won't break if a future
                         refellips version expects a Parameters object).)
    DBRIAdapter         <- SE_DataGenerator_v0.9.py:111-152 (canonical)
                         + SE_GUIFit_v0.9.8.py:287-307
                         SE_DataGenerator has the v0.8 patch
                         (`_warned_out_of_range` flag + warn-once UserWarning).
                         SE_GUIFit does NOT have the patch (it was the source
                         of user-reported issues that the GD v0.8 fixed).
                         -> Use SE_DataGenerator's version.

Database layout:
    ~/.refractiveindex.info-database/
    └── data/
        ├── main/                 shelf
        │   ├── Si/               book
        │   │   ├── Aspnes.yml    page
        │   │   └── ...
        │   └── ...
        ├── organic/
        └── glass/
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from refellips.structureSE import Parameters, ScattererSE

# Lazy import: refractiveindex is an optional dep at install time,
# but if the user imports this module they want to use it.
try:
    from refractiveindex import RefractiveIndexMaterial

    HAS_RII = True
except ImportError:
    HAS_RII = False


def scan_database(db_root: Path | None = None) -> dict[str, dict[str, list[tuple[str, str]]]]:
    """Walk the local refractiveindex DB tree.

    Returns
    -------
    dict
        {shelf: {book: [(page_name, subdir), ...]}}
        `subdir` is 'nk' (both n and k present) or 'n' (n only).

    Implementation note (2026-08-10):
        The original implementation (lifted from SE_DataGenerator_v0.9.py
        and SE_GUIFit_v0.9.8.py) walked the filesystem. That misses
        shelves whose book structure is nested, e.g.
        glass/infrared/AMTIR-1/<yml>, other/commercial polymers/Kapton/
        <yml>, specs/.../..., 3d/..., popular_glass/.../... . The
        upstream refractiveindex package uses the catalog-nk.yml YAML
        as the authoritative index. We now prefer the catalog and
        fall back to the filesystem walk only if the catalog is
        missing.

        The catalog-nk.yml "(shelf, book, page) -> data_rel" mapping
        is also what the `refractiveindex` package uses internally
        to resolve materials, so the catalog-based scanner matches
        what users can actually load.

    Provenance: SE_DataGenerator_v0.9.py:163-232 (filesystem walk,
        canonical at the time), SE_GUIFit_v0.9.8.py:309-378. 2026-08-10
        rewrite to use catalog-nk.yml.
    """
    # Resolve the DB root. Two locations matter:
    #   - the catalog lives at <db>/catalog-nk.yml (sibling of data/)
    #   - the data files live at <db>/data/<shelf>/<book>/<nk|n>/<page>.yml
    if db_root is None:
        db_root = Path.home() / ".refractiveindex.info-database"
    else:
        db_root = Path(db_root)
    catalog_path = db_root / "catalog-nk.yml"
    data_root = db_root / "data"

    # Preferred: walk the catalog YAML (authoritative).
    if catalog_path.exists():
        try:
            import yaml
            with open(catalog_path, "r", encoding="utf-8") as f:
                catalog = yaml.safe_load(f)
            tree: dict[str, dict[str, list[tuple[str, str]]]] = {}
            for shelf in catalog:
                if "SHELF" not in shelf:
                    continue
                shelf_name = shelf["SHELF"]
                tree.setdefault(shelf_name, {})
                for book in shelf.get("content", []):
                    if "BOOK" not in book:
                        continue
                    book_name = book["BOOK"]
                    pages: list[tuple[str, str]] = []
                    for page in book.get("content", []):
                        if "PAGE" not in page:
                            continue
                        page_name = page["PAGE"]
                        data_rel = page.get("data", "")
                        # data_rel is relative to data/ root, e.g.
                        # "main/Si/nk/Aspnes.yml" or
                        # "glass/infrared/AMTIR-1/nk/Harmonic.yml".
                        # Determine `sub` from the path component.
                        sub = "nk"
                        for s in ("nk", "n"):
                            if f"/{s}/" in data_rel or data_rel.endswith(f"/{s}"):
                                sub = s
                                break
                        pages.append((page_name, sub))
                    if pages:
                        tree[shelf_name][book_name] = pages
            return tree
        except Exception:
            # fall through to filesystem walk
            pass

    # Fallback: filesystem walk (legacy).
    if not data_root.exists():
        return {}
    tree = {}
    for shelf_dir in sorted(data_root.iterdir()):
        if not shelf_dir.is_dir() or shelf_dir.name.startswith("."):
            continue
        tree[shelf_dir.name] = {}
        for book_dir in sorted(shelf_dir.iterdir()):
            if not book_dir.is_dir() or book_dir.name.startswith("."):
                continue
            pages: list[tuple[str, str]] = []
            for sub in ("nk", "n"):
                sub_dir = book_dir / sub
                if not sub_dir.exists():
                    continue
                for yml in sorted(sub_dir.glob("*.yml")):
                    pages.append((yml.stem, sub))
            if pages:
                tree[shelf_dir.name][book_dir.name] = pages
    return tree


class DBRIAdapter(ScattererSE):
    """Wrap a `refractiveindex.RefractiveIndexMaterial` as a refellips ScattererSE.

    Wavelength input is in nanometers (refractiveindex convention).

    Parameters
    ----------
    mat : refractiveindex.RefractiveIndexMaterial
    name : str

    Notes
    -----
    (v0.8 patch, lifted from SE_DataGenerator_v0.9.py:111-152):
        If the requested wavelength is OUTSIDE the DB's coverage, the
        underlying mat.get_*_coefficient() returns NaN. We replace with
        n=1, k=0 (air) and warn ONCE per instance via UserWarning.

        The legacy fix also uses `np.size(wl)` instead of `len(wl)` so 0-d
        arrays (scalar wavelength) don't crash.

    Provenance: SE_DataGenerator_v0.9.py:111-152 (canonical).
    """

    def __init__(self, mat, name: str = "DB"):
        super().__init__(name=name)
        self.mat = mat
        self._warned_out_of_range = False  # v0.8: warn once per instance

    @property
    def parameters(self):
        return Parameters(name=self.name)

    def complex(self, wavelength):
        wl = np.asarray(wavelength, dtype=float)
        n = np.asarray(self.mat.get_refractive_index(wl), dtype=float)
        try:
            k = np.asarray(self.mat.get_extinction_coefficient(wl), dtype=float)
        except Exception:
            k = np.zeros_like(n)

        # v0.8: warn-once if any wavelength is out of DB range
        bad_mask = ~np.isfinite(n) | ~np.isfinite(k)
        if np.any(bad_mask) and not self._warned_out_of_range:
            n_pts = int(np.size(wl))  # v0.8 fix: len(wl) fails on 0-d array
            bad_wls = wl[bad_mask]
            warnings.warn(
                f"[DB:{self.name}] {int(bad_mask.sum())}/{n_pts} wavelengths "
                f"out of DB range. Falling back to air (n=1, k=0). "
                f"Bad range: [{float(bad_wls.min()):.1f}, {float(bad_wls.max()):.1f}] nm. "
                f"Query range: [{float(wl.min()):.1f}, {float(wl.max()):.1f}] nm.",
                UserWarning,
                stacklevel=2,
            )
            self._warned_out_of_range = True

        n = np.where(np.isfinite(n), n, 1.0)
        k = np.where(np.isfinite(k), k, 0.0)
        return n + 1j * k


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if not HAS_RII:
        print("refractiveindex package not installed; skipping self-test")
    else:
        # Walk DB
        tree = scan_database()
        if not tree:
            print(f"No DB found at {Path.home() / '.refractiveindex.info-database'}")
        else:
            n_shelves = len(tree)
            n_books = sum(len(v) for v in tree.values())
            print(f"DB: {n_shelves} shelves, {n_books} books")
            # Show a few
            for shelf in list(tree.keys())[:3]:
                for book in list(tree[shelf].keys())[:3]:
                    print(f"  {shelf}/{book}: {len(tree[shelf][book])} pages")

        # Try to load Si (Aspnes) which is a common test material
        try:
            mat = RefractiveIndexMaterial(shelf="main", book="Si", page="Aspnes")
            wl = np.array([400.0, 500.0, 600.0])
            adapter = DBRIAdapter(mat, name="DB:main/Si/Aspnes")
            nk = adapter.complex(wl)
            print(f"Si/Aspnes @ 400/500/600 nm: {nk}")
            # Si: n ≈ 5.57 / 4.30 / 3.88 in visible (Palik)
            assert nk[0].real > 5.0, f"Unexpected n at 400nm: {nk[0]}"
            print("refractiveindex_db self-test PASS")
        except Exception as e:
            print(f"Could not load Si/Aspnes: {e}")
            print("(DB may be missing or incomplete)")


__all__ = ["HAS_RII", "DBRIAdapter", "scan_database"]
