"""io/refractiveindex_db -- refractiveindex.info DB adapter.

Phase 0 stub.

Provenance:
    scan_database       <- SE_DataGenerator_v0.9.py:163-232 + SE_GUIFit_v0.9.8.py:309-378 (merge)
    DBRIAdapter         <- SE_DataGenerator_v0.9.py:111-152 (canonical -- has _warned_out_of_range flag from v0.8)

Database layout we walk:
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


# TODO[Phase 1]: merge SE_DataGenerator_v0.9.py:163-232 and SE_GUIFit_v0.9.8.py:309-378.
def scan_database(db_root=None):  # pragma: no cover - stub
    """Walk the refractiveindex DB tree.

    Returns
    -------
    dict
        {shelf: {book: [page, ...]}} -- pure data, no MLab/Material objects yet.
    """
    raise NotImplementedError("Phase 1: merge scan_database from both legacy scripts")


# TODO[Phase 1]: extract from SE_DataGenerator_v0.9.py:111-152.
class DBRIAdapter:  # pragma: no cover - stub
    """Wrap a refractiveindex.RefractiveIndexMaterial as a refellips ScattererSE."""

    def __init__(self, mat, name: str = "DB"):
        raise NotImplementedError

    def complex(self, wavelength):  # type: ignore[no-untyped-def]
        # NB: the v0.8 patch adds a _warned_out_of_range flag so we only warn once per
        # material when the requested wavelength is outside the DB's coverage.
        raise NotImplementedError


__all__ = ["DBRIAdapter", "scan_database"]
