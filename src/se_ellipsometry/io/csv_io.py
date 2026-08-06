"""io/csv_io -- 4-column (wl_nm, aoi, psi, delta) reader and writer.

Phase 0 stub.

Provenance:
    read_se_csv   <- SE_GUIFit_v0.9.8.py:661-680 (_read_data_file)
    write_se_csv  <- SE_DataGenerator_v0.9.py:1599-1623 (export_csv)
    export_dat    <- SE_DataGenerator_v0.9.py:1625-1645

Output format (matches both legacy scripts):

    wavelength_nm  aoi_deg  psi_deg  delta_deg
    300.0          70.0     12.345   234.567
    ...

We use pandas DataFrames for symmetry with se_inversion.invert_dataframe
and to ease downstream pipelines.
"""

from __future__ import annotations


# TODO[Phase 2]: extract from SE_GUIFit_v0.9.8.py:661-680.
def read_se_csv(path):  # pragma: no cover - stub
    """Read a 4-column ellipsometry CSV.

    Returns
    -------
    pandas.DataFrame
        Columns: wavelength_nm, aoi_deg, psi_deg, delta_deg.
        Delta convention detected by optics.se_inversion.detect_delta_convention.
    """
    raise NotImplementedError("Phase 2: extract from SE_GUIFit_v0.9.8.py")


# TODO[Phase 2]: extract from SE_DataGenerator_v0.9.py:1599-1623.
def write_se_csv(path, wavelength_nm, aoi_deg, psi_deg, delta_deg):  # pragma: no cover - stub
    """Write a 4-column ellipsometry CSV."""
    raise NotImplementedError("Phase 2: extract from SE_DataGenerator_v0.9.py")


# TODO[Phase 2]: extract from SE_DataGenerator_v0.9.py:1625-1645.
def export_dat(path, wavelength_nm, aoi_deg, psi_deg, delta_deg):  # pragma: no cover - stub
    """Write a tab/space-delimited DAT (same schema, no header)."""
    raise NotImplementedError("Phase 2: extract from SE_DataGenerator_v0.9.py")


__all__ = ["export_dat", "read_se_csv", "write_se_csv"]
