"""io/csv_io -- 4-/5-column ellipsometry CSV reader and writer.

Phase 2: extracted from the legacy scripts.

Provenance:
    read_se_csv       <- SE_GUIFit_v0.9.8.py:661-680 (_read_data_file)
                         + auto-detect for the 5-column format written by
                         SE_DataGenerator_v0.9.py:1599-1623 (export_csv)
    write_se_csv      <- SE_DataGenerator_v0.9.py:1599-1623 (export_csv)
    export_dat        <- SE_DataGenerator_v0.9.py:1625-1645 (export_dat)

Supported formats:

    4-column (legacy SE_GUIFit reader, fits read_se_csv):
        wavelength_nm  aoi_deg  psi_deg  delta_deg

    5-column (legacy SE_DataGenerator writer):
        energy_eV  wavelength_nm  aoi_deg  psi_deg  delta_deg

    read_se_csv auto-detects: if the file has 5 numeric columns and column 0
    is in [0.1, 12.0] (typical photon energy range in eV), it is parsed as
    5-column; otherwise the first 4 columns are used.

    write_se_csv writes the 4-column format by default (matches what SE_GUIFit
    reads). Pass energy_eV explicitly to write the 5-column format (matches
    what SE_DataGenerator exports).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def read_se_csv(path: str | Path) -> pd.DataFrame:
    """Read a 4- or 5-column ellipsometry CSV.

    Parameters
    ----------
    path : str | Path

    Returns
    -------
    pandas.DataFrame
        Always with columns: wavelength_nm, aoi_deg, psi_deg, delta_deg.
        If the source file has an energy_eV column, that is included too.
        Comment lines starting with '#' are skipped.
    """
    path = Path(path)
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.replace(",", " ").split()
            try:
                vals = [float(p) for p in parts]
            except ValueError:
                continue
            rows.append(vals)
    if not rows:
        raise ValueError(f"No valid data rows in {path}")

    arr = np.asarray(rows, dtype=float)
    n_cols = arr.shape[1]
    if n_cols < 4:
        raise ValueError(
            f"Expected >= 4 columns, got {n_cols} in {path}"
        )

    # Auto-detect 5-column format: column 0 is in [0.1, 12] eV
    is_five_col = n_cols >= 5 and 0.1 < arr[:, 0].mean() < 12.0
    if is_five_col:
        out = {
            "energy_eV": arr[:, 0],
            "wavelength_nm": arr[:, 1],
            "aoi_deg": arr[:, 2],
            "psi_deg": arr[:, 3],
            "delta_deg": arr[:, 4],
        }
    else:
        out = {
            "wavelength_nm": arr[:, 0],
            "aoi_deg": arr[:, 1],
            "psi_deg": arr[:, 2],
            "delta_deg": arr[:, 3],
        }
    return pd.DataFrame(out)


def write_se_csv(
    path: str | Path,
    wavelength_nm: np.ndarray,
    aoi_deg: np.ndarray,
    psi_deg: np.ndarray,
    delta_deg: np.ndarray,
    energy_eV: np.ndarray | None = None,
    *,
    header_comments: list[str] | None = None,
    version: str = "se-ellipsometry",
) -> None:
    """Write an ellipsometry CSV.

    Parameters
    ----------
    path : str | Path
    wavelength_nm, aoi_deg, psi_deg, delta_deg : ndarray
        Same length per-wavelength; broadcast as needed.
    energy_eV : ndarray, optional
        If provided, write the 5-column format (matches legacy
        SE_DataGenerator exporter). Otherwise write the 4-column format.
    header_comments : list[str], optional
        Lines prefixed with '#' written at the top of the file.
    version : str
        Identifier for the '# version' comment.

    Provenance: SE_DataGenerator_v0.9.py:1599-1623 (5-column format).
    """
    path = Path(path)
    wl = np.asarray(wavelength_nm, dtype=float)
    aoi = np.asarray(aoi_deg, dtype=float)
    psi = np.asarray(psi_deg, dtype=float)
    delta = np.asarray(delta_deg, dtype=float)

    if energy_eV is not None:
        e = np.asarray(energy_eV, dtype=float)
        cols = [e, wl, aoi, psi, delta]
        header = "# Energy(eV), Wavelength(nm), AOI(deg), Psi(deg), Delta(deg)"
    else:
        cols = [wl, aoi, psi, delta]
        header = "# Wavelength(nm), AOI(deg), Psi(deg), Delta(deg)"

    with path.open("w", encoding="utf-8") as f:
        f.write(f"# {version}\n")
        if header_comments:
            for line in header_comments:
                f.write(f"# {line}\n")
        f.write(header + "\n")
        # Write row-by-row to avoid np.savetxt weirdness with multi-dim
        n = len(wl)
        for i in range(n):
            row = ", ".join(f"{c[i]:.6f}" for c in cols)
            f.write(row + "\n")


def export_dat(
    path: str | Path,
    wavelength_nm: np.ndarray,
    aoi_deg: np.ndarray,
    psi_deg: np.ndarray,
    delta_deg: np.ndarray,
) -> None:
    """Write a tab/space-delimited DAT (no header, 4 columns).

    Same schema as the 4-column CSV. Provenance: SE_DataGenerator_v0.9.py:1625-1645.
    """
    path = Path(path)
    wl = np.asarray(wavelength_nm, dtype=float)
    aoi = np.asarray(aoi_deg, dtype=float)
    psi = np.asarray(psi_deg, dtype=float)
    delta = np.asarray(delta_deg, dtype=float)
    n = len(wl)
    with path.open("w", encoding="utf-8") as f:
        for i in range(n):
            f.write(f"{wl[i]:.6f} {aoi[i]:.4f} {psi[i]:.6f} {delta[i]:.6f}\n")


__all__ = ["export_dat", "read_se_csv", "write_se_csv"]


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import tempfile

    # Write + read roundtrip with both formats
    wl = np.linspace(400, 800, 21)
    aoi = np.full_like(wl, 70.0)
    psi = np.linspace(10, 30, 21)
    delta = np.linspace(100, 200, 21)
    e = 1240.0 / wl

    with tempfile.TemporaryDirectory() as d:
        # 4-column format
        p4 = Path(d) / "data4.csv"
        write_se_csv(p4, wl, aoi, psi, delta)
        df4 = read_se_csv(p4)
        assert list(df4.columns) == ["wavelength_nm", "aoi_deg", "psi_deg", "delta_deg"]
        assert len(df4) == 21

        # 5-column format
        p5 = Path(d) / "data5.csv"
        write_se_csv(p5, wl, aoi, psi, delta, energy_eV=e)
        df5 = read_se_csv(p5)
        assert "energy_eV" in df5.columns
        assert "wavelength_nm" in df5.columns
        assert len(df5) == 21
        # Energy + wavelength sanity
        assert abs(df5["energy_eV"][0] - 1240.0 / 400.0) < 1e-3

        # DAT
        p_dat = Path(d) / "data.dat"
        export_dat(p_dat, wl, aoi, psi, delta)
        assert p_dat.read_text(encoding="utf-8").count("\n") == 21

        # Header comments preserved
        p_cm = Path(d) / "cm.csv"
        write_se_csv(p_cm, wl, aoi, psi, delta, header_comments=["stack: air|SiO2|Si", "AOI: 70"])
        first_lines = p_cm.read_text(encoding="utf-8").split("\n")[:3]
        assert any("stack:" in line for line in first_lines)
        assert any("AOI:" in line for line in first_lines)

    print("csv_io self-test PASS")
