"""io/csv_oscillators -- CSV I/O for oscillator model parameters.

Schema (long format, one row per oscillator-parameter):

    model_idx,kind,pname,value,vary,lb,ub

- model_idx : 1-based oscillator index (matches the legacy SE_GUIFit naming
              `Lorentz1`, `Drude2`, etc.). When reading, rows are grouped by
              this index; when writing, oscillators are enumerated in the
              order they appear in the source list.
- kind      : 'Lorentz' / 'Gauss' / 'TaucLorentz' / 'Drude' / 'Cauchy' /
              'Sellmeier'.
- pname     : parameter name (e.g. 'Am', 'Br', 'En', 'Einf', 'wp').
- value     : current parameter value (float).
- vary      : 'True' / 'False' (case-insensitive on read; writer emits
              'True' / 'False').
- lb, ub    : lower and upper parameter bounds.

Example (Drude + 1 Lorentz):

    model_idx,kind,pname,value,vary,lb,ub
    1,Drude,wp,8.5,True,0.1,100.0
    1,Drude,gamma,0.05,True,0.001,10.0
    1,Drude,einf,1.0,False,0.5,20.0
    2,Lorentz,Am,5.0,True,0.001,200.0
    2,Lorentz,Br,0.25,True,0.005,10.0
    2,Lorentz,En,2.0,True,0.05,15.0
    2,Lorentz,Einf,1.0,False,0.5,20.0

Why long format (vs wide)?
- Number of parameters per kind varies (Cauchy has 3, TaucLorentz has 5).
- Wide format would need per-kind schemas; long format is uniform.
- Easy to extend to new oscillator kinds without breaking readers.
- Matches the structure used by the optimizer's `param_info` list.
"""

from __future__ import annotations

import csv
from pathlib import Path

from se_ellipsometry.core.dispersion import DISPERSION_PRESETS

# Canonical CSV header. Order matters (used by both writer and reader).
CSV_HEADER = ("model_idx", "kind", "pname", "value", "vary", "lb", "ub")


def write_oscillators_csv(
    models: list[dict],
    path: str | Path,
) -> int:
    """Write a list of oscillator models to a CSV file.

    Parameters
    ----------
    models : list of dict
        Each item must have:
          - 'kind' : str  (must be a key in DISPERSION_PRESETS)
          - 'params': dict mapping pname -> value
        Optional:
          - 'vary'  : dict mapping pname -> bool (default: from preset)
          - 'bounds': dict mapping pname -> (lb, ub) (default: from preset)
    path : path-like
        Destination. Overwritten if it exists.

    Returns
    -------
    n_rows : int
        Number of data rows written (excluding the header).
    """
    n_rows = 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        for i, m in enumerate(models, start=1):
            kind = m["kind"]
            if kind not in DISPERSION_PRESETS:
                raise ValueError(
                    f"Unknown kind {kind!r}; expected one of "
                    f"{sorted(DISPERSION_PRESETS)}"
                )
            spec = DISPERSION_PRESETS[kind]
            vary = m.get("vary", {})
            bounds = m.get("bounds", {})
            for pname, val in m["params"].items():
                if pname not in spec:
                    continue  # skip unknown params (e.g. legacy columns)
                _default_val, default_bounds = spec[pname]
                # DISPERSION_PRESETS doesn't carry vary defaults -- if the
                # caller doesn't override, default to True (most fit params
                # are varied; the GUI may toggle them off after import).
                default_vary = True
                v_vary = vary.get(pname, default_vary)
                # refnx Parameter.bounds is an Interval, not a plain tuple.
                # Normalize so we always get a (lb, ub) pair.
                v_bnd = bounds.get(pname, default_bounds)
                if hasattr(v_bnd, "lb") and hasattr(v_bnd, "ub"):
                    v_lb, v_ub = float(v_bnd.lb), float(v_bnd.ub)
                else:
                    v_lb, v_ub = float(v_bnd[0]), float(v_bnd[1])
                w.writerow([i, kind, pname, val, bool(v_vary), v_lb, v_ub])
                n_rows += 1
    return n_rows


def dispersion_models_to_dicts(models) -> list[dict]:
    """Convert a list of DispersionModel objects into the dict-list shape
    that write_oscillators_csv() expects.

    Inverse of `read_oscillators_csv()` + `import_oscillators_to_layer()`:
    used to **export** a populated substrate (or any layer) back to a
    portable CSV that the existing Import-oscillators workflow can load
    in a future session.

    The returned list has one dict per oscillator, each with:
        - 'kind'   : str
        - 'params' : {pname: float}
        - 'vary'   : {pname: bool}
        - 'bounds' : {pname: (lb, ub)}

    `dispersion_models` may be any iterable; non-DispersionModel entries
    are skipped with a warning.  Empty input -> empty list.

    Parameters
    ----------
    models : iterable
        Typically `layer.dispersion_models`. Each element must have
        `.kind` (str) and `.param_dict` (dict[pname, refnx.Parameter]).

    Returns
    -------
    list of dict, one per oscillator
    """
    from se_ellipsometry.core.layer import DispersionModel

    out: list[dict] = []
    for m in models:
        if not isinstance(m, DispersionModel):
            continue
        params: dict[str, float] = {}
        vary: dict[str, bool] = {}
        bounds: dict[str, tuple[float, float]] = {}
        for pname, p in m.param_dict.items():
            params[pname] = float(p.value)
            vary[pname] = bool(p.vary)
            b = p.bounds
            if hasattr(b, "lb") and hasattr(b, "ub"):
                bounds[pname] = (float(b.lb), float(b.ub))
            else:
                bounds[pname] = (float(b[0]), float(b[1]))
        out.append({"kind": m.kind, "params": params, "vary": vary, "bounds": bounds})
    return out


def _coerce_bool(s: str) -> bool:
    return str(s).strip().lower() in ("true", "1", "yes", "y", "t")


def read_oscillators_csv(path: str | Path) -> list[dict]:
    """Read a CSV file (long format) into a list of oscillator models.

    Returns
    -------
    list of dict, one per oscillator, sorted by 1-based model_idx:
      - 'kind'   : str
      - 'params' : {pname: float}
      - 'bounds' : {pname: (lb, ub)}
      - 'vary'   : {pname: bool}

    Raises
    ------
    ValueError
        If the file is empty / has the wrong header, if any row has an
        unknown kind, if two rows with the same model_idx disagree on
        kind, or if any oscillator is missing a required parameter
        (compared against DISPERSION_PRESETS).
    """
    with open(path, encoding="utf-8") as f:
        r = csv.reader(f)
        try:
            header = next(r)
        except StopIteration:
            raise ValueError(f"Empty CSV file: {path}") from None
        if tuple(header) != CSV_HEADER:
            raise ValueError(
                f"Bad CSV header {header!r}; expected {list(CSV_HEADER)!r}. "
                f"Did you export this file with write_oscillators_csv()?"
            )
        rows = list(r)

    if not rows:
        return []

    by_idx: dict[int, dict] = {}
    for row in rows:
        if len(row) != len(CSV_HEADER):
            raise ValueError(f"Bad row (wrong column count): {row!r}")
        idx_s, kind, pname, val_s, vary_s, lb_s, ub_s = row
        idx = int(idx_s)
        value = float(val_s)
        vary = _coerce_bool(vary_s)
        lb, ub = float(lb_s), float(ub_s)

        if kind not in DISPERSION_PRESETS:
            raise ValueError(f"Unknown kind {kind!r} in row {row!r}")
        spec = DISPERSION_PRESETS[kind]
        if pname not in spec:
            continue  # unknown param for this kind -- skip silently

        if idx not in by_idx:
            by_idx[idx] = {"kind": kind, "params": {}, "bounds": {}, "vary": {}}
        if by_idx[idx]["kind"] != kind:
            raise ValueError(
                f"Conflicting kinds for model_idx={idx}: "
                f"{by_idx[idx]['kind']!r} vs {kind!r}"
            )
        by_idx[idx]["params"][pname] = value
        by_idx[idx]["bounds"][pname] = (lb, ub)
        by_idx[idx]["vary"][pname] = vary

    # Validate completeness: every oscillator must have all spec params.
    out: list[dict] = []
    for idx in sorted(by_idx):
        m = by_idx[idx]
        kind = m["kind"]
        spec = DISPERSION_PRESETS[kind]
        required = set(spec)
        present = set(m["params"])
        missing = required - present
        extra = present - required
        if missing or extra:
            raise ValueError(
                f"Oscillator #{idx} ({kind}) params mismatch: "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )
        out.append(m)

    return out


__all__ = [
    "CSV_HEADER",
    "dispersion_models_to_dicts",
    "read_oscillators_csv",
    "write_oscillators_csv",
]
