"""cli/gen -- CLI: synthesize (Psi, Delta) from a structure YAML + write CSV.

Phase 6: minimal viable CLI. Produces a 5-column CSV (energy, wl, aoi, psi, delta)
from a structure defined in a YAML file.

Usage:
    python -m se_ellipsometry gen --stack stack.yaml \\
        --aoi 60,65,70,75 --wl 300,800 --out synth.csv

    # Use the API directly without YAML
    python -c "
    from se_ellipsometry import generate, Structure, Layer, layer_substrate, layer_air, DispersionModel
    sub = layer_substrate(source='model')
    dm = DispersionModel('Lorentz')
    dm.param_dict['Am'].value = 5.0
    sub.dispersion_models = [dm]
    s = Structure([sub, layer_air()])
    print(generate(s, 70.0, (400, 800))[0].shape)
    "
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from se_ellipsometry.core.layer import DispersionModel, Layer, layer_air, layer_substrate
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.io.csv_io import write_se_csv
from se_ellipsometry.optics.se_forward import generate


def _build_structure_from_yaml(spec: dict[str, Any]) -> Structure:
    """Build a Structure from a YAML dict.

    Expected schema:
        layers:
          - {name: sub, source: model|db|csv, kind: Cauchy|Lorentz|..., params: {...}}
          - {name: air}        # ambient (auto-detected by is_ambient=True)

    Sources:
        - model: requires `kind` + `params`. Dispersion model with optional `params`.
        - db: requires `shelf`, `book`, `page`.
        - csv: requires `path`.
        - mixed: requires `sub_a`, `sub_b`, `vf_B` (each a sub-spec).
    """
    layers = []
    for raw in spec["layers"]:
        name = raw["name"]
        source = raw.get("source", "model")
        is_sub = raw.get("is_substrate", False)
        is_amb = raw.get("is_ambient", False)

        if is_amb:
            layers.append(layer_air())
            layers[-1].name = name
            continue

        if source == "db":
            layer = layer_substrate(source="db") if is_sub else Layer(name=name, source="db")
            layer.db_shelf = raw["shelf"]
            layer.db_book = raw["book"]
            layer.db_page = raw["page"]
        elif source == "csv":
            layer = Layer(name=name, source="csv")
            layer.csv_path = raw["path"]
        elif source == "csv_osi":
            from se_ellipsometry.core.layer import layer_csv_osi

            layer = layer_csv_osi(raw["path"], name=name)
            if is_sub:
                layer.is_substrate = True
        elif source == "model":
            layer = layer_substrate(source="model") if is_sub else Layer(name=name, source="model")
            kind = raw.get("kind", "Cauchy")
            dm = DispersionModel(kind)
            for pname, val in raw.get("params", {}).items():
                if pname in dm.param_dict:
                    dm.param_dict[pname].value = float(val)
            layer.dispersion_models = [dm]
        else:
            raise ValueError(f"Unsupported source: {source!r}")
        layer.name = name
        if "thickness_ang" in raw and layer.thickness_param is not None:
            layer.thickness_param.value = float(raw["thickness_ang"])
            layer.thickness = float(raw["thickness_ang"])  # keep in sync
        layers.append(layer)

    return Structure(layers)


def gen_main(argv: list[str]) -> int:
    """CLI entry point for `python -m se_ellipsometry gen`."""
    parser = argparse.ArgumentParser(
        prog="python -m se_ellipsometry gen",
        description="Synthesize (Psi, Delta) from a multi-layer structure YAML.",
    )
    parser.add_argument(
        "--stack", required=True, type=Path,
        help="YAML file describing the stack",
    )
    parser.add_argument(
        "--aoi", default="70", type=str,
        help="Comma-separated AOIs in degrees (e.g. '60,65,70,75'). Default 70.",
    )
    parser.add_argument(
        "--wl", default="400,800", type=str,
        help="Wavelength range in nm as 'min,max'. Default 400,800.",
    )
    parser.add_argument(
        "--n-points", default=200, type=int,
        help="Number of wavelength points. Default 200.",
    )
    parser.add_argument(
        "--out", required=True, type=Path,
        help="Output CSV path",
    )
    args = parser.parse_args(argv)

    # Parse args
    if not args.stack.exists():
        print(f"ERROR: stack file not found: {args.stack}", file=sys.stderr)
        return 2
    aois = [float(s) for s in args.aoi.split(",")]
    wl_min, wl_max = (float(s) for s in args.wl.split(","))
    wl = np.linspace(wl_min, wl_max, args.n_points)

    # Load + build
    spec = yaml.safe_load(args.stack.read_text(encoding="utf-8"))
    structure = _build_structure_from_yaml(spec)

    # Generate
    wl_out, psi, delta = generate(structure, aois, wl)
    energies = 1240.0 / wl_out

    # Handle 1-AOI vs multi-AOI output shapes.
    # generate() returns psi/delta as (N,) for 1 AOI and (N, A) for >1 AOI.
    if psi.ndim == 1:
        psi = psi.reshape(-1, 1)
        delta = delta.reshape(-1, 1)
        n_aoi = 1
    else:
        n_aoi = psi.shape[1]

    # Write 5-column CSV: repeat aoi for each wavelength
    aoi_arr = np.asarray(aois)
    aoi_col = np.tile(aoi_arr, wl_out.shape[0])
    psi_col = psi.flatten()
    delta_col = delta.flatten()
    wl_col = np.tile(wl_out, n_aoi)
    e_col = np.tile(energies, n_aoi)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_se_csv(
        args.out, wl_col, aoi_col, psi_col, delta_col,
        energy_eV=e_col,
        header_comments=[
            f"stack: {args.stack.name}",
            f"AOIs: {aois}",
            f"wavelength: {wl_min}..{wl_max} nm ({args.n_points} pts)",
        ],
    )
    print(f"Wrote {len(wl_out) * len(aois)} rows to {args.out}")
    return 0


__all__ = ["_build_structure_from_yaml", "gen_main"]
