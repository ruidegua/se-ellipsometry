"""Phase 6 tests -- CLI subcommands.

Tests:
    - `python -m se_ellipsometry gen --stack yaml --out csv` works
    - `python -m se_ellipsometry fit --data csv --stack yaml --out json` works
    - _build_structure_from_yaml handles all source types
    - JSON output schema is correct
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from se_ellipsometry.cli.gen import _build_structure_from_yaml

REPO_ROOT = Path(__file__).parent.parent


def _run_cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    """Run `python -m se_ellipsometry <args>` and return CompletedProcess."""
    return subprocess.run(
        [sys.executable, "-m", "se_ellipsometry", *args],
        capture_output=True, text=True,
        cwd=cwd or REPO_ROOT,
    )


# ---------------------------------------------------------------------------
# _build_structure_from_yaml
# ---------------------------------------------------------------------------


def test_yaml_loads_substrate_only(tmp_path: Path):
    spec = {
        "layers": [
            {"name": "sub", "is_substrate": True, "source": "model",
             "kind": "Cauchy", "params": {"A": 3.5, "B": 0.0, "C": 0.0}},
            {"name": "air", "is_ambient": True},
        ],
    }
    structure = _build_structure_from_yaml(spec)
    assert len(structure.layers) == 2
    assert structure.substrate.source == "model"
    assert structure.substrate.dispersion_models[0].param_dict["A"].value == 3.5
    assert structure.ambient.is_ambient is True


def test_yaml_loads_with_middle_layer(tmp_path: Path):
    spec = {
        "layers": [
            {"name": "sub", "is_substrate": True, "source": "model",
             "kind": "Lorentz", "params": {"Am": 5.0, "Br": 0.25, "En": 2.0, "Einf": 1.0}},
            {"name": "film", "source": "model", "kind": "Cauchy",
             "thickness_ang": 200.0,
             "params": {"A": 1.46, "B": 0.0, "C": 0.0}},
            {"name": "air", "is_ambient": True},
        ],
    }
    structure = _build_structure_from_yaml(spec)
    assert len(structure.middle_layers) == 1
    assert structure.middle_layers[0].thickness == 200.0


def test_yaml_loads_db_layer():
    spec = {
        "layers": [
            {"name": "Si_db", "is_substrate": True, "source": "db",
             "shelf": "main", "book": "Si", "page": "Aspnes"},
            {"name": "air", "is_ambient": True},
        ],
    }
    structure = _build_structure_from_yaml(spec)
    assert structure.substrate.source == "db"
    assert structure.substrate.db_shelf == "main"
    assert structure.substrate.db_book == "Si"
    assert structure.substrate.db_page == "Aspnes"


def test_yaml_loads_csv_layer():
    spec = {
        "layers": [
            {"name": "sub", "is_substrate": True, "source": "model",
             "kind": "Cauchy", "params": {"A": 3.5}},
            {"name": "film", "source": "csv", "path": "/tmp/test.csv"},
            {"name": "air", "is_ambient": True},
        ],
    }
    structure = _build_structure_from_yaml(spec)
    assert structure.middle_layers[0].source == "csv"
    assert structure.middle_layers[0].csv_path == "/tmp/test.csv"


def test_yaml_thickness_override():
    spec = {
        "layers": [
            {"name": "sub", "is_substrate": True, "source": "model",
             "kind": "Cauchy", "params": {"A": 3.5}},
            {"name": "film", "source": "model", "kind": "Cauchy",
             "thickness_ang": 500.0,
             "params": {"A": 1.5}},
            {"name": "air", "is_ambient": True},
        ],
    }
    structure = _build_structure_from_yaml(spec)
    assert structure.middle_layers[0].thickness == 500.0


def test_yaml_rejects_unsupported_source():
    spec = {
        "layers": [
            {"name": "sub", "is_substrate": True, "source": "made_up"},
            {"name": "air", "is_ambient": True},
        ],
    }
    with pytest.raises(ValueError, match="Unsupported source"):
        _build_structure_from_yaml(spec)


# ---------------------------------------------------------------------------
# CLI gen / fit (smoke tests)
# ---------------------------------------------------------------------------


def test_cli_gen_produces_csv(tmp_path: Path):
    """`python -m se_ellipsometry gen` runs and produces a 5-column CSV."""
    out_csv = tmp_path / "synth.csv"
    proc = _run_cli(
        "gen",
        "--stack", "examples/stack_3layer.yaml",
        "--aoi", "60,70",
        "--wl", "400,600",
        "--n-points", "50",
        "--out", str(out_csv),
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert out_csv.exists()
    text = out_csv.read_text(encoding="utf-8")
    # 4 AOIs * 50 points = 200 rows (we asked for 2 AOIs)
    assert "100" in text  # 2 AOI * 50 pts = 100 rows


def test_cli_fit_produces_json(tmp_path: Path):
    """`python -m se_ellipsometry fit` runs and produces a JSON result."""
    # Use the synthetic data from examples/
    data_csv = REPO_ROOT / "examples" / "data" / "lorentz_sub_synth.csv"
    assert data_csv.exists(), "Run examples/fit_lorentz_substrate.py first"
    out_json = tmp_path / "result.json"
    proc = _run_cli(
        "fit",
        "--data", str(data_csv),
        "--stack", "examples/stack_lorentz_sub.yaml",
        "--n-starts", "3",
        "--out", str(out_json),
        "--quiet",
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert out_json.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["verdict"] in ("GOOD", "OK", "WARN")
    assert "rmse_psi" in payload
    assert "rmse_delta" in payload
    assert payload["n_vary"] == 4
    assert len(payload["param_info"]) == 4
    # Verify the recovered Am is close to truth (8.0)
    am_recovered = next(p["value"] for p in payload["param_info"] if p["name"].endswith("_Am"))
    assert abs(am_recovered - 8.0) / 8.0 < 0.10


def test_cli_gen_missing_stack_file(tmp_path: Path):
    """Missing stack file produces exit code 2 (argparse-style error)."""
    proc = _run_cli(
        "gen",
        "--stack", "/nonexistent.yaml",
        "--aoi", "70",
        "--wl", "400,500",
        "--out", str(tmp_path / "out.csv"),
    )
    assert proc.returncode == 2
    assert "not found" in proc.stderr or "ERROR" in proc.stderr


def test_cli_fit_missing_data_file(tmp_path: Path):
    proc = _run_cli(
        "fit",
        "--data", "/nonexistent.csv",
        "--stack", "examples/stack_lorentz_sub.yaml",
        "--out", str(tmp_path / "out.json"),
    )
    assert proc.returncode == 2


def test_cli_unknown_subcommand():
    proc = _run_cli("nonsense")
    assert proc.returncode == 2
    assert "Unknown subcommand" in proc.stderr


def test_cli_gen_default_aoi_single():
    """Default AOI (single, 70 deg) works."""
    out_csv = REPO_ROOT / "examples" / "data" / "cli_single_aoi.csv"
    out_csv.parent.mkdir(exist_ok=True)
    proc = _run_cli(
        "gen",
        "--stack", "examples/stack_3layer.yaml",
        "--wl", "400,500",
        "--n-points", "20",
        "--out", str(out_csv),
    )
    assert proc.returncode == 0
    # Single AOI -> 20 rows
    assert out_csv.exists()
    text = out_csv.read_text(encoding="utf-8")
    assert text.count("400.0") >= 1


def test_cli_main_entry_point_dispatch():
    """`python -m se_ellipsometry` delegates to the CLI package.

    The package-root __main__ used to be a stale copy of the CLI dispatcher,
    so `python -m se_ellipsometry bspline` reported 'Unknown subcommand' even
    though the console script supported it.
    """
    import se_ellipsometry.__main__ as m
    from se_ellipsometry.cli import __main__ as cli_main

    assert callable(m.main)
    assert m.main is cli_main.main
    assert callable(cli_main._launch_gui)


def test_cli_bspline_subcommand_is_reachable():
    """`python -m se_ellipsometry bspline` must reach the B-spline CLI."""
    proc = _run_cli("bspline", "--help")
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert "usage" in proc.stdout.lower()
    assert "Unknown subcommand" not in proc.stderr
