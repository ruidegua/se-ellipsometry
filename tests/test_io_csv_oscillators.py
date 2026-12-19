"""Tests for io/csv_oscillators -- CSV I/O for oscillator model parameters.

CSV schema (long format, one row per oscillator-parameter):
    model_idx,kind,pname,value,vary,lb,ub

Round-trip tests exercise every kind in DISPERSION_PRESETS so a CSV
written by the eps-fit dialog's Export button can be read back by the
main panel's Import button without losing information.
"""

from __future__ import annotations

import pytest

from se_ellipsometry.core.dispersion import DISPERSION_PRESETS
from se_ellipsometry.io.csv_oscillators import (
    CSV_HEADER,
    read_oscillators_csv,
    write_oscillators_csv,
)


def _roundtrip(tmp_path, models):
    """Write + read back, return the round-tripped models."""
    path = tmp_path / "osc.csv"
    n = write_oscillators_csv(models, str(path))
    assert n > 0
    back = read_oscillators_csv(str(path))
    return n, back


# ---------------------------------------------------------------------------
# Header / schema
# ---------------------------------------------------------------------------


def test_csv_header_is_canonical():
    """Header is the long-format schema -- writer and reader depend on it."""
    assert CSV_HEADER == ("model_idx", "kind", "pname", "value", "vary", "lb", "ub")


def test_reader_rejects_bad_header(tmp_path):
    """Reader must reject files with the wrong header."""
    path = tmp_path / "bad.csv"
    path.write_text("foo,bar,baz\n1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Bad CSV header"):
        read_oscillators_csv(str(path))


def test_reader_rejects_empty_file(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty CSV file"):
        read_oscillators_csv(str(path))


def test_writer_rejects_unknown_kind(tmp_path):
    """Writer refuses unknown kinds so a typo doesn't silently drop rows."""
    path = tmp_path / "x.csv"
    with pytest.raises(ValueError, match="Unknown kind"):
        write_oscillators_csv(
            [{"kind": "NotARealKind", "params": {"x": 1.0}}],
            str(path),
        )


def test_reader_rejects_unknown_kind(tmp_path):
    path = tmp_path / "bad_kind.csv"
    path.write_text(
        "model_idx,kind,pname,value,vary,lb,ub\n"
        "1,NotARealKind,foo,1.0,True,0.0,10.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown kind"):
        read_oscillators_csv(str(path))


# ---------------------------------------------------------------------------
# Round-trip across every supported kind
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind,params",
    [
        ("Cauchy", {"A": 1.46, "B": 0.005, "C": 0.0}),
        ("Lorentz", {"Am": 2.0, "Br": 0.25, "En": 3.5, "Einf": 1.0}),
        ("Gauss", {"Am": 1.0, "Br": 0.3, "En": 2.0, "Einf": 1.0}),
        ("TaucLorentz", {"Am": 100.0, "C": 1.0, "En": 3.0, "Eg": 1.5, "Einf": 1.0}),
        ("Drude", {"wp": 9.0, "gamma": 0.1, "einf": 1.5}),
        ("Sellmeier", {"Am": 1.0, "En": 0.1, "P": 0.1, "Einf": 1.0}),
    ],
)
def test_round_trip_single_kind(tmp_path, kind, params):
    """Each supported kind round-trips value/bounds/vary intact."""
    n, back = _roundtrip(
        tmp_path,
        [{"kind": kind, "params": params}],
    )
    assert n == len(params)
    assert len(back) == 1
    m = back[0]
    assert m["kind"] == kind
    assert m["params"] == pytest.approx(params)
    # Bounds default to preset
    spec = DISPERSION_PRESETS[kind]
    for pname, (_default_val, default_bounds) in spec.items():
        assert m["bounds"][pname] == pytest.approx(default_bounds)


def test_round_trip_multi_oscillator(tmp_path):
    """Multi-oscillator file: Drude + Lorentz + Cauchy, indices preserved."""
    models = [
        {"kind": "Drude", "params": {"wp": 8.5, "gamma": 0.05, "einf": 1.5},
         "vary": {"wp": True, "gamma": True, "einf": False},
         "bounds": {"wp": (0.1, 100.0), "gamma": (0.001, 10.0), "einf": (0.5, 20.0)}},
        {"kind": "Lorentz", "params": {"Am": 1.2, "Br": 0.3, "En": 2.5, "Einf": 1.0}},
        {"kind": "Cauchy", "params": {"A": 1.46, "B": 0.005, "C": 0.0}},
    ]
    n, back = _roundtrip(tmp_path, models)
    assert n == sum(len(m["params"]) for m in models)
    assert len(back) == 3
    assert [m["kind"] for m in back] == ["Drude", "Lorentz", "Cauchy"]
    # Drude vary False survived the round trip
    assert back[0]["vary"]["einf"] is False
    assert back[0]["vary"]["wp"] is True
    # Custom bounds survived
    assert back[0]["bounds"]["wp"] == pytest.approx((0.1, 100.0))


def test_round_trip_vary_coercion(tmp_path):
    """vary column accepts True/False (and 1/0/y/n) on read."""
    path = tmp_path / "vary.csv"
    path.write_text(
        "model_idx,kind,pname,value,vary,lb,ub\n"
        "1,Drude,wp,5.0,true,0.1,30.0\n"
        "1,Drude,gamma,0.1,0,0.001,5.0\n"
        "1,Drude,einf,1.5,yes,0.5,20.0\n",
        encoding="utf-8",
    )
    back = read_oscillators_csv(str(path))
    assert back[0]["vary"]["wp"] is True
    assert back[0]["vary"]["gamma"] is False
    assert back[0]["vary"]["einf"] is True


def test_round_trip_with_refnx_interval_bounds(tmp_path):
    """refnx's Parameter.bounds is an Interval, not a plain tuple.

    The writer and reader must accept it (otherwise the GUI can't pass
    the substrate's per-parameter bounds straight from the refnx
    Parameter objects).
    """
    from refnx.analysis import Parameter

    # Build an Interval via Parameter -- exercise the real refnx API
    p = Parameter(value=1.0, bounds=(0.0, 10.0))
    interval = p.bounds  # refnx.analysis.bounds.Interval
    assert hasattr(interval, "lb") and hasattr(interval, "ub"), (
        "refnx API has changed; update the csv_oscillators module to "
        "handle the new bounds type"
    )

    path = tmp_path / "interval.csv"
    n = write_oscillators_csv(
        [{"kind": "Lorentz", "params": {"Am": 1.0, "Br": 0.25, "En": 2.0, "Einf": 1.0},
          "bounds": {"Am": interval, "Br": (0.001, 5.0), "En": (0.1, 10.0),
                     "Einf": (0.5, 10.0)}}],
        str(path),
    )
    assert n == 4
    back = read_oscillators_csv(str(path))
    assert back[0]["bounds"]["Am"] == pytest.approx((0.0, 10.0))


# ---------------------------------------------------------------------------
# Completeness validation
# ---------------------------------------------------------------------------


def test_reader_rejects_incomplete_oscillator(tmp_path):
    """Reader fails if an oscillator is missing a required parameter."""
    path = tmp_path / "incomplete.csv"
    path.write_text(
        "model_idx,kind,pname,value,vary,lb,ub\n"
        "1,Cauchy,A,1.5,True,1.0,3.0\n"
        # missing B and C
        "",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing"):
        read_oscillators_csv(str(path))


def test_reader_rejects_conflicting_kinds(tmp_path):
    """Two rows with the same model_idx must agree on kind."""
    path = tmp_path / "conflict.csv"
    path.write_text(
        "model_idx,kind,pname,value,vary,lb,ub\n"
        "1,Cauchy,A,1.5,True,1.0,3.0\n"
        "1,Lorentz,Am,5.0,True,0.001,200.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Conflicting kinds"):
        read_oscillators_csv(str(path))


def test_reader_skips_unknown_param_names(tmp_path):
    """Legacy/unknown pname values are silently skipped on read."""
    path = tmp_path / "extra.csv"
    path.write_text(
        "model_idx,kind,pname,value,vary,lb,ub\n"
        "1,Cauchy,A,1.5,True,1.0,3.0\n"
        "1,Cauchy,B,0.005,True,-0.5,0.5\n"
        "1,Cauchy,C,0.0,True,-0.1,0.1\n"
        "1,Cauchy,LegacyParam,99.0,True,0.0,100.0\n",  # not in preset
        encoding="utf-8",
    )
    back = read_oscillators_csv(str(path))
    assert len(back) == 1
    assert set(back[0]["params"]) == {"A", "B", "C"}


def test_reader_accepts_empty_data_after_header(tmp_path):
    """CSV with just a header (no data rows) returns []."""
    path = tmp_path / "header_only.csv"
    path.write_text(",".join(CSV_HEADER) + "\n", encoding="utf-8")
    assert read_oscillators_csv(str(path)) == []
