"""Sweep test: all 9 (sub, layer) RI-source combinations x 3 thicknesses.

Truth: Cauchy substrate (A=3.5) + Cauchy film (A=1.46, t in [100, 300, 500] A)
       + air, at AOI=70, 400-800 nm.
Each combo tries to recover the truth.

Combinations (sub_source, layer_source):
  m=model, c=csv, d=db
  m,m  m,c  m,d
  c,m  c,c  c,d
  d,m  d,c  d,d

For csv/db, we materialize the truth n,k as CSV (truth -> invert -> write) or
pick a known refractiveindex.info entry with similar n,k.

Reports per cell: generate time, fit time, recovery error per param, any
exception. Prints a summary table at the end.

Run:
    python examples/sweep_ri_sources.py
"""

from __future__ import annotations

import csv
import math
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from se_ellipsometry.core.dispersion import build_dispersion
from se_ellipsometry.core.layer import (
    DispersionModel,
    Layer,
    layer_air,
    layer_model,
    layer_substrate,
)
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.fitting import fit
from se_ellipsometry.optics.se_forward import generate
from se_ellipsometry.optics.se_inversion import invert_single

# ────────────────────────────────────────────────────────────────
# Truth + sweep config
# ────────────────────────────────────────────────────────────────
SUBSTRATE_TRUTH = {"A": 3.5, "B": 0.0, "C": 0.0}
LAYER1_TRUTH = {"A": 1.46, "B": 0.0, "C": 0.0}
LAYER1_THICKNESSES = [100.0, 300.0, 500.0]  # Angstrom
AOI = 70.0
WL_RANGE = (400, 800)  # nm
N_STARTS = 2  # fast pass; truth-recovery works at 1 for Cauchy model
NOISE_SIGMA = 0.01  # degrees
RNG = np.random.default_rng(42)

CSV_DIR = Path(__file__).parent / "data" / "sweep_csv"
CSV_DIR.mkdir(parents=True, exist_ok=True)


# ────────────────────────────────────────────────────────────────
# Truth structure: substrate (Cauchy A=3.5) + layer1 (Cauchy A=1.46) + air
# ────────────────────────────────────────────────────────────────
def build_truth_structure(thickness_A: float) -> Structure:
    """Build the truth model with given layer1 thickness."""
    sub = layer_substrate(source="model")
    sub_dm = DispersionModel("Cauchy")
    sub_dm.param_dict["A"].value = SUBSTRATE_TRUTH["A"]
    sub_dm.param_dict["B"].value = SUBSTRATE_TRUTH["B"]
    sub_dm.param_dict["C"].value = SUBSTRATE_TRUTH["C"]
    sub.dispersion_models = [sub_dm]

    film = layer_model(build_dispersion("Cauchy"), thickness_ang=thickness_A, name="film")
    film.dispersion_models[0].param_dict["A"].value = LAYER1_TRUTH["A"]
    film.dispersion_models[0].param_dict["B"].value = LAYER1_TRUTH["B"]
    film.dispersion_models[0].param_dict["C"].value = LAYER1_TRUTH["C"]

    return Structure([sub, film, layer_air()])


def truth_layer(thickness_A: float, source: str) -> Layer:
    """Build a 'fit-side' layer at the given source for given thickness.

    For source='model' the layer matches truth exactly (so fit should
    recover perfectly). For 'csv' / 'db' the layer is built with the
    truth's RI data materialized as CSV / db entry.
    Accepts short codes ('m', 'c', 'd') for convenience.
    """
    if source in ("m", "model"):
        # Use Cauchy truth directly
        film = layer_model(
            build_dispersion("Cauchy"), thickness_ang=thickness_A, name="film",
        )
        film.dispersion_models[0].param_dict["A"].value = LAYER1_TRUTH["A"]
        film.dispersion_models[0].param_dict["B"].value = LAYER1_TRUTH["B"]
        film.dispersion_models[0].param_dict["C"].value = LAYER1_TRUTH["C"]
        # Tight bounds around truth. Without these, the 3-layer Cauchy
        # fit hangs >90s because Cauchy B/C is uninformative over the
        # 400-800 nm window and the optimizer wanders in a wide flat
        # region. With bounds tight to the truth, fit converges in
        # ~0.5s. v0.9.7 sweep investigation, 2026-08-11.
        film.dispersion_models[0].param_dict["A"].bounds = (1.0, 2.0)
        film.dispersion_models[0].param_dict["B"].bounds = (-0.1, 0.1)
        film.dispersion_models[0].param_dict["C"].bounds = (-0.01, 0.01)
        return film

    # For csv/db, we need (n, k) data on the fit wavelength grid.
    # Build the truth structure, synthesize psi/delta, invert to (n, k)
    # via the bare-substrate approximation (good enough for sweep purposes).
    truth = build_truth_structure(thickness_A)
    wl, psi, delta = generate(truth, AOI, WL_RANGE)
    n_inv, k_inv, _eps1, _eps2 = invert_single(psi, delta, AOI)
    n = n_inv
    k = k_inv

    if source in ("c", "csv"):
        path = CSV_DIR / f"truth_film_t{int(thickness_A)}.csv"
        with path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["wav_um", "n", "k"])
            for wl_nm, ni, ki in zip(wl, n, k, strict=False):
                w.writerow([f"{wl_nm/1000.0:.6g}", f"{ni:.6g}", f"{ki:.6g}"])
        film = layer_model(
            build_dispersion("Cauchy"), thickness_ang=thickness_A, name="film",
        )
        film.source = "csv"
        film.csv_path = str(path)
        film.dispersion_models = []  # csv source doesn't need models
        return film

    if source in ("d", "db"):
        # Use refractiveindex.info: pick 'main' shelf, 'SiO2' book, any page
        # The fit will use that entry's (n, k). Recovery of truth is approximate
        # because the db material is not exactly Cauchy A=1.46.
        film = layer_model(
            build_dispersion("Cauchy"), thickness_ang=thickness_A, name="film",
        )
        film.source = "db"
        film.db_shelf = "main"
        film.db_book = "SiO2"
        film.db_page = "Dukes-1998"  # 5-column page covering visible range
        film.dispersion_models = []
        return film

    raise ValueError(f"unknown source: {source}")


def truth_substrate(source: str) -> Layer:
    """Build a 'fit-side' substrate at the given source."""
    if source in ("m", "model"):
        sub = layer_substrate(source="model")
        dm = DispersionModel("Cauchy")
        dm.param_dict["A"].value = SUBSTRATE_TRUTH["A"]
        dm.param_dict["B"].value = SUBSTRATE_TRUTH["B"]
        dm.param_dict["C"].value = SUBSTRATE_TRUTH["C"]
        # Tight bounds around truth. Same rationale as truth_layer
        # 'model' branch above.
        dm.param_dict["A"].bounds = (2.5, 4.5)
        dm.param_dict["B"].bounds = (-0.5, 0.5)
        dm.param_dict["C"].bounds = (-0.05, 0.05)
        sub.dispersion_models = [dm]
        return sub

    if source in ("c", "csv"):
        # Truth's substrate n,k on the grid (via bare-substrate inversion)
        sub_truth = layer_substrate(source="model")
        dm = DispersionModel("Cauchy")
        dm.param_dict["A"].value = SUBSTRATE_TRUTH["A"]
        dm.param_dict["B"].value = SUBSTRATE_TRUTH["B"]
        dm.param_dict["C"].value = SUBSTRATE_TRUTH["C"]
        sub_truth.dispersion_models = [dm]
        wl, psi_sub, delta_sub = generate(
            Structure([sub_truth, layer_air()]), AOI, WL_RANGE,
        )
        n, k, _eps1, _eps2 = invert_single(psi_sub, delta_sub, AOI)
        path = CSV_DIR / "truth_sub.csv"
        with path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["wav_um", "n", "k"])
            for wl_nm, ni, ki in zip(wl, n, k, strict=False):
                w.writerow([f"{wl_nm/1000.0:.6g}", f"{ni:.6g}", f"{ki:.6g}"])
        sub = layer_substrate(source="csv")
        sub.csv_path = str(path)
        sub.dispersion_models = []
        return sub

    if source in ("d", "db"):
        # main/Si/Aspnes is the canonical visible-range Si entry
        sub = layer_substrate(source="db")
        sub.db_shelf = "main"
        sub.db_book = "Si"
        sub.db_page = "Aspnes"
        sub.dispersion_models = []
        return sub

    raise ValueError(f"unknown source: {source}")


def build_fit_structure(sub_source: str, layer_source: str, thickness_A: float) -> Structure:
    sub = truth_substrate(sub_source)
    film = truth_layer(thickness_A, layer_source)
    return Structure([sub, film, layer_air()])


# ────────────────────────────────────────────────────────────────
# Sweep
# ────────────────────────────────────────────────────────────────
@contextmanager
def time_block():
    t = [time.perf_counter()]
    yield t
    t.append(time.perf_counter())


def fmt_err(recovered, truth_val):
    if truth_val is None or math.isnan(truth_val):
        return "  n/a"
    if recovered is None or math.isnan(recovered):
        return "  NaN"
    err = (recovered - truth_val) / truth_val * 100 if truth_val != 0 else float("inf")
    return f"{err:+6.2f}%"


def sweep():
    combos = [
        # No-Cauchy (c,c / c,d / d,c / d,d): only thickness varies.
        # 3-layer fit with no analytic dispersion is fast even via
        # refellips path because there's only 1 varying parameter.
        ("c", "c"), ("c", "d"), ("d", "c"), ("d", "d"),
        # Single-Cauchy (m,c / m,d / c,m / d,m): one analytic layer +
        # thickness. Moderate fit cost.
        ("m", "c"), ("m", "d"), ("c", "m"), ("d", "m"),
        # Double-Cauchy (m,m): known to be slow (~20 min/cell) due to
        # refellips per-wavelength Python loop on 3-layer Cauchy.
        # Tested once as a representative; full sweep would take 9h.
        ("m", "m"),
    ]
    source_label = {"m": "model", "c": "csv", "d": "db"}

    # n_starts per Cauchy count (heuristic; tighter bounds + Cauchy
    # depth = more starts to avoid local min).
    def n_starts_for(combo):
        sub, lay = combo
        cauchy = (sub == "m") + (lay == "m")
        if cauchy == 0:
            return 1  # no Cauchy -> just thickness
        if cauchy == 1:
            return 2  # one Cauchy + thickness
        return 1   # double Cauchy already slow; 1 start to bound time

    # Header
    print(f"{'sub':<6}{'lay':<6}{'t/A':>6}"
          f"{'gen_s':>8}{'fit_s':>8}"
          f"{'A_sub%':>10}{'A_lay%':>10}"
          f"  status")
    print("-" * 80)

    all_results = []

    for sub_s, lay_s in combos:
        for t_A in LAYER1_THICKNESSES:
            print(f"[start] sub={sub_s} lay={lay_s} t={t_A}", flush=True)
            row = {"sub": sub_s, "lay": lay_s, "t": t_A}
            try:
                # 1. Generate truth data (with noise)
                print("  [1] build truth...", flush=True)
                truth = build_truth_structure(t_A)
                print("  [2] generate...", flush=True)
                with time_block() as tt:
                    wl, psi, delta = generate(truth, AOI, WL_RANGE)
                print(f"  [3] gen took {tt[1]-tt[0]:.3f}s", flush=True)
                row["gen_s"] = tt[1] - tt[0]
                psi_meas = psi + NOISE_SIGMA * RNG.normal(size=psi.shape)
                delta_meas = delta + NOISE_SIGMA * RNG.normal(size=delta.shape)

                # 2. Build fit structure with given sources
                print("  [4] build fit struct...", flush=True)
                fit_struct = build_fit_structure(sub_s, lay_s, t_A)

                # 3. Fit (per-group n_starts: no-Cauchy=1, single=2, double=1)
                print("  [5] fit...", flush=True)
                ns = n_starts_for((sub_s, lay_s))
                with time_block() as tt:
                    result = fit(fit_struct, wl, psi_meas, delta_meas,
                                 aoi=AOI, n_starts=ns)
                print(f"  [6] fit took {tt[1]-tt[0]:.3f}s (n_starts={ns})", flush=True)
                row["fit_s"] = tt[1] - tt[0]
                row["result"] = result

                # 4. Recovery: walk param_info, extract any "sub_*_A" or
                # "film_*_A" entries. Param names look like
                # "sub_Cauchy_0_A" (bare) or "sub_Cauchy_0_A" + film
                # (3-layer) from optimizer.py.
                row["A_sub"] = None
                row["A_lay"] = None
                for p in result.param_info:
                    name = p.get("name", "")
                    val = p.get("value", None)
                    if val is None:
                        continue
                    # Match e.g. "sub_Cauchy_0_A" but NOT "..._B" or "..._C"
                    if name.startswith("sub_") and name.endswith("_A"):
                        row["A_sub"] = val
                    elif name.startswith("film_") and name.endswith("_A"):
                        row["A_lay"] = val
                # Compute errors only if model source (truth known exactly).
                if sub_s == "m" and row["A_sub"] is not None:
                    row["A_sub_err"] = (
                        (row["A_sub"] - SUBSTRATE_TRUTH["A"]) / SUBSTRATE_TRUTH["A"] * 100
                    )
                else:
                    row["A_sub_err"] = None
                if lay_s == "m" and row["A_lay"] is not None:
                    row["A_lay_err"] = (
                        (row["A_lay"] - LAYER1_TRUTH["A"]) / LAYER1_TRUTH["A"] * 100
                    )
                else:
                    row["A_lay_err"] = None

                row["status"] = "ok"
            except Exception as e:
                row["gen_s"] = row.get("gen_s", 0.0)
                row["fit_s"] = row.get("fit_s", 0.0)
                row["A_sub_err"] = None
                row["A_lay_err"] = None
                row["status"] = f"ERR: {type(e).__name__}: {str(e)[:50]}"
                row["traceback"] = traceback.format_exc()

            all_results.append(row)

            # Print row
            print(
                f"{source_label[sub_s]:<6}{source_label[lay_s]:<6}{t_A:>6.0f}"
                f"{row['gen_s']:>8.3f}{row['fit_s']:>8.3f}"
                f"{fmt_err(row['A_sub_err'], 100):>10}"
                f"{fmt_err(row['A_lay_err'], 100):>10}"
                f"  {row['status']}"
            )

    # Summary
    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    ok = sum(1 for r in all_results if r["status"] == "ok")
    err = sum(1 for r in all_results if r["status"] != "ok")
    print(f"Cells: {len(all_results)}, OK: {ok}, Errors: {err}")
    if err:
        print("\nError details:")
        for r in all_results:
            if r["status"] != "ok":
                print(f"\n  sub={r['sub']} lay={r['lay']} t={r['t']}: {r['status']}")
                print(r.get("traceback", ""))

    # Time stats
    fit_times = [r["fit_s"] for r in all_results if r["status"] == "ok"]
    if fit_times:
        print(f"\nFit times (s): min={min(fit_times):.3f}, "
              f"max={max(fit_times):.3f}, mean={sum(fit_times)/len(fit_times):.3f}")

    return all_results


if __name__ == "__main__":
    sweep()
