# Roadmap — phased extraction from legacy scripts

> Long-term project. Each phase is independently shippable and keeps the
> legacy scripts working as a fallback until the phase is verified.

## Phase 0 — Scaffold (today, 2026-08-06)

**Status: ✅ DONE**

What ships:
- `pyproject.toml` (installable dev version: `pip install -e ".[dev]"`)
- Package layout (all subpackages + stub modules with provenance comments)
- `CODE_MAP.md` (every target symbol → source file + line number)
- `CHANGELOG.md`, `README.md`, `LICENSE`, `.gitignore`
- `tests/test_scaffold.py` (smoke test)
- First git commit

What does NOT ship:
- Any actual code from the legacy scripts.

Verification:
```bash
cd D:\xiaorui_macOS\scripts\se-ellipsometry
pip install -e ".[dev]"
pytest tests/test_scaffold.py -v
```
Expect 4/4 passing.

---

## Phase 1 — Pure primitives (1-2 days)

**Goal:** Extract `core/dispersion.py`, `core/layer.py`, `core/ema.py`,
`io/refractiveindex_db.py`, `io/dispersion_presets.py`, `optics/se_inversion.py`.

These have **no Tk dependency** and can be tested headless.

Concretely:
1. Copy `se_inversion.py` → `optics/se_inversion.py` (verbatim).
2. Copy `Drude` + `CombinedDispersion` from both scripts → reconcile → `core/dispersion.py`.
3. Copy `Layer` from SE_GUIFit_v0.9.8.py → `core/layer.py` (canonical version).
4. Copy `DBRIAdapter` + `scan_database` → reconcile → `io/refractiveindex_db.py`.
5. Copy `MixedSlabSE` glue + EMA method picker → `core/ema.py`.
6. Port `tests/test_load_GaAs.py`, `test_load_GaAs_invert.py`, `test_rii.py`
   from the legacy work area → `tests/`.

Risk:
- The two Drude classes differ in `__call__` signature. Pick GF's (refnx-compat).
- The two DBRIAdapter classes differ in `_warned_out_of_range` flag. Pick GD's.

---

## Phase 2 — Structure + CSV + ε + range warnings (1-2 days)

**Goal:** `core/structure.py`, `io/csv_io.py`, `optics/se_epsilon.py`,
`optics/db_warnings.py`.

1. Wrap `build_structure` + global λ↔E sync into `Structure`.
2. CSV reader/writer from both scripts → `io/csv_io.py`.
3. Copy `se_epsilon2.py` → `optics/se_epsilon.py` (verbatim).
4. Lift `_check_db_ranges` → `optics/db_warnings.py`.

Risk:
- `Structure` API design. We choose "list of `Layer` + helpers" not a
  Tk-coupled object — keeps it importable from headless scripts.

---

## Phase 3 — Forward + fast fit (1-2 days)

**Goal:** `optics/se_forward.py`, `fitting/batched_residuals.py`,
`fitting/optimizer.py`.

1. Extract `_predict_fast_bare_substrate` + `_can_use_fast_predict`
   → `fitting/batched_residuals.py`.
2. Wrap `SEDataGenerator.generate` → `optics.se_forward.generate`.
3. Wrap `EllipsFitterGUI.fit` + multi-start → `fitting.optimizer.fit`.

Verification:
```bash
python -c "
from se_ellipsometry import generate
wl, psi, delta = generate(stack, aoi=[70], wl_nm=(300, 800))
print(psi.shape, delta.shape)
"
```

---

## Phase 4 — GUI extraction + results formatting (2-3 days)

**Goal:** All `gui/*.py`, `fitting/results.py`.

This is the largest phase. Plan:
1. First, refactor `SE_DataGenerator_v0.9.py` in-place so that the
   `Layer` widget state moves into a new `GeneratorState` class living
   inside the file. **No behavior change** — only structure.
2. Same for `SE_GUIFit_v0.9.8.py` — pull `_read_data_file` into a helper,
   pull `update_results_table` into a pure `format_results_table`.
3. Once the legacy files are clean, copy their widget plumbing into the
   new `gui/generator_tab.py` / `gui/fitter_tab.py`.
4. `gui/app.py` wires the Notebook.
5. Verify the legacy scripts STILL work (don't delete them yet).

Risk:
- Tk widget state is intertwined with Layer objects in the generator.
  The split is risky if we miss a reference. Mitigation: keep legacy
  scripts as reference for diff comparison during testing.

---

## Phase 5 — Tests + docs (1-2 days)

1. Port remaining `tests/test_*.py` (~25 files) to the new layout.
2. Write `docs/dispersion_models.md`, `docs/ema_methods.md`,
   `docs/inversion.md`, `docs/fitting.md`, `docs/api.md`.
3. Write `examples/gen_3layer_sio2_si.py`, `examples/fit_lorentz_substrate.py`,
   `examples/invert_bare_substrate.py`.
4. Run `pytest --cov`; aim for > 80% coverage.

---

## Phase 6 — CLI + GitHub (1 day)

1. `cli/gen.py` and `cli/fit.py` (CLI subcommands with `argparse`).
2. `python -m se_ellipsometry` launches the GUI (default).
3. Create GitHub repo `ruidegua/se-ellipsometry`.
4. First push: the Phase 0 scaffold + every successful phase commit since.
5. CI via GitHub Actions: pytest on push, ruff on push.
6. Tag `v0.1.0` → first public release.

---

## Post-1.0 follow-ups (backlog)

Items the legacy code accumulated but never landed in a release:

| Item | Notes |
|---|---|
| Bootstrap / MCMC error bars | Linear J^T J is a poor proxy for nonlinear. |
| Layered-stack fast fit | Currently only bare-sub gets the 250× speedup. |
| EMA mixed fast fit | MixedSlabSE + refellips' per-wavelength loop is also slow. |
| slabs() cache | refellips itself caches — but invalidate on Parameter change is brittle. |
| Oscillator ordering by χ² contribution | User asked for it (v0.9.5 follow-up). |
| Residual NRMSE in GUI | Currently RMSE only; user asked for NRMSE too. |
| Param widget tooltips | Hover-to-explain each parameter. |
| Save/load full GUI session to YAML | Session = Structure + data path + fit history. |

These will go into `CHANGELOG.md` post-1.0.