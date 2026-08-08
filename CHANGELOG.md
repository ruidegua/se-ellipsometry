# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- **GUI: oscillator lb / ub bounds preserved across post-fit rebuild** (2026-08-08).
  User reported (2026-08-08 09:58): "fit主面板点击fit后，振子vary的范围都
  变成初始值了". Same class of bug as the vary snap-back (Unreleased,
  earlier today): the user's manual bounds narrowing was lost after Fit.
  Two coupled root causes:
  1. `DispersionModelCard._rebuild_params` always used the preset
     bounds from `DISPERSION_PRESETS` instead of `dm.param_dict[p].bounds`.
     So `_render_layer_widgets()` (triggered after `_sync_fitted_to_gui`)
     reverted every param's lb / ub Entry back to preset defaults.
  2. `ParamRow`'s lb / ub `Entry` widgets had no write trace, so user
     edits only changed the local StringVar; `dm.param_dict[p].bounds`
     stayed at the preset, so the next fit used preset bounds and the
     user's manual narrowing was invisible to the optimizer.
  Fix: thread `bounds_getter` (rebuild-time seed) and `on_bounds_change`
  (user-edit propagation) through `DispersionModelCard` → `ParamRow`.
  Programmatic `ParamRow.set_bounds(b)` is silent (uses an internal
  `_suppress_bounds_trace` flag). User edits fire traces on
  `lb_var` / `ub_var` → `on_bounds_change(pname, (lb, ub))`. refnx
  `Interval` and plain tuple bounds are both handled in the getter.
  6 new regression tests in `tests/test_phase4_gui.py` cover:
  ParamRow user edit → callback, set_bounds silence, defensive
  set_bounds with no callback, DispersionModelCard seeding from
  bounds_getter, DispersionModelCard user-edit propagation, end-to-end
  FitterTab rebuild preserving user bounds.
  Files: `src/se_ellipsometry/gui/{shared_widgets,fitter_tab}.py` +
  `tests/test_phase4_gui.py`. 6 new tests pass, no regressions in
  178 non-GUI/non-slow + 31 GUI tests (prior baseline).
- **GUI: vary checkboxes preserved across post-fit rebuild** (2026-08-08).
  User reported (2026-08-08 07:20): "fit主面板点击fit后，振子vary都自动变成了on，之前手动设置的都失效了".
  Two coupled root causes:
  1. `DispersionModelCard._rebuild_params` hardcoded `vary=True` when
     rebuilding ParamRows, ignoring the actual `dm.param_dict[p].vary`.
     So `_render_layer_widgets()` (triggered after `_sync_fitted_to_gui`)
     snapped every vary checkbox back to ON, overriding user settings.
  2. `ParamRow`'s vary `Checkbutton` had no callback — toggling only
     changed the local `vary_var`; `dm.param_dict[p].vary` stayed True,
     so the next fit still varied the param even though the GUI showed OFF.
  Fix: thread `vary_getter` (rebuild-time seed) and `on_vary_change`
  (user-click propagation) through `DispersionModelCard` → `ParamRow`.
  Programmatic `ParamRow.set_vary(v)` is silent (no feedback loop); user
  clicks fire `_on_vary_toggle` → `on_vary_change(pname, new_vary)`.
  5 new regression tests in `tests/test_phase4_gui.py` cover:
  ParamRow user click → callback, set_vary silence, vary_getter seeding,
  DispersionModelCard propagation, end-to-end FitterTab rebuild.
  Files: `src/se_ellipsometry/gui/{shared_widgets,fitter_tab}.py` +
  `tests/test_phase4_gui.py`. 5 new tests pass, no regressions in
  178 non-GUI/non-slow + 26 GUI tests.

### Added
- Initial project scaffold (Phase 0, 2026-08-06)
  - Package layout: `core/` `io/` `optics/` `fitting/` `gui/` `cli/`
  - `pyproject.toml` (setuptools, optional `[gui]` and `[dev]` extras)
  - `LICENSE` (MIT)
  - `.gitignore`
  - Stub modules with provenance comments
  - `CODE_MAP.md` mapping every target function to its source file + line number

## Pre-history (private iterations, kept for traceability)

These versions live on in the original work area at
`D:\xiaorui_macOS\scripts\refellips\` as standalone scripts and are referenced
by line number in `CODE_MAP.md`. They are NOT part of this package yet —
extraction happens in Phase 1+.

### SE_DataGenerator

| Version | Date | Highlights |
|---|---|---|
| v0.1 | 2026-07-29 | Basic single-model + single AOI |
| v0.2 | 2026-07-29 | (a) multi-model sum, (c) AOI list |
| v0.3 | 2026-07-29 | Layer-stack diagram + export |
| v0.4 | 2026-07-29 | Diagram refresh + proportional heights + name edit |
| v0.5 | 2026-08-01 | (e) EMA equivalent medium (MG/Br/Linear) |
| v0.6 | 2026-08-01 | EMA Combo UX fix |
| v0.7 | 2026-08-01 | n,k / ε tab (Notebook) |
| v0.8 | 2026-08-02 | DB range warnings |
| v0.9 | 2026-08-02 | Global λ ↔ E bidirectional sync |
| v0.9.1 | 2026-08-03 | Patch: `Layer.build_ri` no longer calls `sync_from_widgets` |
| v0.9.2 | 2026-08-03 | Patch: defensive copy wavelength in `compute_nk`/`compute_eps` |

### SE_GUIFit

| Version | Date | Highlights |
|---|---|---|
| v0.1 | 2026-07-30 | Initial fit GUI |
| v0.2 | 2026-07-30 | Various fixes |
| v0.3 | 2026-07-30 | Page Combobox binding fix |
| v0.4 | 2026-08-02 | X-axis λ↔E + cache/restore + widget-driven redraw |
| v0.4.1 | 2026-08-02 | Fix sync flag (`_syncing_to_gui`) for value-iteration races |
| v0.5.1 | 2026-08-03 | Patch: `Layer.build_ri` no longer calls `sync_from_gui` + Δ-residual wrap |
| v0.5.2 | 2026-08-03 | Structured Results table + 1-sigma + split RMSE |
| v0.6 | 2026-08-03 | Analytic inversion + ε(ω) spectrum |
| v0.6.1 | 2026-08-03 | Fit Lorentz to inverted ε2 (bare-sub workflow) |
| v0.6.2 | 2026-08-03 | ε1 dialog + cross-tool seed export |
| v0.6.3 | 2026-08-03 | ε1 fit + apply |
| v0.6.4 | 2026-08-03 | ε joint-fit dispatcher |
| v0.7 | 2026-08-04 | Multi-oscillator preview dialog (Lorentz/Gauss/TL/Drude) |
| v0.7.x | 2026-08-04 | Many preview / wp-bounds / layered-GUI / apply fixes |
| v0.8.x | 2026-08-04 | Cross-tool workflow seeds + analytic inversion fit |
| v0.9.x | 2026-08-04 | Multi-oscillator dispersion preview + result fit path |
| v0.9.5 | 2026-08-05 | Sync flag for local redraw + oscillator components |
| v0.9.6 | 2026-08-05 | Fix preview NameError (closure → explicit param) |
| v0.9.7 | 2026-08-05 | Fast batched Ψ,Δ fit (~250× speedup) |
| v0.9.8 | 2026-08-05 | Apply-to-substrate now sets vary=True |

[Unreleased]: https://github.com/ruidegua/se-ellipsometry/compare/v0.0.0...HEAD