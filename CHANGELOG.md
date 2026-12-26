# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.5] - 2026-12-26

### Fixed
- Multi-film fast path evaluated the middle layers in the wrong order.
  `bare_film_stack_predict()` treated the first middle film as the one
  next to the ambient, while the structure layer order puts it directly
  on the substrate. Every stack with two or more middle films therefore
  returned wrong spectra -- up to 9.5 deg in Psi and 21 deg in Delta
  against the refellips transfer-matrix reference -- and `fit(fast=True)`
  fitted that wrong model. The film list is now reversed before the Airy
  recursion, so the fast path agrees with refellips to ~1e-13 deg again.
  Bare-substrate and single-film stacks were never affected.
  - regression tests added in `tests/test_multifilm_order.py` (they fail
    with the 9.53 deg error before the fix);
  - the TaucLorentz guard in `can_use_batched_stack()` (which sent
    TL+other multi-film stacks to the slow path) looks like a workaround
    for this same bug -- left in place for now, to be revisited separately.
## [0.2.4] - 2026-12-20

### Changed
- Slim-down pass, no behaviour change:
  - removed 5 never-referenced functions (fit_epsilon2_spectrum,
    fit_lorentz_to_psi_delta and its helper, n_k_complex,
    _wrap_default_cauchy, _sync_gui_to_params);
  - the two copies of the oscillator-import action in the Fit and
    Generate tabs now share one helper in shared_widgets;
  - fit_models_to_epsilon1 and fit_models_to_epsilon2 now share one
    implementation (they were 78% identical). The fits stay bit-exact:
    same fitted parameters, chi2_red, cost, nfev and result keys.
## [0.2.3] - 2026-12-19

### Fixed
- `python -m se_ellipsometry bspline` now works. The package-root
  `__main__.py` was a stale copy of the CLI dispatcher that only handled
  `gui|gen|fit`, while the `se-ellipsometry` console script (which points at
  `se_ellipsometry.cli.__main__`) did support `bspline`. The root module now
  delegates to the CLI package, so both spellings share one implementation.

### Changed
- `GITHUB_SETUP.md` rewritten: it described the Phase-6 manual-push checklist;
  it now documents the current public-repo workflow (CI on every push/PR,
  release-from-tag) and the ruff pin / local-data / encoding gotchas.

## [0.2.2] - 2026-12-19

### Fixed
- CI gate green again: `ruff check .` reports 0 errors (was 294) and the CI
  test selection passes 263/263. Every workflow run since #9 (2026-08-06)
  had failed in all 9 matrix jobs.
- `tests/test_scaffold.py`: the version assertion follows `pyproject.toml`
  instead of a hard-coded "0.1.0" (the package has been at 0.2.x since v0.2.0).
- `tests/test_bspline.py`: a cold-start B-spline fit needs ~580 evaluations to
  satisfy `ftol`; the 500 budget tripped a spurious "max nfev exceeded".
  Budget raised to 2000 (identical optimum, rmse_psi ~ 2.74 deg).
- `tests/test_phase4_gui.py`: the eps2 zoom-button lookups were committed with a
  GBK-mojibake epsilon, so they searched for a label that never existed.

### Changed
- `ruff` is pinned to 0.17.8 in the dev extra: CI installed the newest ruff on
  every run, so the lint rule set moved under the project.
- pyproject: PEP 639 license metadata (`license = "MIT"` + `license-files`),
  setuptools>=77, deprecated license classifier dropped.
- CI: job `timeout-minutes: 30`; the slow-test step now collects test ids
  instead of running a broken `-m "" --co` filter.
## [0.2.1] - 2026-08-22

### Added
- **GUI integration: B-spline inversion dialog** (v0.2.1).
  New button in the Fitter tab's `[0 Tools]` section:
  `B-spline inversion (bare substrate)` → `show_bspline_dialog(tab)`.
  Mirrors the CLI flag set with Tk widgets (Spinbox / Entry / Checkbutton):
    - N internal knots (default 10)
    - Spline degree (default 3, cubic)
    - K-K weight (default 0 = off; 0.1–1.0 regularizes)
    - Max nfev (default 500)
    - ε∞ (default 1.0)
    - ☑ Seed from analytical inversion
    - ☑ Verbose optimizer output
  Layout: parameters frame / Run button + status / scrolledtext results /
  4-panel matplotlib embed (ε1, ε2, ψ residual, Δ residual) /
  action row.
  After fit:
    - 📁 Export CSV (wavelength_nm, omega_eV, ε1, ε2)
    - 📁 Export JSON (full BSplineFitResult + knobs)
    - 🔁 "Fit parametric to inverted ε" → pre-populates
      `tab.last_inversion` with a `{wavelength_nm, eps1, eps2, source='bspline'}`
      dict so the existing `show_fit_epsilon_dialog` picks up the
      bspline ε (smoother than analytical point-by-point inversion;
      can be K-K-regularized if kk_weight > 0).
    - Result cached on `tab.last_bspline` for downstream workflows.
- **`tests/test_bspline_gui.py`** (new, 12 tests, all pass):
    - 8 source-inspection tests verifying the Tools button, action
      method, dialog function, exposed knobs, and export/handoff wiring
    - 4 GUI smoke tests (Tk required, `@pytest.mark.gui`):
      * Dialog opens cleanly with all action buttons
      * Clicking Run populates `tab.last_bspline` with finite RMSE +
        positive ε2 (passive-medium constraint)
      * Run enables Export CSV / Export JSON / Handoff buttons
      * Handoff populates `tab.last_inversion` with source='bspline'

### Files
- `src/se_ellipsometry/gui/fitter_tab.py` — added 4th Tools button +
  `_action_bspline_inversion` method (lazy-imports the dialog).
- `src/se_ellipsometry/gui/fitter_tools.py` — added
  `show_bspline_dialog(tab)` (~280 lines), wired module docstring +
  `__all__`.
- `tests/test_bspline_gui.py` — new.

### Notes
- Scope: BARE SUBSTRATE only (single interface, no film). Film data
  → use the layered Fit tab workflow. A film-aware B-spline
  extension (Abeles matrix) is a natural v0.2.x follow-up.
- Threading: runs synchronously like all other tools dialogs
  (no `threading`/`after_idle` in the GUI codebase). B-spline fit on
  ~60 wavelengths finishes in < 1 s; longer datasets may briefly
  freeze the UI — add threading if that becomes a complaint.

## [0.2.0] - 2026-08-20

### Added
- **`optics/se_bspline.py` -- B-spline inversion of (Psi, Delta) for bare substrate** (v0.2.0).
  Given measured (Psi, Delta, AOI) at N wavelengths, fits the substrate
  dielectric function eps(omega) = eps1(omega) + i*eps2(omega) as two
  independent B-splines. eps2 is parameterized as exp(B @ c2) (always >= 0
  by construction); eps1 is linear (B @ c1, can be negative in metallic
  regime). This is the standard "General Oscillator" approach used in
  commercial SE software (WVASE, SpectraRay).
  - `BSplineEpsilon`: cubic B-spline on energy-uniform knots, n_internal_knots parameter
  - `forward_psi_delta_from_eps(eps1, eps2, aoi)`: 2-medium Fresnel (refellips Delta_Psi_TMM)
  - `fit_bspline_epsilon(...)`: LM fit with optional K-K regularization (kk_weight)
  - `BSplineFitResult` dataclass with c1/c2 coeffs, fitted eps curves, RMSE, chi2_red
  - `build_kk_matrix(omega)`: Kramers-Kronig Hilbert transform matrix (provided for the
    optional kk_weight>0 regularization path)
  - `wavelength_nm_to_energy_eV`, `energy_eV_to_wavelength_nm` unit conversions
  - Public API: `from se_ellipsometry import fit_bspline_epsilon, BSplineEpsilon, BSplineFitResult, ...`
  - CLI: `python -m se_ellipsometry bspline --data synth.csv --out result.json --epsout eps.csv`
  - Demo: `python examples/bspline_inversion_demo.py`
  - 17 unit tests in `tests/test_bspline.py` (all pass)
- **Design rationale -- decoupled ε1/ε2 parameterization**:
  The "K-K consistent" approach (parameterize only ε2, derive ε1 via K-K Hilbert
  transform matrix) was attempted first. The K-K matrix built via trapezoidal
  rule on the singular kernel ω'/(ω'²-ω²) had ~0.5-1.0 RMS error in ε1 near
  sharp Lorentz resonances, regardless of grid resolution, because the singular
  neighborhood dominates the discretization error. The decoupled approach
  (independent ε1, ε2 splines, optionally with a soft K-K penalty) gives
  accurate data fits with RMS ε recovery ~0.025 on a 1-5 eV Lorentz substrate
  with 20 internal knots. K-K consistency can be enforced as an OPTIONAL
  penalty via `kk_weight > 0`; see docs in `optics/se_bspline.py` for details.
- **Initial guess from analytical pseudodielectric function**:
  `_initial_coeffs_from_inversion` reuses `se_inversion.invert_single` to get
  a noisy initial ε2, then fits a spline to log|ε2| (sign-flip safe across
  Delta conventions). Provides robust convergence from any flat or random
  starting point.
- **NaN-safety guard**: extreme spline coefficients that would produce ε2 =
  inf are replaced with a large constant in the residual, so the LM optimizer
  never sees NaN and can always climb back to a valid region.

## [Unreleased]

### Fixed
- **GUI: db RI source selection lost after Fit** (2026-08-11).
  User reported (2026-08-11 18:34): "fit主面板，如果RI source用的是
  db数据，选择好db数据后，拟合过程db数据会变成默认值，之前设置的
  db失效". When a layer had `source='db'` and the user picked a
  specific entry (shelf / book / page), the entry silently reverted
  to the first option of the (shelf, book) on every widget rebuild
  -- including the rebuild triggered by `_sync_fitted_to_gui` after
  Fit.
  Root cause: in `shared_widgets._build_db_settings`, `update_pages`
  compared `page_var.get()` (which stored the **bare** page name like
  `"SomeOtherPage"`) against `options` (which stored the **formatted**
  display strings like `"SomeOtherPage ()"`). The two never matched,
  so the `if page_var.get() not in options` branch always fired and
  reset `page_var` to `options[0]`, then `layer.db_page = options[0]
  .split(" ")[0]` silently changed the layer's stored page to the
  first option.
  Fix: match against the **bare-name** list (`pages` not `options`),
  restoring the user's previous selection even when it's not the first
  option. Falls back to the first option only when the user's
  previous page no longer exists in the (shelf, book) context (e.g.
  user changed shelf/book).
  2 new regression tests in `tests/test_phase4_gui.py`:
    - `test_db_source_preserves_user_selection_across_rebuild` --
      picks "SomeOtherPage" (non-first), rebuilds, verifies the
      page combobox + layer.db_page are preserved.
    - `test_db_source_first_option_also_preserved` -- belt-and-
      suspenders for the common case (picks the first option).
  Files: `src/se_ellipsometry/gui/shared_widgets.py` +
  `tests/test_phase4_gui.py`. 2 new tests pass; no regressions in
  the 13 layout_helpers tests or in the 7-8 pre-existing
  test_phase4_gui failures (those are baseline issues unrelated to
  this fix).

## [Unreleased]

### Fixed
- **GUI: adaptive window layout + Linux Mint maximize fallback**
  (2026-08-11). User reported on 1280x800 Linux Mint after the
  refactored GUI was launched: the se-ellipsometry window had the
  same class of small-screen bugs that nk_GUI v0.5.6 / v0.5.7 fixed.
  Diagnosed three coupled issues:
  1. **Hard-coded 1400x900 default** in `src/se_ellipsometry/gui/app.py`
     that overflowed the 1280x800 display when the WM didn't honour
     the maximize hint.
  2. **No Linux Mint fallback** for maximize. The old code did
     `state("zoomed")` then `wm_attributes("-zoomed", True)` with
     no geometry fallback — Cinnamon / Wayland WMs that silently
     drop the maximized hint fell back to the 1400x900 default.
  3. **Hard-coded 430 px left panel** in both `fitter_tab.py` and
     `generator_tab.py` (the same approach nk_GUI v0.5.7 replaced).
  Fix:
  - New module `src/se_ellipsometry/gui/layout.py` with 4 helpers:
    - `_compute_geometry(sw, sh) -> (w, h, min_w, min_h)` — pure,
      unit-testable maths. Default = 85% usable screen, clamped
      `[720, 1800] x [500, 1100]`. Minsize = 85% default + floor
      `[640, 440]` + layout-aware floor (left + sash + right
      minsize + 20 px slack).
    - `_left_panel_width(sw) -> int` — pure. 430 px on normal/large
      screens, scales down on small displays with a 280 px floor.
      Same rule as nk_GUI v0.5.7 so the two apps behave consistently.
    - `_adaptive_geometry(root) -> (sw, sh)` — applies the maths to
      a real `tk.Tk()` root.
    - `_maximize_window(root)` — platform-aware maximize with
      Linux fallback chain: `state("zoomed")` then
      `wm_attributes("-zoomed", True)` then `geometry(sw x sh + 0 + 0)`.
  - `app.py` now uses `_adaptive_geometry(root)` + `_maximize_window(root)`
    instead of the bare `geometry("1400x900")` + `state("zoomed")`
    pattern. The screen width is passed to both tabs so they can
    size their left panel adaptively.
  - `fitter_tab.py` and `generator_tab.py` accept `screen_width: int`
    (default 1920 for backward compatibility) and use
    `_left_panel_width(self.screen_width)` for the left pane width.
  - 13 new tests in `tests/test_layout_helpers.py` covering:
    1280x800 explicit, 1920x1080, 1024x600, 4K, invariant sweep
    across 9 common resolutions, normal-screen + floor left-width,
    `_maximize_window` platform branches, `_adaptive_geometry`
    signature, `app.py` uses helpers and passes screen_width to
    both tabs, and both tabs use `_left_panel_width(self.screen_width)`.
  - 13/13 layout tests pass. No regressions in the 37 pre-existing
    phase4 tests that pass on master; the 7-8 pre-existing failures
    (e.g. assert 2 == 3 in tab constructors, missing `pick_csv_file`)
    are baseline issues unrelated to this change.
- **GUI: minimum-window size** (part of the same fix). Added
  `root.minsize(min_w, min_h)` so users can't shrink the window
  below the layout-aware floor; before this the window could be
  resized to any size, leaving the panes overlapping.

### Added
- `src/se_ellipsometry/gui/layout.py`: cross-platform layout helpers
  (see above for the four exports).
- `tests/test_layout_helpers.py`: 13 unit tests covering the new
  layout module and verifying the call sites use it correctly.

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