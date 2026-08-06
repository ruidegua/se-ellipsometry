# Code Map — provenance for every module in `se-ellipsometry`

> Phase 0 documentation. Maps every target symbol to its current home in the
> legacy work area at `D:\xiaorui_macOS\scripts\refellips\`.
>
> Two source GUIs feed this integration:
>
> - **GD** = `SE_DataGenerator_v0.9.py` (1778 lines, 2026-08-02)
> - **GF** = `SE_GUIFit_v0.9.8.py` (3765+ lines, 2026-08-05)
> - **SI** = `se_inversion.py` (already split out, 10310 bytes)
> - **SE** = `se_epsilon2.py` (already split out, 59333 bytes)

Source legend:
- ✅ = **canonical** (single source, copy verbatim)
- ⚠️ = **diverged** (two versions; reconcile to one)
- 🆕 = **new** (no existing implementation, write fresh)
- 📦 = **already a standalone module** (just relocate under package path)

---

## `src/se_ellipsometry/core/`

### `core/dispersion.py`

| Target | Source | Notes |
|---|---|---|
| `Drude` class | GD:57-82, GF:88-110 | ⚠️ Diverged — GF has `__call__(thick, rough, vfsolv)` for refnx-compat |
| `CombinedDispersion` class | GD:84-110, GF:112-139 | ⚠️ GD has `__init__` taking list; GF same but `complex()` impl differs |
| `possibly_create` helper | GD:153-161 | ✅ |
| `DISPERSION_PRESETS` (defaults) | GD:262-268, GF:222-231 + `DISPERSION_PRESETS` map | ⚠️ Merge |
| `build_dispersion(kind, **kw)` factory | GD:234-260 | ✅ |

### `core/layer.py`

| Target | Source | Notes |
|---|---|---|
| `Layer` class | GD:270-443, GF:380-568 | ⚠️ Two implementations: GD uses mutable widget state, GF uses `refnx.Parameter`. **GF version is canonical** — has full vary/bounds/proper-Parameter semantics. GD's widget state moves to `gui/generator_tab.py`. |
| `Layer.build_ri` | GF:437-469 | ✅ Patched (v0.5.1): does NOT call `sync_from_gui` |
| `Layer.varying_parameters` / `all_parameters` | GF:471-487 | ✅ |
| `Layer.build_slab` | GD:367-396 (and EMA mixed branch) | ✅ for non-EMA; mixed goes to `core/ema.py` |
| `compute_nk` / `compute_eps` | GD:397-422 | ✅ Used by generator only |
| `init_mixed` | GD:326-337 | ✅ Goes to `core/ema.py` |

### `core/structure.py`

| Target | Source | Notes |
|---|---|---|
| `Structure` class | GD:445-1771 (`SEDataGenerator.build_structure` logic) + GF:987-1005 (`EllipsFitterGUI.build_structure`) | 🆕 New wrapper. Just a list of `Layer` with helpers: `build_for_refellips(ema=None)`, `aoi_list`, `wl_range`, `wl_energy_sync`, `add_layer`, `remove_layer`. |
| `build_structure` | GD:1312-1322, GF:987-1005 | ⚠️ Both use `reversed()` to put ambient first. Same convention. |
| Global λ ↔ E sync | GD:633-674 (`_sync_range_from_energy/wl`) | ✅ |

### `core/ema.py`

| Target | Source | Notes |
|---|---|---|
| `EMA_METHODS = {'linear', 'maxwell-garnett', 'bruggeman'}` constant | GD (`SEDataGenerator._ema_combo`) | ✅ |
| `MixedSlabSE` wrapper / EMA dispatch | GD:367-396 (`build_slab` mixed branch + refellips `MixedSlabSE`) | ✅ |
| `Layer.init_mixed` | GD:326-337 | ✅ |
| Sub-A / Sub-B `Layer` (sub-component) | GD (`_build_sub_widget` family, 1099-1285) | ✅ Just a `Layer` with `is_subcomponent=True` flag; same as canonical `Layer` minus the source picker |

---

## `src/se_ellipsometry/io/`

### `io/csv_io.py`

| Target | Source | Notes |
|---|---|---|
| `read_se_csv(path) -> DataFrame(wl, aoi, psi, delta)` | GF:661-680 (`_read_data_file`) | ✅ |
| `write_se_csv(path, wl, aoi, psi, delta)` | GD:1599-1623 (`export_csv`) | ✅ |
| `export_dat` (4-col text) | GD:1625-1645 | ✅ |

### `io/refractiveindex_db.py`

| Target | Source | Notes |
|---|---|---|
| `scan_database(db_root=None)` | GD:163-232, GF:309-378 | ⚠️ Same algorithm. Merge. |
| `DBRIAdapter` | GD:111-152, GF:287-307 | ⚠️ Same; GF slightly newer. Reconcile `_warned_out_of_range` flag (from v0.8) |
| `_warned_out_of_range` defense-in-depth warning | GD v0.8 patch | ✅ |
| `RefractiveIndexMaterial` import / `NoExtinctionCoefficient` handling | both files | ✅ |

### `io/dispersion_presets.py`

| Target | Source | Notes |
|---|---|---|
| `DISPERSION_PRESETS` (default param values per kind) | GD:262-268 + GF `DISPERSION_PRESETS` | ⚠️ Merge |
| `MODEL_PARAM_SPECS` | SE (`se_epsilon2.MODEL_PARAM_SPECS`) | 📦 Relocate |

---

## `src/se_ellipsometry/optics/`

### `optics/se_forward.py`

| Target | Source | Notes |
|---|---|---|
| `generate(stack, aoi, wl_nm) -> (wl, psi, delta)` | GD:1324-1408 (`generate`, `_plot` driver) | 🆕 Public function wrapping the GD `SEDataGenerator.generate` logic. Calls `Structure.build_for_refellips()` then `ReflectModelSE.model()` (or `_predict_fast_bare_substrate` for the simple case). |
| `_predict_fast_bare_substrate` | GF:1055-1103 | ✅ ~250× faster than refellips loop on bare-sub + analytic dispersion |
| `_can_use_fast_predict` | GF:1025-1054 | ✅ |
| `refellips.ReflectModelSE` wrapper | both | 📦 Re-export only |

### `optics/se_inversion.py`

| Target | Source | Notes |
|---|---|---|
| `invert_single(psi, delta, aoi) -> (n, k, eps1, eps2)` | SI (`se_inversion.py`) | 📦 Relocate |
| `invert_dataframe(df)` | SI | 📦 |
| `nk_to_epsilon` / `epsilon_to_nk` | SI | 📦 |
| `detect_delta_convention` | SI | 📦 |

### `optics/se_epsilon.py`

| Target | Source | Notes |
|---|---|---|
| `model_epsilon(model, wl)` | SE (`se_epsilon2.model_epsilon`) | 📦 |
| `layer_epsilon(layer, wl, ema)` | SE | 📦 |
| `stack_overall_epsilon(structure, wl, weight_by_thickness)` | SE | 📦 |
| `epsilon_to_dataframe` | SE | 📦 |
| `fit_lorentz_to_epsilon2` / `fit_model_to_epsilon2` / `fit_models_to_epsilon2` | SE | 📦 |
| `fit_models_to_epsilon1` | SE | 📦 |
| `fit_models_to_epsilon` / `fit_models_to_epsilon_both` (joint) | SE | 📦 |
| `eps1_formula` | SE | 📦 |
| `_lorentz_eps2`, `_gauss_eps2`, `_tauc_lorentz_eps2` | SE | 📦 |
| `_build_refellips_from_kind_params` | SE | 📦 |

### `optics/db_warnings.py`

| Target | Source | Notes |
|---|---|---|
| `_check_db_ranges(layers, wl_nm)` | GD:1567-1597 | ✅ |

---

## `src/se_ellipsometry/fitting/`

### `fitting/optimizer.py`

| Target | Source | Notes |
|---|---|---|
| `fit(wl, psi, delta, stack, n_starts=5, max_nfev=300) -> FitResult` | GF:1113-1270 (`EllipsFitterGUI.fit`) | 🆕 Public function wrapping GF's multi-start `least_squares` driver. |
| `fit_de(...)` (differential evolution fallback) | GF:1271-1384 | 🆕 Public wrapper |
| `multi_start_least_squares(residual_fn, p0_list, bounds, max_nfev)` | GF:1113-1270 | 🆕 New helper extracted from `fit` |

### `fitting/batched_residuals.py`

| Target | Source | Notes |
|---|---|---|
| `bare_substrate_residuals(params, wl, aoi_grp, psi_meas, delta_meas, layer)` | GF:1055-1103 (`_predict_fast_bare_substrate`) | 🆕 Extract the residual path; return `(psi_pred, delta_pred)` and let `optimizer` compute `r = pred - meas`. |
| `_can_use_batched(layer)` (formerly `_can_use_fast_predict`) | GF:1025-1054 | 🆕 |
| Bare-substrate Fresnel formulas (rs, rp, ρ, Ψ, Δ) | GF:1055-1103 | 🆕 |
| Per-dispersion analytic complex RI for vectorized eval | GF:1055-1103 | 🆕 |

### `fitting/results.py`

| Target | Source | Notes |
|---|---|---|
| `FitResult` dataclass (param_info, param_err, rmse_psi, rmse_delta, n_data, n_vary, dof, nfev, status, message, best_result) | GF v0.5.2 additions to `fit` return | ✅ |
| `_fmt_num(v, 'auto')` | GF:155-179 | ✅ |
| `_fmt_bounds(p)` | GF:181-184 | ✅ |
| `_parse_param_name(name)` | GF:186-199 | ✅ |
| `_compute_param_std(result)` | GF:201-214 | ✅ |
| `format_results_table(result) -> str` | GF:1547-1644 (`update_results_table`) | 🆕 Pure string builder for terminal / log output (separate from GUI treeview) |

---

## `src/se_ellipsometry/gui/`

### `gui/app.py`

| Target | Source | Notes |
|---|---|---|
| `App(root)` — Notebook with Generate + Fit tabs | 🆕 | Glue: instantiate `GeneratorTab` and `FitterTab` under one `ttk.Notebook` |
| Entry point for `se-ellipsometry` CLI | 🆕 | |

### `gui/generator_tab.py`

| Target | Source | Notes |
|---|---|---|
| `GeneratorTab(parent)` | GD:445-1770 (`SEDataGenerator`) | ⚠️ Strip the widget state out of `Layer`; keep all GUI plumbing here. The layer widgets (`_build_csv_widget`, `_build_model_widget`, `_build_db_widget`, `_build_mixed_widget`, `_build_sub_widget` etc.) all move here. |

### `gui/fitter_tab.py`

| Target | Source | Notes |
|---|---|---|
| `FitterTab(parent)` | GF:570-3671 (`EllipsFitterGUI`) | ⚠️ Strip `_read_data_file` → `io.csv_io`. Strip epsilon-action methods → use `optics.se_epsilon` directly. Strip `update_results_table` → call `fitting.results.format_results_table`. Keep everything else. |
| `ParamRow` widget | GF:3672-3763 | ✅ |
| `_compute_osc_components` / `_compute_live_components` | GF v0.9.5 | ✅ |

### `gui/stack_diagram.py`

| Target | Source | Notes |
|---|---|---|
| `StackDiagramCanvas` (tk.Canvas wrapper) | GD:675-794 (`_draw_stack_diagram`) | ✅ |
| `export_diagram_png(png_path)` / `export_diagram_pdf(pdf_path)` | GD:1661-1761 (`export_diagram`, matplotlib high-res) | ✅ |

### `gui/shared_widgets.py`

| Target | Source | Notes |
|---|---|---|
| `DispersionModelCard` widget | GD:950-991, GF:798-852 | ⚠️ Merge. Both render the same UI; differences are state storage (GD dict, GF `DispersionModel` class). Canonical: GF's `DispersionModel` class. |
| `SourcePicker` widget | GD:881-895 (`_build_source_widget`), GF:917-928 | ⚠️ Merge |
| `DbPicker` widget (shelf/book/page Combobox + range warning) | GD:1025-1097, GF:872-916 | ⚠️ Merge |
| `MixedSubPicker` (sub-A / sub-B UI) | GD:1099-1285 | ✅ |

---

## `src/se_ellipsometry/cli/`

### `cli/__main__.py`

| Target | Source | Notes |
|---|---|---|
| `main()` (dispatch to gen / fit / gui) | 🆕 | Reads argv[1]: empty/`gui` → GUI, `gen` → CLI gen, `fit` → CLI fit |
| GUI launch (default) | 🆕 | `tk.Tk()` + `gui.app.App(root).mainloop()` |

### `cli/gen.py`

| Target | Source | Notes |
|---|---|---|
| `gen_main(args)` | 🆕 | Loads a structure from YAML/JSON, calls `optics.se_forward.generate`, writes CSV |

### `cli/fit.py`

| Target | Source | Notes |
|---|---|---|
| `fit_main(args)` | 🆕 | Loads CSV + structure, calls `fitting.optimizer.fit`, prints `format_results_table` |

---

## Reusable / utility symbols (helpers, no source conflict)

| Symbol | Source | Goes to |
|---|---|---|
| `_b_lo(p)`, `_b_hi(p)` (Parameter.bounds unpackers) | GF:141-153 | `fitting/results.py` |
| `_fmt_num`, `_fmt_bounds`, `_parse_param_name`, `_compute_param_std` | GF:155-214 | `fitting/results.py` |
| `warnings.warn(UserWarning)` for DB range | GD v0.8 | `optics/db_warnings.py` |
| Tkinter matplotlib `FigureCanvasTkAgg` glue | both | `gui/shared_widgets.py` (helper) |

---

## Things that DO NOT move

These stay in the original `D:\xiaorui_macOS\scripts\refellips\` work area as historical artifacts; they are NOT part of the new package:

- `SE_DataGenerator_v0.1.py` … `v0.9.2.py` (under `archive/`)
- `SE_GUIFit_v0.1.py` … `v0.9.7.py` (under `archive/`)
- `ellips_fitter_gui*.py`, `SE_fitterGUI*.py`, `sio2_*_gui.py`, `subGEN_GUI*.py`, `dispersion_gui.py`, `convert_data.py`, `fix_dispersion.py`, `temp.py` (under `archive/`)
- The `changelogs/` directory in the work area (we have our own `CHANGELOG.md`)
- `data/experimental/` (private lab data — not for redistribution)
- `debugs/`, `__pycache__/`, `.pytest_cache/`

These CAN move (under their canonical names):

- `se_inversion.py` → `optics/se_inversion.py` (rename to avoid `inversion` vs `epsilon` confusion; package-private functions prefixed `_`)
- `se_epsilon2.py` → `optics/se_epsilon.py` (drop the `2`; epsilon module covers ε1, ε2, joint)

---

## Work area pointer

The original work area stays at `D:\xiaorui_macOS\scripts\refellips\` for as
long as we need it for line-level cross-referencing. Once Phase 6 ships the
1.0 release, the legacy scripts become archive-only. The new home for
synthetic test data is `D:\xiaorui_macOS\scripts\se-ellipsometry\examples\data\`
(committed) plus the work area's `data/synthetic/` (gitignored).