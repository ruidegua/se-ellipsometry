"""gui/fitter_tools -- Tools dialogs for the Fitter tab.

Phase 19: full port of the legacy SE_GUIFit_v0.9.8.py tools:

  show_invert_dialog(tab)          -- _action_invert_to_nk
  show_fit_epsilon_dialog(tab)     -- _action_fit_epsilon_analytic (v0.9.2 unified)
  show_epsilon_spectrum(tab)       -- _action_show_epsilon2
  show_bspline_dialog(tab)         -- _action_bspline_inversion  (v0.2.1)

All four receive the FitterTab instance so they can read data / layers
and write results back (log, apply_to_substrate, last_* caches).
"""

from __future__ import annotations

import contextlib
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

import numpy as np
from matplotlib.figure import Figure
import matplotlib.patches

from se_ellipsometry.gui.shared_widgets import embed_matplotlib, pick_save_path

# ---------------------------------------------------------------------------
# Invert Psi,Delta -> n,k,eps
# ---------------------------------------------------------------------------

def _invert_spectrum(tab) -> dict | None:
    """Run inversion with delta-sign detection; cache + return df dict."""
    from se_ellipsometry.optics.se_inversion import (
        detect_delta_convention,
        invert_dataframe,
    )

    aoi = tab.aois if tab.aois is not None else np.full_like(tab.wavelengths, tab.aoi)
    sign_check = detect_delta_convention(
        np.asarray(tab.psi_meas, dtype=float),
        np.asarray(tab.delta_meas, dtype=float),
        n_ambient=1.0,
    )
    delta_use = sign_check["suggested_delta"]
    sign_corrected = not sign_check["sign_correct"]
    if sign_corrected:
        tab.log(
            f"  Invert: Delta sign auto-corrected "
            f"({sign_check['k_negative_fraction'] * 100:.0f}% k<0 with raw Delta; "
            f"using -Delta internally (refnx convention))."
        )
    else:
        tab.log(
            f"  Invert: Delta sign OK "
            f"(k_negative_fraction={sign_check['k_negative_fraction'] * 100:.1f}%)."
        )
    df = invert_dataframe(
        tab.psi_meas, delta_use, aoi, n_ambient=1.0, wavelength_nm=tab.wavelengths,
    )
    tab.last_inversion = {
        "wavelength_nm": np.asarray(tab.wavelengths, dtype=float),
        "n": df["n"].to_numpy(),
        "k": df["k"].to_numpy(),
        "eps1": df["eps1"].to_numpy(),
        "eps2": df["eps2"].to_numpy(),
        "delta_use": delta_use,
        "sign_corrected": sign_corrected,
        "sign_check": sign_check,
    }
    return tab.last_inversion


def show_invert_dialog(tab) -> None:
    """(v0.6 legacy) Analytical inversion: Ψ, Δ, AOI -> n, k, ε1, ε2.

    Assumes a BARE (semi-infinite) substrate; with a film the result is
    a 'pseudo' n,k (sanity check only).
    """
    if not tab._require_data():
        return
    try:
        inv = _invert_spectrum(tab)
    except Exception as e:
        messagebox.showerror("Invert failed", str(e))
        return
    wl = inv["wavelength_nm"]
    n_arr, k_arr = inv["n"], inv["k"]
    eps1, eps2 = inv["eps1"], inv["eps2"]

    win = tk.Toplevel(tab.frame)
    win.title("Inverted n, k, ε")
    win.geometry("900x640")

    info = ttk.Label(
        win,
        text=(
            "Bare-substrate analytic inversion (pseudo n,k if a film is present).\n"
            f"Delta sign: {'auto-corrected' if inv['sign_corrected'] else 'OK'}  |  "
            f"N = {len(wl)} pts\n"
            "Use 'Fit analytic inverted ε' to fit oscillators to this spectrum."
        ),
        foreground="gray", justify=tk.LEFT, wraplength=860,
    )
    info.pack(fill="x", padx=8, pady=4)

    # Table (sampled)
    tree_frame = ttk.Frame(win)
    tree_frame.pack(fill="both", expand=True, padx=8, pady=4)
    tree = ttk.Treeview(
        tree_frame, columns=("wl", "n", "k", "eps1", "eps2"),
        show="headings", height=12,
    )
    for col, w in [("wl", 80), ("n", 90), ("k", 90), ("eps1", 100), ("eps2", 100)]:
        tree.heading(col, text=col)
        tree.column(col, width=w)
    vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=vsb.set)
    tree.pack(side="left", fill="both", expand=True)
    vsb.pack(side="right", fill="y")
    step = max(1, len(wl) // 400)
    for i in range(0, len(wl), step):
        tree.insert(
            "", "end",
            values=(f"{wl[i]:.1f}", f"{n_arr[i]:.4f}", f"{k_arr[i]:.4f}",
                    f"{eps1[i]:.3f}", f"{eps2[i]:.3f}"),
        )

    # Plot: n,k | eps1,eps2
    fig = Figure(figsize=(8.5, 3.4), dpi=100)
    ax1 = fig.add_subplot(121)
    ax1.plot(wl, n_arr, "b-", lw=1.4, label="n")
    ax1.plot(wl, k_arr, "r-", lw=1.4, label="k")
    ax1.set(xlabel="λ (nm)", ylabel="n, k")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)
    ax2 = fig.add_subplot(122)
    ax2.plot(wl, eps1, "b-", lw=1.4, label="ε1")
    ax2.plot(wl, eps2, "r-", lw=1.4, label="ε2")
    ax2.set(xlabel="λ (nm)", ylabel="ε1, ε2")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    embed_matplotlib(win, fig)

    # Summary
    i_max = int(np.argmax(eps2))
    peak_wl = wl[i_max]
    peak_eps2 = eps2[i_max]
    summary = (
        f"n range [{n_arr.min():.3f}, {n_arr.max():.3f}], "
        f"k max {k_arr.max():.3f}, "
        f"eps2 peak {peak_eps2:.3f} at {peak_wl:.1f} nm ({1240.0 / peak_wl:.3f} eV)"
    )
    ttk.Label(win, text=summary, foreground="#0066cc").pack(fill="x", padx=8, pady=2)

    def _export():
        import pandas as pd

        path = pick_save_path(win, default_name="inverted_nk.csv")
        if not path:
            return
        df = pd.DataFrame({
            "wavelength_nm": wl, "n": n_arr, "k": k_arr,
            "eps1": eps1, "eps2": eps2,
        })
        df.to_csv(path, index=False)
        tab.log(f"✓ exported inversion -> {path}")
        messagebox.showinfo("Exported", f"Saved to {path}")

    btns = ttk.Frame(win)
    btns.pack(fill="x", padx=8, pady=4)
    ttk.Button(btns, text="Export CSV", command=_export).pack(side="left", padx=4)
    ttk.Button(btns, text="Close", command=win.destroy).pack(side="right", padx=4)

    tab.log(
        f"  inverted {len(wl)} points -- n range [{n_arr.min():.3f}, {n_arr.max():.3f}]"
    )


# ---------------------------------------------------------------------------
# Fit analytic inverted epsilon (unified eps1/eps2/both dialog)
# ---------------------------------------------------------------------------

def _build_refellips_model(kind: str, params: dict):
    """Build a refellips-compatible model object for n_complex mode."""
    from se_ellipsometry.core.layer import DispersionModel

    dm = DispersionModel(kind)
    for pname, val in params.items():
        if pname in dm.param_dict:
            dm.param_dict[pname].value = val
    return dm.build()


def _fit_eps_with_target(tab, wl, eps1_data, eps2_data, models, target, combination_mode):
    """Dispatch to the right se_epsilon fitter."""
    from se_ellipsometry.optics.se_epsilon import (
        fit_models_to_epsilon,
        fit_models_to_epsilon_both,
    )

    if target == "both":
        return fit_models_to_epsilon_both(
            wl, eps1_data, eps2_data, models=models,
            combination_mode=combination_mode,
        )
    return fit_models_to_epsilon(
        wl,
        eps1_data=eps1_data if target == "eps1" else None,
        eps2_data=eps2_data if target == "eps2" else None,
        models=models, target=target,
        combination_mode=combination_mode,
    )


def show_fit_epsilon_dialog(tab) -> None:
    """(v0.9.2 legacy) Unified dialog: fit oscillators to inverted epsilon.

    Target radio: eps1 / eps2 / eps1+eps2 joint (default joint).
    Oscillator cards: kind + params (val/vary/bounds), add/remove.
    Live preview (eps2 + eps1 + residual stacked) with per-oscillator
    components; Cache/Restore; combination mode eps vs n_complex;
    Apply to substrate (v0.9.8: transferred params default vary=True).
    """
    if not tab._require_data():
        return
    # Ensure inversion exists (auto-invert if missing)
    inv = getattr(tab, "last_inversion", None)
    if inv is None:
        try:
            inv = _invert_spectrum(tab)
        except Exception as e:
            messagebox.showerror("Invert failed", str(e))
            return
    wl = np.asarray(inv["wavelength_nm"], dtype=float)
    energies = 1240.0 / wl
    eps1_data = np.asarray(inv["eps1"], dtype=float)
    eps2_data = np.asarray(inv["eps2"], dtype=float)
    inv.get("sign_check")
    sign_note = (
        f"Delta sign: {'corrected' if inv.get('sign_corrected') else 'OK'}\n"
    )

    from se_ellipsometry.optics.se_epsilon import (
        MODEL_PARAM_SPECS,
        eps1_formula,
        eps2_formula,
    )

    win = tk.Toplevel(tab.frame)
    win.title("Fit analytic inverted ε")
    # Default fallback geometry (used if maximize isn't supported).
    win.geometry("1100x780")
    # Open maximized so users immediately see all three columns
    # (oscillators / preview / results) plus the toolbar.
    try:
        win.state("zoomed")
    except tk.TclError:
        try:
            win.wm_attributes("-zoomed", True)
        except tk.TclError:
            pass

    info = ttk.Label(
        win,
        text=(
            "Fit a sum of oscillators to bare-substrate inverted ε(ω).\n"
            "Each oscillator's params can be varied or fixed. After Fit, row "
            "entries auto-update; Cache saves/restores config.\n"
            + sign_note +
            "Strong absorption (k_max >~5) → inversion numerically unstable; "
            "use Fit Lorentz to (Psi,Delta) instead."
        ),
        foreground="gray", justify=tk.LEFT, wraplength=1060,
    )
    info.pack(fill="x", padx=8, pady=4)

    # Inputs info bar
    info_frame = ttk.LabelFrame(win, text="Inputs (from last inversion)", padding=5)
    info_frame.pack(fill="x", padx=8, pady=4)
    idx_peak = int(np.argmax(eps2_data))
    En_peak = float(energies[idx_peak])
    peak_eps2 = float(eps2_data[idx_peak])
    ttk.Label(info_frame, text=f"  N points: {len(wl)}").grid(row=0, column=0, sticky="w", padx=4)
    ttk.Label(info_frame, text=f"  eps2 peak: {peak_eps2:.4g}").grid(row=0, column=1, sticky="w", padx=4)
    ttk.Label(
        info_frame, text=f"  peak energy: {En_peak:.4f} eV (= {wl[idx_peak]:.1f} nm)",
    ).grid(row=0, column=2, sticky="w", padx=4)
    ttk.Label(
        info_frame,
        text=f"  Delta sign: {'corrected' if inv.get('sign_corrected') else 'OK'}",
    ).grid(row=0, column=3, sticky="w", padx=4)

    # Target radio
    target_frame = ttk.Frame(win)
    target_frame.pack(fill="x", padx=8, pady=2)
    ttk.Label(target_frame, text="Fit target:").pack(side="left", padx=(0, 6))
    target_var = tk.StringVar(value="both")
    for text, val in [("eps2", "eps2"), ("eps1", "eps1"), ("joint eps1+eps2", "both")]:
        ttk.Radiobutton(
            target_frame, text=text, variable=target_var, value=val,
            command=lambda: _redraw_preview_local(),
        ).pack(side="left", padx=4)

    # Combination mode
    combo_frame = ttk.Frame(win)
    combo_frame.pack(fill="x", padx=8, pady=2)
    ttk.Label(combo_frame, text="Combination:").pack(side="left", padx=(0, 4))
    combination_mode_var = tk.StringVar(value="eps")
    ttk.Radiobutton(
        combo_frame, text="eps", variable=combination_mode_var, value="eps",
    ).pack(side="left", padx=2)
    ttk.Radiobutton(
        combo_frame, text="n_complex", variable=combination_mode_var, value="n_complex",
    ).pack(side="left", padx=2)
    ttk.Label(
        combo_frame,
        text="(eps=direct; n_complex=matches refellips/SE_DataGenerator)",
        foreground="gray",
    ).pack(side="left", padx=8)

    # Paned: left oscillators, right plot
    paned = ttk.PanedWindow(win, orient=tk.HORIZONTAL)
    paned.pack(fill="both", expand=True, padx=8, pady=4)
    left_pane = ttk.Frame(paned)
    middle_pane = ttk.Frame(paned)
    right_pane = ttk.Frame(paned)
    paned.add(left_pane, weight=2)
    paned.add(middle_pane, weight=3)
    paned.add(right_pane, weight=2)

    # ----- Add-buttons + Cache rows (placed ABOVE the oscillator list) -----
    add_row1 = ttk.Frame(left_pane)
    add_row1.pack(fill="x", padx=4, pady=(2, 1))
    for kind in ["Lorentz", "Drude", "Cauchy"]:
        ttk.Button(add_row1, text=f"+ {kind}",
                   command=lambda k=kind: add_oscillator_local(k)).pack(side="left", padx=2)
    add_row2 = ttk.Frame(left_pane)
    add_row2.pack(fill="x", padx=4, pady=1)
    for kind in ["Gauss", "TaucLorentz", "Sellmeier"]:
        ttk.Button(add_row2, text=f"+ {kind}",
                   command=lambda k=kind: add_oscillator_local(k)).pack(side="left", padx=2)
    cache_row = ttk.Frame(left_pane)
    cache_row.pack(fill="x", padx=4, pady=(1, 2))
    cache_state = {"cached": None}
    cache_label = ttk.Label(cache_row, text="(no cache)")
    cache_label.pack(side="left", padx=8)

    def _do_cache_local():
        cache_state["cached"] = _read_models_from_rows_local()
        cache_label.configure(text=f"(cached {len(cache_state['cached'])} oscillators)")
        tab.log(f"  cached {len(cache_state['cached'])} oscillators")

    def _do_reset_cache_local():
        if cache_state["cached"] is None:
            messagebox.showinfo("No cache", "Click Cache first", parent=win)
            return
        for o in list(osc_rows):
            o["widgets"]["card"].destroy()
        osc_rows.clear()
        for m in cache_state["cached"]:
            add_oscillator_local(m["kind"])
            meta = osc_rows[-1]
            for pname, pst in meta["param_states"].items():
                vv, vrv, bv = pst
                if pname in m["params"]:
                    vv.set(f"{m['params'][pname]['value']:.4g}")
                    vrv.set(m["params"][pname]["vary"])
                    bnd = m["params"][pname]["bounds"]
                    bv.set(f"[{bnd[0]:.3g},{bnd[1]:.3g}]")
        tab.log(f"  reset to {len(cache_state['cached'])} cached oscillators")

    ttk.Button(cache_row, text="Cache", command=_do_cache_local).pack(side="left", padx=2)
    ttk.Button(cache_row, text="Reset Cache", command=_do_reset_cache_local).pack(side="left", padx=2)

    # CSV import / export row
    csv_row = ttk.Frame(left_pane)
    csv_row.pack(fill="x", padx=4, pady=(1, 2))

    def _do_export_csv_local():
        """Save current oscillator cards to a CSV file."""
        from se_ellipsometry.io.csv_oscillators import write_oscillators_csv

        raw = _read_models_from_rows_local()
        if not raw:
            messagebox.showinfo("No oscillators", "Add at least one oscillator first.", parent=win)
            return
        # The dialog's row format is:
        #   {"kind": str, "name": str,
        #    "params": {pname: {"value": val, "vary": v, "bounds": (lb, ub)}}}
        # write_oscillators_csv expects:
        #   {"kind": str,
        #    "params": {pname: val},
        #    "vary":   {pname: bool},
        #    "bounds": {pname: (lb, ub)}}
        models = []
        for r in raw:
            params = {p: d["value"] for p, d in r["params"].items()}
            vary = {p: bool(d["vary"]) for p, d in r["params"].items()}
            bounds = {p: tuple(d["bounds"]) for p, d in r["params"].items()}
            models.append({"kind": r["kind"], "params": params, "vary": vary, "bounds": bounds})
        path = filedialog.asksaveasfilename(
            title="Export oscillators to CSV",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            initialfile="oscillators.csv",
            parent=win,
        )
        if not path:
            return
        try:
            n = write_oscillators_csv(models, path)
            tab.log(f"  exported {n} oscillator parameter rows -> {path}")
            messagebox.showinfo(
                "Export complete",
                f"Wrote {n} rows for {len(models)} oscillator(s) to:\n{path}",
                parent=win,
            )
        except Exception as e:
            messagebox.showerror("Export failed", str(e), parent=win)

    def _do_import_csv_local():
        """Load oscillator cards from a CSV file.

        Each oscillator in the CSV becomes a new card in the dialog
        with the recorded value / vary / bounds populated.
        """
        from se_ellipsometry.io.csv_oscillators import read_oscillators_csv

        path = filedialog.askopenfilename(
            title="Import oscillators from CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            parent=win,
        )
        if not path:
            return
        try:
            models = read_oscillators_csv(path)
        except Exception as e:
            messagebox.showerror("Import failed", str(e), parent=win)
            return
        if not models:
            messagebox.showinfo("Empty CSV", "No oscillator rows found in the file.", parent=win)
            return
        # Apply each imported oscillator on top of the existing list
        # (do not wipe -- user may have built a setup they want to keep).
        for m in models:
            add_oscillator_local(m["kind"])
            row = osc_rows[-1]
            for pname, pspec in MODEL_PARAM_SPECS[m["kind"]].items():
                if pname in m["params"] and pname in row["param_states"]:
                    val_var, vary_var, bnd_var = row["param_states"][pname]
                    val_var.set(f"{m['params'][pname]:.6g}")
                    vary_var.set(bool(m["vary"].get(pname, True)))
                    lb, ub = m["bounds"].get(pname, pspec[1])
                    bnd_var.set(f"[{lb:.4g},{ub:.4g}]")
        tab.log(f"  imported {len(models)} oscillator(s) from {path}")
        _redraw_preview_local()

    ttk.Button(csv_row, text="Export CSV", command=_do_export_csv_local).pack(
        side="left", padx=2,
    )
    ttk.Button(csv_row, text="Import CSV", command=_do_import_csv_local).pack(
        side="left", padx=2,
    )

    # Oscillator list (scrollable) -- fill remaining vertical space
    list_outer = ttk.LabelFrame(left_pane, text="Oscillators", padding=5)
    list_outer.pack(fill="both", expand=True)
    canvas = tk.Canvas(list_outer, height=260)
    scrollbar = ttk.Scrollbar(list_outer, orient="vertical", command=canvas.yview)
    list_frame = ttk.Frame(canvas)
    canvas.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)
    canvas.create_window((0, 0), window=list_frame, anchor="nw")

    def _on_list_config(_e):
        canvas.configure(scrollregion=canvas.bbox("all"))

    list_frame.bind("<Configure>", _on_list_config)
    osc_rows: list[dict] = []
    _syncing_local = [False]

    def _make_param_widgets(parent_frame, pname, pspec):
        if pname is None:
            return None, None, None
        val0, bounds0, vary0 = pspec
        row_f = ttk.Frame(parent_frame)
        row_f.pack(fill="x", padx=2, pady=1)
        ttk.Label(row_f, text=pname + ":", width=6).pack(side="left", padx=2)
        val_var = tk.StringVar(value=f"{val0:.4g}")
        ttk.Entry(row_f, textvariable=val_var, width=9).pack(side="left", padx=2)
        vary_var = tk.BooleanVar(value=vary0)
        ttk.Checkbutton(row_f, text="v", variable=vary_var, width=2).pack(side="left", padx=2)
        bnd_var = tk.StringVar(value=f"[{bounds0[0]:.3g},{bounds0[1]:.3g}]")
        ttk.Entry(row_f, textvariable=bnd_var, width=15).pack(side="left", padx=2)
        return val_var, vary_var, bnd_var

    def _attach_traces_local(meta):
        def _make_trace_cb():
            def cb(*_a):
                if not _syncing_local[0]:
                    _redraw_preview_local()
            return cb

        for _pname, (val_var, _vary_var, _bnd_var) in meta["param_states"].items():
            val_var.trace_add("write", _make_trace_cb())

    def _redraw_preview_local(fit_total_eps1=None, fit_total_eps2=None, result=None):
        if preview_fig_holder["fig"] is None:
            return
        models = _read_models_from_rows_local()
        try:
            fig = preview_fig_holder["fig"]
            canvas_w = preview_fig_holder["canvas"]
            fig.clear()
            colors = ["C0", "C1", "C2", "C3", "C4", "C5"]
            ax_e2 = fig.add_subplot(311)
            # We deliberately do NOT sharex between eps2 and eps1/residual.
            # The user wants rubber-band zoom on eps2 to leave eps1 and
            # residual untouched. Sharing would propagate the new xlim
            # to siblings. We manually align xlim after each redraw.
            ax_e1 = fig.add_subplot(312)
            ax_r = fig.add_subplot(313)
            # Default xlim alignment: eps1 and residual mirror eps2.
            if _zoom_eps2_state.get("applied", False):
                # User has zoomed eps2 before -- preserve that view.
                ax_e1.set_xlim(ax_e2.get_xlim())
                ax_r.set_xlim(ax_e2.get_xlim())
            # Re-wire rubber-band zoom events on the NEW eps2 axes; the
            # old connection IDs are stale because fig.clear() destroyed
            # the old axes objects. _connect_eps2_zoom is idempotent.
            _connect_eps2_zoom(ax_e2)
            # Don't re-set figsize here -- forcing 7x7.5 inches on every
            # redraw leaves the old pixels in the canvas when the widget
            # resizes, producing visible "ghost" duplicates. The initial
            # figsize set during fig creation is enough; matplotlib's
            # tkagg draw() adapts to the widget's actual pixel size.

            use_post_fit_e2 = (fit_total_eps2 is not None) and (result is not None)
            use_post_fit_e1 = (fit_total_eps1 is not None) and (result is not None)

            # Determine combination mode for the LIVE sum curve.
            # Post-fit uses the values cached from do_fit (already in the
            # correct combination). Live (no result yet) honours the
            # current radio button.
            cm_live = combination_mode_var.get()
            # Cache the n_complex total so both the eps1 and eps2 panels
            # use the same numbers without recomputing.
            n_complex_total: tuple[np.ndarray, np.ndarray] | None = None
            if (
                (not use_post_fit_e1 or not use_post_fit_e2)
                and cm_live == "n_complex"
            ):
                n_complex_total = _compute_live_total_n_complex(models, energies)

            # ---- eps2 panel ----
            ax_e2.plot(energies, eps2_data, "k.-", ms=3, lw=0.8, label="data eps2")
            total_e2 = np.zeros_like(energies)
            comps_e2 = _compute_osc_components(models, result, "eps2") if use_post_fit_e2 \
                else _compute_live_components(models, eps2_formula, energies, "eps2_idx")
            for i, (kind_name, e2_comp) in enumerate(comps_e2):
                if np.any(np.abs(e2_comp) > 1e-15):
                    ax_e2.plot(energies, e2_comp, "--", color=colors[i % 6], lw=1.0,
                               alpha=0.85, label=f"{kind_name}")
                total_e2 += e2_comp
            if fit_total_eps2 is not None:
                total_e2 = np.asarray(fit_total_eps2, dtype=float)
            elif n_complex_total is not None:
                # Live sum: use n_complex combination (sum of n+ik, then
                # square). This matches the do_fit n_complex branch and
                # the legacy SE_GUIFit_v0.9.8 preview.
                total_e2 = n_complex_total[1]
            ax_e2.plot(
                energies, total_e2, "r-", lw=1.6,
                label="fit sum" if fit_total_eps2 is not None else "sum (live)",
            )
            ax_e2.set(xlabel="", ylabel="ε2")
            ax_e2.legend(fontsize=7, loc="best")
            ax_e2.grid(alpha=0.3, which='both')
            # Apply ε2 Y-axis scale (linear/log) from toggle.
            # nonpositive='clip' lets matplotlib handle eps2<=0 without crashing.
            try:
                ax_e2.set_yscale(
                    eps2_yscale_var.get(),
                    nonpositive='clip' if eps2_yscale_var.get() == 'log' else 'mask',
                )
            except (ValueError, TypeError):
                ax_e2.set_yscale(eps2_yscale_var.get())

            # ---- eps1 panel ----
            ax_e1.plot(energies, eps1_data, "k.-", ms=3, lw=0.8, label="data eps1")
            total_e1 = np.zeros_like(energies)
            comps_e1 = _compute_osc_components(models, result, "eps1") if use_post_fit_e1 \
                else _compute_live_components(models, eps1_formula, energies, "eps1_idx")
            for i, (kind_name, e1_comp) in enumerate(comps_e1):
                if np.any(np.abs(e1_comp) > 1e-15):
                    ax_e1.plot(energies, e1_comp, "--", color=colors[i % 6], lw=1.0,
                               alpha=0.85, label=f"{kind_name}")
                total_e1 += e1_comp
            if fit_total_eps1 is not None:
                total_e1 = np.asarray(fit_total_eps1, dtype=float)
            elif n_complex_total is not None:
                # Live sum: n_complex combination (cached from the eps2
                # block above to avoid recomputing).
                total_e1 = n_complex_total[0]
            ax_e1.plot(
                energies, total_e1, "r-", lw=1.6,
                label="fit sum" if fit_total_eps1 is not None else "sum (live)",
            )
            ax_e1.set(xlabel="", ylabel="ε1")
            ax_e1.legend(fontsize=7, loc="best")
            ax_e1.grid(alpha=0.3)

            # ---- residual panel ----
            has_any = False
            if fit_total_eps2 is not None:
                res_e2 = eps2_data - np.asarray(fit_total_eps2, dtype=float)
                ax_r.plot(energies, res_e2, "g.-", ms=3, lw=0.8, label="residual ε2")
                has_any = True
            if fit_total_eps1 is not None:
                res_e1 = eps1_data - np.asarray(fit_total_eps1, dtype=float)
                ax_r.plot(energies, res_e1, "m.-", ms=2, lw=0.6, alpha=0.7, label="residual ε1")
                has_any = True
            if has_any:
                ax_r.axhline(0, color="k", lw=0.5, ls="--", alpha=0.5)
                res_sq = 0.0
                res_n = 0
                if fit_total_eps2 is not None:
                    res_sq += np.sum(res_e2 ** 2)
                    res_n += len(res_e2)
                if fit_total_eps1 is not None:
                    res_sq += np.sum(res_e1 ** 2)
                    res_n += len(res_e1)
                rmse = np.sqrt(res_sq / max(res_n, 1))
                ax_r.text(0.02, 0.95, f"RMSE = {rmse:.3e}  ({res_n} pts)",
                          transform=ax_r.transAxes, fontsize=8, verticalalignment="top",
                          bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
                ax_r.set(xlabel="E (eV)", ylabel="residual")
                ax_r.legend(fontsize=7, loc="best")
                ax_r.grid(alpha=0.3)
            else:
                ax_r.text(0.5, 0.5, "Click Fit to show residual",
                          transform=ax_r.transAxes, ha="center", va="center",
                          fontsize=10, color="gray")
                ax_r.set(xlabel="E (eV)", ylabel="residual")
                ax_r.grid(alpha=0.3)
            fig.tight_layout()
            canvas_w.draw()
        except Exception as e:
            tab.log(f"  preview error: {e}")

    def _compute_osc_components(models, result, which):
        """Per-oscillator eps1/eps2 components from fitted params."""
        from se_ellipsometry.optics.se_epsilon import _normalize_kind

        out = []
        for mi, m in enumerate(result["models"]):
            # refnx classes sometimes carry a suffix that doesn't match our
            # canonical kind (e.g. DrudeSE -> Drude). Normalize so the
            # eps1/eps2 formula dispatch works.
            kind = _normalize_kind(type(m).__name__)
            m_params = {}
            for pr in result["params"]:
                if pr["model_idx"] == mi:
                    pname = pr["name"].split("_", 1)[1]
                    m_params[pname] = pr["value"]
            if which == "eps1":
                comp = eps1_formula(kind, m_params, energies)
            else:
                _, comp = eps2_formula(kind, m_params, energies)
            out.append((kind, comp))
        return out

    def _compute_live_components(models, formula_fn, energies_arr, idx_attr):
        out = []
        for _i, m in enumerate(models):
            flat = {p: pv["value"] for p, pv in m["params"].items()}
            res = formula_fn(m["kind"], flat, energies_arr)
            comp = res if idx_attr == "eps1_idx" else res[1]
            out.append((m["kind"], comp))
        return out

    def _compute_live_total_n_complex(models, energies_arr):
        """Live total eps1/eps2 using n_complex combination (matches do_fit).

        Returns (eps1_total, eps2_total). For each oscillator we build a
        refellips-compatible model and sum its n+ik at the wavelengths
        corresponding to the energies. The total eps = (sum (n+ik))^2.

        If a model can't be built (empty params), its contribution is 0.
        """
        wl_nm = 1240.0 / np.asarray(energies_arr, dtype=float)
        n_total = np.zeros_like(energies_arr, dtype=float)
        k_total = np.zeros_like(energies_arr, dtype=float)
        for m in models:
            flat = {p: pv["value"] for p, pv in m["params"].items()}
            if not flat:
                continue
            try:
                _m = _build_refellips_model(m["kind"], flat)
                _n_ik = np.asarray(_m.complex(wl_nm), dtype=np.complex128)
                n_total += _n_ik.real
                k_total += _n_ik.imag
            except Exception:
                # Fall back to direct eps contribution if n_complex fails
                # for some reason; this keeps the live preview drawing.
                _, e2 = eps2_formula(m["kind"], flat, energies_arr)
                e1 = eps1_formula(m["kind"], flat, energies_arr)
                n_total += np.sqrt(np.maximum(e1, 1e-30))
                k_total += np.sqrt(np.maximum(e2, 1e-30))
        _combined = (n_total + 1j * k_total) ** 2
        return _combined.real, _combined.imag

    def _read_models_from_rows_local():
        models = []
        for o in osc_rows:
            params = {}
            for pname, (val_var, vary_var, bnd_var) in o["param_states"].items():
                try:
                    val = float(val_var.get())
                except ValueError:
                    val = 1.0
                vary = bool(vary_var.get())
                try:
                    bnd_str = bnd_var.get().strip("[]").split(",")
                    bounds = (float(bnd_str[0]), float(bnd_str[1]))
                except Exception:
                    bounds = (0.001, 200.0)
                params[pname] = {"value": val, "vary": vary, "bounds": bounds}
            models.append({"kind": o["kind"], "name": o["name"], "params": params})
        return models

    def add_oscillator_local(kind="Lorentz"):
        idx = len(osc_rows) + 1
        name = f"{kind}{idx}"
        spec = MODEL_PARAM_SPECS[kind]
        card = ttk.LabelFrame(list_frame, text=f"  #{idx}   {kind}   ", padding=4)
        card.pack(fill="x", padx=2, pady=3, anchor="nw")
        hdr = ttk.Frame(card)
        hdr.pack(fill="x", pady=(0, 2))
        rm_btn = ttk.Button(hdr, text="Remove", width=8)
        rm_btn.pack(side="right", padx=2)
        param_widgets = {}
        for pname, pspec in spec.items():
            vv, vrv, bv = _make_param_widgets(card, pname, pspec)
            param_widgets[pname] = (vv, vrv, bv)
        meta = {
            "kind": kind, "name": name, "idx": idx,
            "widgets": {"card": card}, "param_states": param_widgets,
            "remove_btn": rm_btn,
        }

        def make_rm(this_meta):
            def _rm():
                this_meta["widgets"]["card"].destroy()
                osc_rows.remove(this_meta)
                for ri, o in enumerate(osc_rows, start=1):
                    o["idx"] = ri
                    o["widgets"]["card"].configure(text=f"  #{ri}   {o['kind']}   ")
                    o["name"] = f"{o['kind']}{ri}"
                _redraw_preview_local()
            return _rm

        rm_btn.configure(command=make_rm(meta))
        osc_rows.append(meta)
        _attach_traces_local(meta)
        _redraw_preview_local()

    # Plot frame (middle pane)
    plot_frame = ttk.LabelFrame(middle_pane, text="Preview", padding=5)
    plot_frame.pack(fill="both", expand=True)
    preview_fig_holder: dict = {"fig": None, "canvas": None, "toolbar": None}
    # Track size changes so the canvas can refresh on resize (avoids ghosting).
    preview_fig_holder["fig"] = Figure(figsize=(6, 7), dpi=100)
    preview_fig_holder["canvas"], preview_fig_holder["toolbar"] = embed_matplotlib(
        plot_frame, preview_fig_holder["fig"],
    )

    def _on_plot_resize(_e):
        with contextlib.suppress(Exception):
            preview_fig_holder["canvas"].draw_idle()

    plot_frame.bind("<Configure>", _on_plot_resize)

    # Per-subplot zoom / reset buttons for the ε2 panel.
    #
    # The NavigationToolbar (zoom/pan/save/home) above the canvas applies
    # to the WHOLE figure -- it would zoom eps1 and residual along with
    # eps2, which the user doesn't want. So we implement a separate
    # rubber-band zoom that:
    #   - captures mouse events ONLY on the eps2 axes (via event filter),
    #   - leaves eps1 / residual xlim/ylim untouched on release,
    #   - has a Reset button to restore eps2's autoscale view.
    #
    # We connect the events on the eps2 axes after every redraw
    # (in `_redraw_preview_local` below) so they survive fig.clear().
    eps2_btn_row = ttk.Frame(plot_frame)
    eps2_btn_row.pack(side="bottom", fill="x", padx=4, pady=(0, 2))

    # Mutable state shared between the button callbacks and the
    # matplotlib event handlers. Stored on the closure so callbacks and
    # event handlers see the same dict.
    _zoom_eps2_state: dict = {
        "active": False,         # button toggled this mode on
        "start": None,           # (xdata, ydata) at button_press
        "rect": None,            # matplotlib Rectangle patch during drag
        "applied": False,        # True after a successful rubber-band zoom
        "cid_press": None,       # matplotlib connection ids
        "cid_release": None,
        "cid_motion": None,
    }
    _zoom_eps2_status_var = tk.StringVar(value="")  # shows "ε2 zoom: click-drag" hint
    eps2_yscale_var = tk.StringVar(value='linear')   # 'linear' | 'log'

    def _connect_eps2_zoom(ax_e2):
        """Wire button/motion/release events on ax_e2 for rubber-band zoom.

        Idempotent: disconnects any existing connections before reconnecting.
        Connections must be re-established after every fig.clear() in
        _redraw_preview_local, otherwise the events would go to stale
        axes.
        """
        for key in ("cid_press", "cid_release", "cid_motion"):
            cid = _zoom_eps2_state.get(key)
            if cid is not None:
                try:
                    preview_fig_holder["fig"].canvas.mpl_disconnect(cid)
                except Exception:
                    pass
                _zoom_eps2_state[key] = None

        def _on_press(event):
            # Only react when zoom mode is active AND the click is on
            # our eps2 axes (mpl sends events for every axes; we filter).
            if not _zoom_eps2_state["active"]:
                return
            if event.inaxes is not ax_e2:
                return
            if event.xdata is None or event.ydata is None:
                return
            _zoom_eps2_state["start"] = (event.xdata, event.ydata)
            if _zoom_eps2_state["rect"] is not None:
                try:
                    _zoom_eps2_state["rect"].remove()
                except Exception:
                    pass
                _zoom_eps2_state["rect"] = None
            # Initial zero-width preview rectangle anchored at the click.
            rect = matplotlib.patches.Rectangle(
                (event.xdata, event.ydata),
                0.0, 0.0,
                facecolor="#cccccc", edgecolor="black",
                alpha=0.4, fill=True, lw=0.6,
            )
            ax_e2.add_patch(rect)
            _zoom_eps2_state["rect"] = rect
            preview_fig_holder["canvas"].draw_idle()

        def _on_motion(event):
            if not _zoom_eps2_state["active"]:
                return
            if event.inaxes is not ax_e2:
                return
            start = _zoom_eps2_state["start"]
            if start is None:
                return
            x0, y0 = start
            x1 = event.xdata
            y1 = event.ydata
            if x1 is None or y1 is None:
                return
            if _zoom_eps2_state["rect"] is None:
                return
            # Redraw the preview rectangle in data coordinates so the
            # cursor's x and y both feed into the box geometry. Use a
            # new Rectangle anchored at (min_x, min_y) with width/height
            # in data units.
            try:
                _zoom_eps2_state["rect"].remove()
            except Exception:
                pass
            rect = matplotlib.patches.Rectangle(
                (min(x0, x1), min(y0, y1)),
                abs(x1 - x0), abs(y1 - y0),
                facecolor="#cccccc", edgecolor="black",
                alpha=0.4, fill=True, lw=0.6,
            )
            ax_e2.add_patch(rect)
            _zoom_eps2_state["rect"] = rect
            preview_fig_holder["canvas"].draw_idle()

        def _on_release(event):
            if not _zoom_eps2_state["active"]:
                return
            if event.inaxes is not ax_e2:
                return
            start = _zoom_eps2_state["start"]
            if start is None:
                return
            x0, y0 = start
            x1 = event.xdata
            y1 = event.ydata
            if x1 is None or y1 is None:
                _clear_zoom_ephemeral(ax_e2)
                _zoom_eps2_state["start"] = None
                return
            # Apply zoom only if the rectangle has meaningful extent
            # (otherwise a single click would zoom to a single pixel).
            if abs(x1 - x0) < 1e-12:
                _clear_zoom_ephemeral(ax_e2)
                _zoom_eps2_state["start"] = None
                return
            ax_e2.set_xlim(min(x0, x1), max(x0, x1))
            ax_e2.set_ylim(min(y0, y1), max(y0, y1))
            _zoom_eps2_state["applied"] = True
            _clear_zoom_ephemeral(ax_e2)
            _zoom_eps2_state["start"] = None
            preview_fig_holder["canvas"].draw_idle()

        fig = preview_fig_holder["fig"]
        _zoom_eps2_state["cid_press"] = fig.canvas.mpl_connect(
            "button_press_event", _on_press,
        )
        _zoom_eps2_state["cid_release"] = fig.canvas.mpl_connect(
            "button_release_event", _on_release,
        )
        _zoom_eps2_state["cid_motion"] = fig.canvas.mpl_connect(
            "motion_notify_event", _on_motion,
        )

    def _clear_zoom_ephemeral(ax_e2):
        """Remove the drag-preview rectangle if present."""
        rect = _zoom_eps2_state.get("rect")
        if rect is not None:
            try:
                rect.remove()
            except Exception:
                pass
            _zoom_eps2_state["rect"] = None

    def _toggle_eps2_zoom():
        """Enable / disable rubber-band zoom on the eps2 subplot."""
        ax_e2 = _find_eps2_axes()
        if ax_e2 is None:
            return
        _zoom_eps2_state["active"] = not _zoom_eps2_state["active"]
        if _zoom_eps2_state["active"]:
            _connect_eps2_zoom(ax_e2)
            _zoom_eps2_status_var.set(
                "ε2 zoom: ON -- click and drag on the top plot to zoom",
            )
        else:
            _zoom_eps2_status_var.set("")
            _clear_zoom_ephemeral(ax_e2)

    def _reset_eps2():
        ax_e2 = _find_eps2_axes()
        if ax_e2 is None:
            return
        try:
            ax_e2.autoscale(axis="both")
            ax_e2.relim()
            ax_e2.autoscale_view()
            # Reset eps1 / residual to the same (full) x-range so the
            # vertical layout looks aligned again. We deliberately do
            # NOT sharex so eps2 can be zoomed independently; alignment
            # is now an explicit step the user can trigger.
            for other in preview_fig_holder["fig"].axes:
                if other is not ax_e2:
                    other.set_xlim(ax_e2.get_xlim())
            _zoom_eps2_state["applied"] = False
            preview_fig_holder["canvas"].draw_idle()
        except Exception as e:
            tab.log(f"  reset error: {e}")

    def _find_eps2_axes():
        """Return the axes whose ylabel is 'ε2' (top subplot)."""
        for ax in preview_fig_holder["fig"].axes:
            if ax.get_ylabel() == "ε2":
                return ax
        return None

    ttk.Button(
        eps2_btn_row, text="Box zoom ε2", command=_toggle_eps2_zoom,
    ).pack(side="left", padx=2)
    ttk.Button(
        eps2_btn_row, text="Reset ε2 zoom", command=_reset_eps2,
    ).pack(side="left", padx=2)
    ttk.Label(eps2_btn_row, text="Y:").pack(side="left", padx=(12, 2))
    ttk.Radiobutton(
        eps2_btn_row, text="linear", variable=eps2_yscale_var,
        value="linear", command=lambda: _redraw_preview_local(),
    ).pack(side="left", padx=2)
    ttk.Radiobutton(
        eps2_btn_row, text="log", variable=eps2_yscale_var,
        value="log", command=lambda: _redraw_preview_local(),
    ).pack(side="left", padx=2)
    ttk.Label(
        eps2_btn_row, textvariable=_zoom_eps2_status_var,
        foreground="#0066cc",
    ).pack(side="left", padx=8)

    # Connect zoom events to whatever eps2 axes the initial redraw creates.
    _connect_eps2_zoom(_find_eps2_axes())

    # Result box (right pane top) -- multi-line, scrollable
    res_frame = ttk.LabelFrame(right_pane, text="Fit result", padding=4)
    res_frame.pack(fill="both", expand=True, padx=4, pady=(4, 4))
    res_text = scrolledtext.ScrolledText(
        res_frame, height=8, font=("Consolas", 9), wrap="none",
    )
    res_text.pack(fill="both", expand=True)
    res_text.insert(tk.END, "Result: (click Fit)")

    def do_fit():
        try:
            import traceback as _tb

            models = _read_models_from_rows_local()
            if not models:
                messagebox.showwarning("Empty", "Add at least one oscillator", parent=win)
                return
            target = target_var.get()
            result = _fit_eps_with_target(
                tab, wl, eps1_data, eps2_data, models,
                target=target, combination_mode=combination_mode_var.get(),
            )
            lines_out = [
                f"Fit (target={result.get('target', target)}): {result['n_vary']} vary, "
                f"chi2_red={result['chi2_red']:.4e}, nfev={result['nfev']}, "
                f"status={result['status']}",
            ]
            for pr in result["params"]:
                err_s = f"+/- {pr['err']:.3g}" if pr["err"] is not None else "(fixed)"
                lines_out.append(f"  {pr['name']:<14s} = {pr['value']:.6g}  {err_s}")
            res_text.configure(state="normal")
            res_text.delete("1.0", tk.END)
            res_text.insert(tk.END, "\n".join(lines_out))
            res_text.configure(state="disabled")
            tab.last_eps_fit = result
            tab.log(f"  eps analytic fit (target={target}): chi2_red={result['chi2_red']:.4e}")

            # Update rows with fitted values (suppress trace redraws)
            _syncing_local[0] = True
            for pr in result["params"]:
                name = pr["name"]
                if "_" not in name:
                    continue
                model_name, pname = name.split("_", 1)
                for o in osc_rows:
                    if o["name"] == model_name and pname in o["param_states"]:
                        val_var, vary_var, _bnd = o["param_states"][pname]
                        val_var.set(f"{pr['value']:.6g}")
                        if pr["err"] is not None:
                            vary_var.set(True)
                        break
            _syncing_local[0] = False

            # Compute fit totals for preview
            fit_total_eps1 = np.zeros_like(energies)
            fit_total_eps2 = np.zeros_like(energies)
            cm = combination_mode_var.get()
            if cm == "n_complex":
                wl_nm = 1240.0 / np.asarray(energies, dtype=float)
                n_total = np.zeros_like(energies)
                k_total = np.zeros_like(energies)
                from se_ellipsometry.optics.se_epsilon import _normalize_kind

                for mi, m in enumerate(result["models"]):
                    kind = _normalize_kind(type(m).__name__)
                    m_params = {}
                    for pr in result["params"]:
                        if pr["model_idx"] == mi:
                            pname = pr["name"].split("_", 1)[1]
                            m_params[pname] = pr["value"]
                    if m_params:
                        _m = _build_refellips_model(kind, m_params)
                        _n_ik = np.asarray(_m.complex(wl_nm), dtype=np.complex128)
                        n_total += _n_ik.real
                        k_total += _n_ik.imag
                _combined = (n_total + 1j * k_total) ** 2
                fit_total_eps1 = _combined.real
                fit_total_eps2 = _combined.imag
            else:  # 'eps'
                from se_ellipsometry.optics.se_epsilon import _normalize_kind

                for mi, m in enumerate(result["models"]):
                    kind = _normalize_kind(type(m).__name__)
                    m_params = {}
                    for pr in result["params"]:
                        if pr["model_idx"] == mi:
                            pname = pr["name"].split("_", 1)[1]
                            m_params[pname] = pr["value"]
                    if m_params:
                        e1 = eps1_formula(kind, m_params, energies)
                        _, e2 = eps2_formula(kind, m_params, energies)
                        fit_total_eps1 += e1
                        fit_total_eps2 += e2
            _redraw_preview_local(
                fit_total_eps1=fit_total_eps1,
                fit_total_eps2=fit_total_eps2,
                result=result,
            )
        except Exception as e:
            messagebox.showerror("Fit error", str(e), parent=win)
            _tb.print_exc()

    def apply_to_substrate():
        if getattr(tab, "last_eps_fit", None) is None:
            messagebox.showwarning("No fit", "Click Fit first", parent=win)
            return
        from refnx.analysis import Parameter as P

        from se_ellipsometry.core.layer import DispersionModel

        result = tab.last_eps_fit
        new_dm_list = []
        for mi in range(len(result["models"])):
            ps_for_mi = [pr for pr in result["params"] if pr["model_idx"] == mi]
            kind = osc_rows[mi]["kind"]
            new_param_dict = {}
            for pr in ps_for_mi:
                pname = pr["name"].split("_", 1)[1]
                bounds = pr["bounds"]
                new_param_dict[pname] = P(pr["value"], name=pname, bounds=bounds)
                # Carry the vary property from the fit: a parameter that
                # was held fixed during the fit (err is None) stays fixed;
                # a varied one (err computed) stays vary=True so the
                # layered fit can refine it further.
                new_param_dict[pname].vary = pr.get("err") is not None
            dm = DispersionModel(kind)
            dm.param_dict = new_param_dict
            new_dm_list.append(dm)
        # Replace substrate dispersion models (layers[0] = substrate)
        tab.layers[0].dispersion_models = new_dm_list
        try:
            tab._render_layer_widgets()
            tab._refresh_diagram()
        except Exception as e:
            tab.log(f"  ! _render_layer_widgets failed: {e}")
        tab.log(f"  applied {len(new_dm_list)} oscillators to substrate")
        messagebox.showinfo(
            "Applied",
            f"Substrate dispersion set to {len(new_dm_list)} oscillator(s).\n"
            "Layered fitter can now refine these as initial guesses.",
            parent=win,
        )

    def clear_all_oscillators():
        """Remove every oscillator row in the fit dialog (one-click reset)."""
        for o in list(osc_rows):
            o["widgets"]["card"].destroy()
            osc_rows.remove(o)
        _redraw_preview_local()
        tab.log("  cleared all oscillators")

    btns = ttk.Frame(right_pane)
    btns.pack(fill="x", padx=4, pady=(0, 6))
    ttk.Button(btns, text="Fit", command=do_fit).pack(side="left", padx=4)
    ttk.Button(btns, text="Apply to substrate (initial guess)", command=apply_to_substrate).pack(
        side="left", padx=4,
    )
    ttk.Button(btns, text="Clear all", command=clear_all_oscillators).pack(
        side="left", padx=4,
    )

    def _do_export_nk_local() -> None:
        """Export the CURRENT fit model output as a standard nk file.

        Uses the same format as the Tools-section substrate nk export:
            # Material: <name>
            # Source: se-ellipsometry eps-fit (pre-Apply)
            # Generated: <ISO timestamp>
            # Wavelength unit: nm
            wavelength_nm,n,k[,eps1,eps2]

        Two reasons for moving away from the legacy `wavelength_nm,
        omega_eV, eps1, eps2, n, k` layout:
          1. Standard nk files are 3-column (industry convention --
             refractiveindex.info, Woollam, Horiba, CompleteEASE).
          2. omega_eV is trivially derivable from wavelength_nm; n and
             k are the primary quantities users want from a fit.

        The fit values are taken from the dialog's current oscillator
        rows (which may or may not yet be Applied to substrate), not
        from `tab.layers[0].dispersion_models` directly. That's why we
        build a temporary Layer from `osc_rows` and route through
        `shared_widgets.export_substrate_nk` -- single source of truth
        for the format.

        Set `include_eps=True` to also export eps1, eps2 columns.
        """
        try:
            models = _read_models_from_rows_local()
            if not models:
                messagebox.showinfo(
                    "No oscillators", "Add at least one oscillator first.",
                    parent=win,
                )
                return
            # Material name from the first oscillator (e.g. "Lorentz1"
            # -> "Lorentz"); the user can rename before save if they
            # want something more descriptive.
            material_name = (
                f"{models[0]['kind']}-fit"
                if models
                else None
            )
            path = filedialog.asksaveasfilename(
                parent=win,
                title="Export fit nk (.nk)",
                defaultextension=".nk",
                initialfile="eps_fit.nk",
                filetypes=[("nk files", "*.nk"), ("CSV files", "*.csv"),
                           ("All files", "*.*")],
            )
            if not path:
                return
            # Build a temporary Layer from the dialog's current
            # oscillator state and route through the shared writer so
            # the format stays in lockstep with the Tools export.
            from se_ellipsometry.core.layer import DispersionModel, layer_substrate
            from se_ellipsometry.gui.shared_widgets import export_substrate_nk

            tmp_layer = layer_substrate(name="eps_fit_tmp")
            dms = []
            for m in models:
                dm = DispersionModel(m["kind"])
                for pname, pdict in m["params"].items():
                    if pname in dm.param_dict:
                        dm.param_dict[pname].value = float(pdict["value"])
                        if "bounds" in pdict:
                            b = pdict["bounds"]
                            if hasattr(b, "lb") and hasattr(b, "ub"):
                                dm.param_dict[pname].bounds = (
                                    float(b.lb), float(b.ub),
                                )
                            else:
                                dm.param_dict[pname].bounds = (
                                    float(b[0]), float(b[1]),
                                )
                dms.append(dm)
            tmp_layer.dispersion_models = dms
            n_rows = export_substrate_nk(
                tmp_layer, wl, path,
                material_name=material_name,
            )
            tab.log(
                f"  ✓ eps-fit nk -> {path} ({n_rows} rows, {len(dms)} "
                f"oscillator(s))"
            )
            messagebox.showinfo(
                "Export complete",
                f"Wrote {n_rows} rows to:\n{path}\n\n"
                "Format: standard nk (# header + wavelength_nm,n,k).\n"
                "Tip: Apply to substrate first to export the layered-"
                "fit-refined values.",
                parent=win,
            )
        except Exception as e:
            messagebox.showerror("Export failed", str(e), parent=win)
            tab.log(f"  ✗ eps-fit nk export failed: {e}")

    ttk.Button(btns, text="Export nk (.nk)", command=_do_export_nk_local).pack(
        side="left", padx=4,
    )
    ttk.Button(btns, text="Close", command=win.destroy).pack(side="right", padx=4)
    # Keep a ref so tests can poke the dialog
    win._res_text = res_text
    win._osc_rows = osc_rows

    # Start with one Lorentz oscillator
    add_oscillator_local("Lorentz")


# ---------------------------------------------------------------------------
# B-spline inversion (bare substrate)
# ---------------------------------------------------------------------------

def show_bspline_dialog(tab) -> None:
    """Fit ε(ω) from bare-substrate (Ψ, Δ) using decoupled B-splines.

    v0.2.1 GUI integration. Mirrors the CLI flag set:
        --n-knots --degree --kk-weight --max-nfev --eps-inf
        --no-seed --verbose

    After a successful fit:
        - 4-panel matplotlib plot: ε1(ω), ε2(ω), Δψ residuals, Δδ residuals
        - Results panel: RMSE ψ/Δ, χ²_red, nfev, success, K-K residual
        - Export CSV (wavelength_nm, omega_eV, eps1, eps2)
        - Export JSON (full BSplineFitResult + knobs)
        - "Fit parametric to inverted ε" → pre-populates tab.last_inversion
          so the existing show_fit_epsilon_dialog picks up the bspline ε
          (smoother than analytical point-by-point inversion; can be K-K-
          regularized if --kk-weight > 0).

    Scope: bare substrate (single interface). For a film on a known
    substrate, use the layered Fit tab workflow instead.
    """
    if not tab._require_data():
        return

    from se_ellipsometry.optics.se_bspline import (
        energy_eV_to_wavelength_nm,
        fit_bspline_epsilon,
        wavelength_nm_to_energy_eV,
    )

    # Pre-compute energies for display + plot axes
    wl_nm = np.asarray(tab.wavelengths, dtype=float)
    omega_eV = wavelength_nm_to_energy_eV(wl_nm)
    n_pts = len(wl_nm)
    wl_min, wl_max = float(wl_nm.min()), float(wl_nm.max())

    win = tk.Toplevel(tab.frame)
    win.title("B-spline inversion (bare substrate)")
    win.geometry("1100x820")
    # Open maximized (matches show_fit_epsilon_dialog convention).
    try:
        win.state("zoomed")
    except tk.TclError:
        try:
            win.wm_attributes("-zoomed", True)
        except tk.TclError:
            pass

    info = ttk.Label(
        win,
        text=(
            "Fit ε(ω) = ε1(ω) + i·ε2(ω) as two decoupled cubic B-splines "
            "to bare-substrate (Ψ, Δ).  Smoother than point-by-point "
            "analytical inversion; optional K-K regularization.  After "
            "Fit you can export CSV/JSON or hand off to a parametric "
            "Lorentz/TaucLorentz fit.\n"
            f"Scope: BARE SUBSTRATE only. Film data → use the layered Fit "
            f"workflow instead.\n"
            f"Data: {n_pts} points in λ∈[{wl_min:.1f}, {wl_max:.1f}] nm."
        ),
        foreground="gray", justify=tk.LEFT, wraplength=1060,
    )
    info.pack(fill="x", padx=8, pady=4)

    # ----- Parameters frame -----
    params_frame = ttk.LabelFrame(win, text="Parameters", padding=5)
    params_frame.pack(fill="x", padx=8, pady=4)

    n_knots_var = tk.IntVar(value=10)
    degree_var = tk.IntVar(value=3)
    kk_weight_var = tk.DoubleVar(value=0.0)
    max_nfev_var = tk.IntVar(value=500)
    eps_inf_var = tk.DoubleVar(value=1.0)
    seed_var = tk.BooleanVar(value=True)
    verbose_var = tk.BooleanVar(value=False)

    def _add_param(row, label, widget, hint=""):
        ttk.Label(params_frame, text=label).grid(
            row=row, column=0, sticky="w", padx=(4, 2), pady=2,
        )
        widget.grid(row=row, column=1, sticky="ew", padx=2, pady=2)
        if hint:
            ttk.Label(params_frame, text=hint, foreground="gray").grid(
                row=row, column=2, sticky="w", padx=2, pady=2,
            )

    params_frame.columnconfigure(1, weight=1)
    _add_param(0, "N internal knots:", ttk.Spinbox(
        params_frame, from_=2, to=40, textvariable=n_knots_var, width=6,
    ), "(default 10)")
    _add_param(1, "Spline degree:", ttk.Spinbox(
        params_frame, from_=1, to=5, textvariable=degree_var, width=6,
    ), "(default 3 = cubic)")
    _add_param(2, "K-K weight:", ttk.Entry(
        params_frame, textvariable=kk_weight_var, width=8,
    ), "(0 = off; 0.1–1.0 regularizes)")
    _add_param(3, "Max nfev:", ttk.Spinbox(
        params_frame, from_=10, to=10000, increment=50,
        textvariable=max_nfev_var, width=8,
    ), "(default 500)")
    _add_param(4, "ε∞:", ttk.Entry(
        params_frame, textvariable=eps_inf_var, width=8,
    ), "(high-freq limit, default 1.0)")
    ttk.Checkbutton(
        params_frame, text="Seed from analytical inversion",
        variable=seed_var,
    ).grid(row=5, column=1, sticky="w", padx=2, pady=2)
    ttk.Checkbutton(
        params_frame, text="Verbose optimizer output",
        variable=verbose_var,
    ).grid(row=6, column=1, sticky="w", padx=2, pady=2)

    # ----- Run button + status -----
    run_frame = ttk.Frame(win)
    run_frame.pack(fill="x", padx=8, pady=2)
    run_btn = ttk.Button(run_frame, text="Run B-spline fit")
    run_btn.pack(side="left", padx=4)
    status_var = tk.StringVar(value="Ready.")
    ttk.Label(run_frame, textvariable=status_var, foreground="gray").pack(
        side="left", padx=8,
    )

    # ----- Results text -----
    results_frame = ttk.LabelFrame(win, text="Results", padding=4)
    results_frame.pack(fill="x", padx=8, pady=4)
    results_text = scrolledtext.ScrolledText(
        results_frame, height=7, width=110, font=("Courier", 9),
    )
    results_text.pack(fill="x", padx=2, pady=2)

    # ----- 4-panel plot -----
    plot_frame = ttk.LabelFrame(win, text="Fit", padding=4)
    plot_frame.pack(fill="both", expand=True, padx=8, pady=4)
    fig = Figure(figsize=(10, 5.5), dpi=100)
    axes = [
        fig.add_subplot(221),  # eps1
        fig.add_subplot(222),  # eps2
        fig.add_subplot(223),  # psi residual
        fig.add_subplot(224),  # delta residual
    ]
    for ax, title in zip(
        axes,
        ["ε₁(ω): data + fit", "ε₂(ω): data + fit",
         "Ψ residual (deg)", "Δ residual (deg)"],
    ):
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    canvas, toolbar = embed_matplotlib(plot_frame, fig)

    # ----- Action row -----
    actions_frame = ttk.Frame(win)
    actions_frame.pack(fill="x", padx=8, pady=4)
    export_csv_btn = ttk.Button(
        actions_frame, text="📁 Export CSV", state="disabled",
    )
    export_csv_btn.pack(side="left", padx=4)
    export_json_btn = ttk.Button(
        actions_frame, text="📁 Export JSON", state="disabled",
    )
    export_json_btn.pack(side="left", padx=4)
    handoff_btn = ttk.Button(
        actions_frame,
        text="🔁 Fit parametric to inverted ε",
        state="disabled",
    )
    handoff_btn.pack(side="left", padx=12)
    ttk.Label(
        actions_frame,
        text=(
            "(CSV: wavelength_nm, omega_eV, ε1, ε2  |  "
            "JSON: full BSplineFitResult + knobs)"
        ),
        foreground="gray",
    ).pack(side="left", padx=8)

    # State container that closures can mutate
    state = {"result": None}

    def _write_results(result) -> None:
        results_text.delete("1.0", tk.END)
        if result is None:
            return
        lines = [
            f"nfev:           {result.nfev}",
            f"success:        {result.success}",
            f"RMSE Ψ:         {result.rmse_psi:.4e} deg",
            f"RMSE Δ:         {result.rmse_delta:.4e} deg",
            f"χ²_red:         {result.chi2_red:.4e}",
            f"n_data:         {result.n_data}",
            f"n_vary:         {result.n_vary}",
            f"n_coeffs:       {result.spline.n_coeffs}",
            f"knots (int.):   {result.spline.n_internal_knots}",
            f"degree:         {result.spline.degree}",
            f"ε∞:             {result.spline.eps_inf}",
        ]
        if float(kk_weight_var.get()) > 0:
            lines.append(f"K-K residual:   {result.kk_residual:.4e}")
        lines.append(f"optimizer:      {result.message}")
        results_text.insert("1.0", "\n".join(lines))

    def _redraw_plot(result) -> None:
        for ax in axes:
            ax.clear()
            ax.grid(True, alpha=0.3)

        # Use the SORTED inputs cached by _do_run so the analytical
        # inversion and residuals are aligned with the fit grid
        # (result.omega_eV is always ascending). Falls back to the
        # original (unsorted) tab data when state has not been
        # populated yet (e.g., if a future caller invokes _redraw_plot
        # before _do_run completes) -- the fit result itself is unaffected.
        omega_plot = state.get(
            "omega_sorted",
            np.asarray(omega_eV, dtype=float),
        )
        psi_plot = state.get(
            "psi_sorted",
            np.asarray(tab.psi_meas, dtype=float),
        )
        delta_plot = state.get(
            "delta_sorted",
            np.asarray(tab.delta_meas, dtype=float),
        )
        aoi_plot = state.get(
            "aoi_sorted",
            (tab.aois if tab.aois is not None
             else np.full(n_pts, float(tab.aoi))),
        )
        wl_plot = state.get("wl_sorted", np.asarray(wl_nm, dtype=float))

        # Analytical inversion for the "data" curves -- same grid as the fit
        try:
            from se_ellipsometry.optics.se_inversion import (
                detect_delta_convention, invert_dataframe,
            )
            sign = detect_delta_convention(
                psi_plot,
                delta_plot,
                n_ambient=1.0,
            )
            delta_use = sign["suggested_delta"]
            df_inv = invert_dataframe(
                psi_plot,
                delta_use,
                aoi_plot, n_ambient=1.0, wavelength_nm=wl_plot,
            )
            eps1_inv = df_inv["eps1"].to_numpy()
            eps2_inv = df_inv["eps2"].to_numpy()
            inv_ok = True
        except Exception as e:
            tab.log(f"  ! analytical inversion for plot failed: {e}")
            eps1_inv = eps2_inv = None
            inv_ok = False

        # ε1 panel
        ax = axes[0]
        if inv_ok:
            ax.plot(omega_plot, eps1_inv, "o", ms=3, color="C0", alpha=0.5,
                    label="analytic inversion")
        ax.plot(result.omega_eV, result.eps1_fit, "-", color="C0", lw=1.5,
                label="bspline fit")
        ax.set_xlabel("ω (eV)")
        ax.set_ylabel("ε₁")
        ax.set_title("ε₁(ω): data + fit")
        ax.legend(fontsize=8)

        # ε2 panel
        ax = axes[1]
        if inv_ok:
            ax.plot(omega_plot, np.maximum(eps2_inv, 1e-6), "o", ms=3,
                    color="C1", alpha=0.5, label="analytic inversion")
        ax.plot(result.omega_eV, result.eps2_fit, "-", color="C1", lw=1.5,
                label="bspline fit")
        ax.set_yscale("log")
        ax.set_xlabel("ω (eV)")
        ax.set_ylabel("ε₂")
        ax.set_title("ε₂(ω): data + fit")
        ax.legend(fontsize=8)

        # Ψ residual
        ax = axes[2]
        psi_res = psi_plot - np.asarray(result.psi_fit, dtype=float)
        ax.axhline(0, color="k", lw=0.5)
        ax.plot(result.omega_eV, psi_res, "o-", ms=3, color="C2")
        ax.set_xlabel("ω (eV)")
        ax.set_ylabel("Ψ_meas − Ψ_fit (deg)")
        ax.set_title(f"Ψ residual (RMSE={result.rmse_psi:.3e}°)")

        # Δ residual
        ax = axes[3]
        delta_res = delta_plot - np.asarray(result.delta_fit, dtype=float)
        ax.axhline(0, color="k", lw=0.5)
        ax.plot(result.omega_eV, delta_res, "o-", ms=3, color="C3")
        ax.set_xlabel("ω (eV)")
        ax.set_ylabel("Δ_meas − Δ_fit (deg)")
        ax.set_title(f"Δ residual (RMSE={result.rmse_delta:.3e}°)")

        fig.tight_layout()
        canvas.draw_idle()

    def _set_actions_enabled(enabled: bool) -> None:
        st = "normal" if enabled else "disabled"
        export_csv_btn.config(state=st)
        export_json_btn.config(state=st)
        handoff_btn.config(state=st)

    def _do_run() -> None:
        # Validation
        try:
            n_k = int(n_knots_var.get())
            deg = int(degree_var.get())
            kkw = float(kk_weight_var.get())
            mnf = int(max_nfev_var.get())
            einf = float(eps_inf_var.get())
        except (ValueError, tk.TclError) as e:
            messagebox.showerror("Bad input", f"Could not parse parameter: {e}")
            return
        if n_k < 0 or deg < 1 or mnf < 1:
            messagebox.showerror(
                "Bad input",
                "Need 0 ≤ n_knots, 1 ≤ degree, 1 ≤ max_nfev.",
            )
            return

        run_btn.config(state="disabled")
        _set_actions_enabled(False)
        status_var.set(f"Fitting (≤ {mnf} nfev)…")
        win.update_idletasks()
        # Real SE data files are typically sorted by ASCENDING wavelength,
        # which makes omega_eV = 1240 / wl DESCENDING. fit_bspline_epsilon
        # auto-sorts and reports curves on the ascending omega grid; the
        # GUI just needs to remember the permutation so the analytical-
        # inversion overlay and residuals are computed on the same grid
        # as the fit (otherwise points/curves would be misaligned with
        # the plot x-axis).
        sort_idx = np.argsort(omega_eV, kind="mergesort")
        omega_sorted = np.asarray(omega_eV, dtype=float)[sort_idx]
        wl_sorted = np.asarray(wl_nm, dtype=float)[sort_idx]
        psi_sorted = np.asarray(tab.psi_meas, dtype=float)[sort_idx]
        delta_sorted = np.asarray(tab.delta_meas, dtype=float)[sort_idx]
        if tab.aois is not None:
            aoi_sorted = np.asarray(tab.aois, dtype=float)[sort_idx]
        else:
            aoi_sorted = np.full(n_pts, float(tab.aoi))
        try:
            result = fit_bspline_epsilon(
                psi_sorted,
                delta_sorted,
                aoi_sorted,
                omega_sorted,
                n_internal_knots=n_k,
                degree=deg,
                eps_inf=einf,
                kk_weight=kkw,
                max_nfev=mnf,
                seed_from_inversion=bool(seed_var.get()),
                verbose=bool(verbose_var.get()),
            )
        except Exception as e:
            status_var.set(f"Failed: {e}")
            tab.log(f"  ✗ B-spline inversion failed: {e}")
            messagebox.showerror("B-spline fit failed", str(e))
            run_btn.config(state="normal")
            return

        # Cache the sorted grid + permutation so _redraw_plot can:
        #   (a) use result.omega_eV (always ascending) as the x-axis,
        #   (b) compute the analytical inversion on the SORTED input
        #       arrays so eps_inv aligns with result.eps*_fit,
        #   (c) compute per-point residuals using the SORTED psi/delta.
        state["result"] = result
        state["sort_idx"] = sort_idx
        state["omega_sorted"] = omega_sorted
        state["wl_sorted"] = wl_sorted
        state["psi_sorted"] = psi_sorted
        state["delta_sorted"] = delta_sorted
        state["aoi_sorted"] = aoi_sorted

        # Cache for downstream workflows (handoff to eps-fit).
        # The eps-fit dialog expects eps1/eps2 on the SAME grid as
        # `wavelength_nm` — typically the user's original (ascending)
        # wavelength order — so map result.eps*_fit back to the
        # original order via the inverse permutation. (Without this,
        # the handoff's eps1/eps2 would be in ascending-energy order,
        # which is upside down relative to tab.wavelengths.)
        inv_idx = np.argsort(sort_idx, kind="mergesort")
        tab.last_bspline = {
            "wavelength_nm": wl_nm.copy(),
            "omega_eV": omega_eV.copy(),
            "eps1": np.asarray(result.eps1_fit, dtype=float)[inv_idx].copy(),
            "eps2": np.asarray(result.eps2_fit, dtype=float)[inv_idx].copy(),
            "rmse_psi": float(result.rmse_psi),
            "rmse_delta": float(result.rmse_delta),
            "chi2_red": float(result.chi2_red),
            "nfev": int(result.nfev),
            "success": bool(result.success),
            "kk_residual": float(result.kk_residual),
            "n_internal_knots": n_k,
            "degree": deg,
            "eps_inf": einf,
            "kk_weight": kkw,
            "result": result,  # full BSplineFitResult for JSON export
        }
        status_var.set(
            f"Done. RMSE Ψ={result.rmse_psi:.3e}° "
            f"Δ={result.rmse_delta:.3e}°  χ²_red={result.chi2_red:.3e}  "
            f"nfev={result.nfev}"
        )
        tab.log(
            f"  ✓ B-spline inversion: n_knots={n_k} degree={deg} "
            f"kk_weight={kkw} → RMSE Ψ={result.rmse_psi:.3e}° "
            f"Δ={result.rmse_delta:.3e}° χ²_red={result.chi2_red:.3e} "
            f"nfev={result.nfev} success={result.success}"
        )
        _write_results(result)
        _redraw_plot(result)
        _set_actions_enabled(True)
        run_btn.config(state="normal")

    def _do_export_csv() -> None:
        result = state["result"]
        if result is None:
            return
        path = pick_save_path(win, default_name="bspline_eps.csv")
        if not path:
            return
        try:
            import csv as csv_mod
            # Export in the user's ORIGINAL (input) wavelength order so the
            # CSV column ordering matches what they loaded. Internally the
            # fit was done on ascending omega (result.omega_eV), so we
            # inverse-permute the eps arrays back to the original order.
            inv_idx = np.argsort(state["sort_idx"]) if "sort_idx" in state \
                else np.arange(len(result.omega_eV))
            with open(path, "w", newline="") as f:
                w = csv_mod.writer(f)
                w.writerow(["wavelength_nm", "omega_eV", "eps1", "eps2"])
                for i in range(len(wl_nm)):
                    w.writerow([
                        float(wl_nm[i]),
                        float(omega_eV[i]),
                        float(result.eps1_fit[inv_idx][i]),
                        float(result.eps2_fit[inv_idx][i]),
                    ])
        except Exception as e:
            messagebox.showerror("Export failed", str(e))
            return
        tab.log(f"  ✓ B-spline ε(ω) → CSV: {path}")
        status_var.set(f"Saved {path}")

    def _do_export_json() -> None:
        result = state["result"]
        if result is None:
            return
        path = filedialog.asksaveasfilename(
            parent=win, title="Save B-spline result as JSON",
            defaultextension=".json", initialfile="bspline_result.json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            import json as json_mod
            # Export arrays on the user's ORIGINAL input order (wavelength
            # ascending). Internally the fit ran on ascending omega; we
            # inverse-permute each result array so it matches wl_nm /
            # omega_eV / tab.*_meas in their natural order.
            inv_idx = np.argsort(state["sort_idx"]) if "sort_idx" in state \
                else np.arange(len(result.omega_eV))
            omega_out = np.asarray(omega_eV, dtype=float)
            eps1_out = np.asarray(result.eps1_fit, dtype=float)[inv_idx]
            eps2_out = np.asarray(result.eps2_fit, dtype=float)[inv_idx]
            psi_out = np.asarray(result.psi_fit, dtype=float)[inv_idx]
            delta_out = np.asarray(result.delta_fit, dtype=float)[inv_idx]
            out = {
                "omega_eV": omega_out.tolist(),
                "eps1_fit": eps1_out.tolist(),
                "eps2_fit": eps2_out.tolist(),
                "psi_fit": psi_out.tolist(),
                "delta_fit": delta_out.tolist(),
                "rmse_psi": float(result.rmse_psi),
                "rmse_delta": float(result.rmse_delta),
                "chi2_red": float(result.chi2_red),
                "n_data": int(result.n_data),
                "n_vary": int(result.n_vary),
                "nfev": int(result.nfev),
                "success": bool(result.success),
                "message": str(result.message),
                "kk_residual": float(result.kk_residual),
                "n_internal_knots": int(n_knots_var.get()),
                "degree": int(degree_var.get()),
                "eps_inf": float(eps_inf_var.get()),
                "kk_weight": float(kk_weight_var.get()),
            }
            with open(path, "w") as f:
                json_mod.dump(out, f, indent=2)
        except Exception as e:
            messagebox.showerror("Export failed", str(e))
            return
        tab.log(f"  ✓ B-spline result → JSON: {path}")
        status_var.set(f"Saved {path}")

    def _do_handoff() -> None:
        bs = getattr(tab, "last_bspline", None)
        if bs is None:
            return
        # Pre-populate last_inversion in the format show_fit_epsilon_dialog
        # already understands (eps1/eps2 on the wavelength grid). The
        # `sign_corrected=False` here means "no sign correction" because
        # the bspline already absorbed the Delta convention internally.
        tab.last_inversion = {
            "wavelength_nm": bs["wavelength_nm"],
            "eps1": bs["eps1"],
            "eps2": bs["eps2"],
            "sign_corrected": False,
            "sign_check": {
                "sign_correct": True,
                "k_negative_fraction": 0.0,
            },
            "source": "bspline",  # marker for traceability
        }
        tab.log(
            f"  → handing off bspline ε(ω) (RMSE Ψ={bs['rmse_psi']:.3e}°) "
            f"to parametric fit dialog"
        )
        show_fit_epsilon_dialog(tab)

    run_btn.config(command=_do_run)
    export_csv_btn.config(command=_do_export_csv)
    export_json_btn.config(command=_do_export_json)
    handoff_btn.config(command=_do_handoff)


# ---------------------------------------------------------------------------
# Show ε(ω) spectrum (model)
# ---------------------------------------------------------------------------

def show_epsilon_spectrum(tab) -> None:
    """(v0.6 legacy) Compute ε1(ω), ε2(ω) from current model layers and plot.

    Also shows overall stack ε (thickness-weighted). 3 tabs:
    Summary (4-subplot) / eps1 focus / n,k focus. Export CSV.
    """
    mid_layers = [ly for ly in tab.layers if not ly.is_substrate and not ly.is_ambient]
    if not mid_layers:
        messagebox.showwarning("No layer", "请先 + Add layer 加中间层")
        return

    if tab.wavelengths is not None and len(tab.wavelengths) > 0:
        wl_min, wl_max = float(np.min(tab.wavelengths)), float(np.max(tab.wavelengths))
        wl_grid = np.linspace(wl_min, wl_max, 200)
    else:
        wl_grid = np.linspace(400.0, 800.0, 200)

    from se_ellipsometry.optics.se_epsilon import layer_epsilon, stack_overall_epsilon

    spectra = []  # (name, eps1, eps2, n, k)
    for layer in mid_layers:
        try:
            if layer.source == "model":
                eps1, eps2, n, k = layer_epsilon(layer, wl_grid)
                spectra.append((layer.name, eps1, eps2, n, k))
            else:
                tab.log(f"  ! skip {layer.name} (source={layer.source}, not model)")
        except Exception as e:
            tab.log(f"  ! layer {layer.name} epsilon failed: {e}")

    # Overall stack epsilon
    try:
        structure = tab.build_structure()
        stack_eps1, stack_eps2, n_avg, k_avg = stack_overall_epsilon(structure, wl_grid)
        spectra.append(("stack (avg)", stack_eps1, stack_eps2, n_avg, k_avg))
    except Exception as e:
        tab.log(f"  ! stack epsilon failed: {e}")

    if not spectra:
        messagebox.showerror("Error", "No model spectra to plot")
        return

    import pandas as pd

    out = {"wavelength_nm": wl_grid, "photon_energy_eV": 1240.0 / wl_grid}
    for name, _eps1, eps2, n, _k in spectra:
        out[f"{name}_n"] = n
        out[f"{name}_k"] = k
        out[f"{name}_eps1"] = eps1
        out[f"{name}_eps2"] = eps2
    df = pd.DataFrame(out)

    win = tk.Toplevel(tab.frame)
    win.title("ε(ω) spectrum")
    win.geometry("1000x700")

    info = ttk.Label(
        win,
        text=(
            f"Computed from current model (ε = (n+ik)² = ε1 + i·ε2).\n"
            f"{len(spectra)} spectrum/s shown.  Export CSV for full data."
        ),
        foreground="gray", justify=tk.LEFT, wraplength=960,
    )
    info.pack(fill="x", padx=8, pady=4)

    notebook = ttk.Notebook(win)
    notebook.pack(fill="both", expand=True, padx=8, pady=4)
    tab_summary = ttk.Frame(notebook)
    tab_eps1 = ttk.Frame(notebook)
    tab_nk = ttk.Frame(notebook)
    notebook.add(tab_summary, text="Summary (4-subplot)")
    notebook.add(tab_eps1, text="eps1 focus")
    notebook.add(tab_nk, text="n, k focus")

    colors = ["C0", "C1", "C2", "C3"]

    # Summary
    fig = Figure(figsize=(9, 6), dpi=100)
    ax_nk = fig.add_subplot(221)
    ax_e1 = fig.add_subplot(222)
    ax_e2 = fig.add_subplot(223)
    ax_full = fig.add_subplot(224)
    for (name, eps1, eps2, n, k), col in zip(spectra, colors, strict=False):
        ax_nk.plot(wl_grid, n, color=col, lw=1.4, label=f"{name} n")
        ax_nk.plot(wl_grid, k, color=col, lw=1.4, ls="--", label=f"{name} k")
        ax_e1.plot(wl_grid, eps1, color=col, lw=1.4, label=f"{name} ε1")
        ax_e2.plot(wl_grid, eps2, color=col, lw=1.4, label=f"{name} ε2")
        ax_full.plot(1240.0 / wl_grid, eps2, color=col, lw=1.4, label=f"{name}")
    ax_nk.set(xlabel="λ (nm)", ylabel="n, k")
    ax_nk.legend(fontsize=8)
    ax_nk.grid(alpha=0.3)
    ax_e1.set(xlabel="λ (nm)", ylabel="ε1")
    ax_e1.legend(fontsize=8)
    ax_e1.grid(alpha=0.3)
    ax_e2.set(xlabel="λ (nm)", ylabel="ε2")
    ax_e2.legend(fontsize=8)
    ax_e2.grid(alpha=0.3)
    ax_full.set(xlabel="E (eV)", ylabel="ε2 (full)")
    ax_full.legend(fontsize=8)
    ax_full.grid(alpha=0.3)
    fig.tight_layout()
    embed_matplotlib(tab_summary, fig)

    # eps1 focus
    fig_eps1 = Figure(figsize=(9, 5), dpi=100)
    ax_eps1_wl = fig_eps1.add_subplot(211)
    ax_eps1_E = fig_eps1.add_subplot(212)
    for (name, eps1, _eps2, _n, _k), col in zip(spectra, colors, strict=False):
        ax_eps1_wl.plot(wl_grid, eps1, color=col, lw=1.4, label=f"{name}")
        ax_eps1_E.plot(1240.0 / wl_grid, eps1, color=col, lw=1.4, label=f"{name}")
    ax_eps1_wl.set(xlabel="λ (nm)", ylabel="ε1 (real part of ε)")
    ax_eps1_wl.legend(fontsize=8)
    ax_eps1_wl.grid(alpha=0.3)
    ax_eps1_E.set(xlabel="E (eV)", ylabel="ε1")
    ax_eps1_E.legend(fontsize=8)
    ax_eps1_E.grid(alpha=0.3)
    fig_eps1.tight_layout()
    embed_matplotlib(tab_eps1, fig_eps1)

    # n,k focus
    fig_nk = Figure(figsize=(9, 5), dpi=100)
    ax_n = fig_nk.add_subplot(211)
    ax_k = fig_nk.add_subplot(212)
    for (name, _e1, _e2, n, k), col in zip(spectra, colors, strict=False):
        ax_n.plot(wl_grid, n, color=col, lw=1.4, label=f"{name} n")
        ax_k.plot(wl_grid, k, color=col, lw=1.4, ls="--", label=f"{name} k")
    ax_n.set(xlabel="λ (nm)", ylabel="n (real part of N)")
    ax_n.legend(fontsize=8)
    ax_n.grid(alpha=0.3)
    ax_k.set(xlabel="λ (nm)", ylabel="k (imag part of N)")
    ax_k.legend(fontsize=8)
    ax_k.grid(alpha=0.3)
    fig_nk.tight_layout()
    embed_matplotlib(tab_nk, fig_nk)

    def _export():
        path = pick_save_path(win, default_name="eps_spectrum.csv")
        if not path:
            return
        df.to_csv(path, index=False)
        tab.log(f"✓ exported ε spectrum -> {path}")
        messagebox.showinfo("Exported", f"Saved to {path}")

    btns = ttk.Frame(win)
    btns.pack(fill="x", padx=8, pady=4)
    ttk.Button(btns, text="Export CSV", command=_export).pack(side="left", padx=4)
    ttk.Button(btns, text="Close", command=win.destroy).pack(side="right", padx=4)

    for name, _eps1, eps2, n, _k in spectra:
        tab.log(
            f"  ε2[{name}] range: [{eps2.min():.3e}, {eps2.max():.3e}]   "
            f"n range: [{n.min():.3f}, {n.max():.3f}]"
        )


__all__ = [
    "show_bspline_dialog",
    "show_epsilon_spectrum",
    "show_fit_epsilon_dialog",
    "show_invert_dialog",
]
