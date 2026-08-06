
"""cli/__main__ �?`python -m se_ellipsometry` entry point.

Phase 0 stub.

Usage:
    python -m se_ellipsometry            # GUI
    python -m se_ellipsometry gen ...    # CLI generate (Phase 6)
    python -m se_ellipsometry fit ...    # CLI fit (Phase 6)
"""

from __future__ import annotations

import sys


def main() -> int:
    """Dispatch argv[1] to a subcommand. Empty �?GUI."""
    if len(sys.argv) < 2 or sys.argv[1] in ("gui", "--gui"):
        return _launch_gui()
    if sys.argv[1] == "gen":
        from .gen import gen_main
        return gen_main(sys.argv[2:])
    if sys.argv[1] == "fit":
        from .fit import fit_main
        return fit_main(sys.argv[2:])
    print(f"Unknown subcommand: {sys.argv[1]!r}", file=sys.stderr)
    print("Try: gui | gen | fit", file=sys.stderr)
    return 2


def _launch_gui() -> int:
    import tkinter as tk

    from se_ellipsometry.gui.app import App

    root = tk.Tk()
    App(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
