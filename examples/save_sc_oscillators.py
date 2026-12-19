"""Save Sc oscillator fit snapshot to CSV (iter 2/4 or iter 5).

Run from repo root:
    python examples/save_sc_oscillators.py            # default iter 2/4
    python examples/save_sc_oscillators.py --iter 5  # iter 5
"""
import argparse
import csv
from pathlib import Path

# Iter 2/4 best fit (1 Drude + 4 Lorentz) -- original snapshot
ITER24 = [
    (1, "Drude",   "wp",    2.5570, False, 0.1,   100.0),
    (1, "Drude",   "gamma", 0.3660, False, 0.001, 10.0),
    (1, "Drude",   "einf",  0.0,    False, 0.0,   20.0),
    (2, "Lorentz", "Am",    3.4200, False, 0.001, 200.0),
    (2, "Lorentz", "Br",    0.8000, False, 0.005, 10.0),
    (2, "Lorentz", "En",    1.3100, False, 0.05,  15.0),
    (2, "Lorentz", "Einf",  0.0,    False, 0.0,   20.0),
    (3, "Lorentz", "Am",    1.5800, False, 0.001, 200.0),
    (3, "Lorentz", "Br",    0.9500, False, 0.005, 10.0),
    (3, "Lorentz", "En",    3.7600, False, 0.05,  15.0),
    (3, "Lorentz", "Einf",  0.0,    False, 0.0,   20.0),
    (4, "Lorentz", "Am",    2.5500, False, 0.001, 200.0),
    (4, "Lorentz", "Br",    0.9200, False, 0.005, 10.0),
    (4, "Lorentz", "En",    1.8800, False, 0.05,  15.0),
    (4, "Lorentz", "Einf",  0.4700, False, 0.0,   20.0),
    (5, "Lorentz", "Am",    1.7400, False, 0.001, 200.0),
    (5, "Lorentz", "Br",    0.4700, False, 0.005, 10.0),
    (5, "Lorentz", "En",    5.3500, False, 0.05,  15.0),
    (5, "Lorentz", "Einf",  0.0,    False, 0.0,   20.0),
]

ITER5 = [
    (1, "Drude",   "wp",    2.7640, False, 0.1,   100.0),
    (1, "Drude",   "gamma", 0.4670, False, 0.001, 10.0),
    (1, "Drude",   "einf",  0.0,    False, 0.0,   20.0),
    (2, "Lorentz", "Am",    2.3800, True,  0.001, 200.0),  # En freed
    (2, "Lorentz", "Br",    0.6900, True,  0.005, 10.0),
    (2, "Lorentz", "En",    1.2900, True,  0.7,   2.0),    # vary True
    (2, "Lorentz", "Einf",  0.0,    False, 0.0,   20.0),
    (3, "Lorentz", "Am",    1.2400, True,  0.001, 200.0),
    (3, "Lorentz", "Br",    0.8800, True,  0.005, 10.0),
    (3, "Lorentz", "En",    3.7700, True,  0.05,  15.0),
    (3, "Lorentz", "Einf",  0.0,    False, 0.0,   20.0),
    (4, "Lorentz", "Am",    0.1200, True,  0.001, 200.0),  # L4a
    (4, "Lorentz", "Br",    0.4200, True,  0.05,  2.0),
    (4, "Lorentz", "En",    1.6400, True,  0.8,   1.9),
    (4, "Lorentz", "Einf",  0.0,    False, 0.0,   20.0),
    (5, "Lorentz", "Am",    1.8000, True,  0.001, 200.0),  # L4b (Einf vary)
    (5, "Lorentz", "Br",    0.9100, True,  0.05,  2.0),
    (5, "Lorentz", "En",    2.0300, True,  1.9,   3.0),
    (5, "Lorentz", "Einf",  0.4100, True,  0.0,   20.0),
    (6, "Lorentz", "Am",    2.3700, True,  0.001, 200.0),  # L5
    (6, "Lorentz", "Br",    0.5200, True,  0.005, 10.0),
    (6, "Lorentz", "En",    5.4300, True,  0.05,  15.0),
    (6, "Lorentz", "Einf",  0.0,    False, 0.0,   20.0),
]

# Iter 8 best fit (1 Drude + 5 Lorentz/TaucLorentz, L3 = TaucLorentz)
ITER8 = [
    (1, "Drude",       "wp",    2.6967, False, 0.1,   100.0),
    (1, "Drude",       "gamma", 0.4370, False, 0.001, 10.0),
    (1, "Drude",       "einf",  0.0,    False, 0.0,   20.0),
    (2, "Lorentz",     "Am",    2.6435, True,  0.001, 200.0),  # L2 (En freed)
    (2, "Lorentz",     "Br",    0.7390, True,  0.005, 10.0),
    (2, "Lorentz",     "En",    1.3013, True,  0.7,   2.0),    # vary True
    (2, "Lorentz",     "Einf",  0.0,    False, 0.0,   20.0),
    (3, "TaucLorentz", "Am",    4.3419, True,  0.001, 200.0),  # L3 = TL
    (3, "TaucLorentz", "C",     0.9347, True,  0.005, 10.0),
    (3, "TaucLorentz", "En",    3.6481, True,  0.05,  15.0),
    (3, "TaucLorentz", "Eg",    2.6126, True,  0.5,   4.0),
    (3, "TaucLorentz", "Einf",  0.0,    False, 0.0,   20.0),
    (4, "Lorentz",     "Am",    0.2400, True,  0.001, 1.0),    # L4a
    (4, "Lorentz",     "Br",    0.5582, True,  0.1,   1.0),
    (4, "Lorentz",     "En",    1.6763, True,  1.2,   2.0),
    (4, "Lorentz",     "Einf",  0.0,    False, 0.0,   20.0),
    (5, "Lorentz",     "Am",    1.8460, True,  0.001, 200.0),  # L4b (Einf vary)
    (5, "Lorentz",     "Br",    1.0558, True,  0.5,   1.5),
    (5, "Lorentz",     "En",    2.0671, True,  1.5,   2.5),
    (5, "Lorentz",     "Einf",  0.4075, True,  0.0,   20.0),
    (6, "Lorentz",     "Am",    1.2207, True,  0.001, 200.0),  # L5
    (6, "Lorentz",     "Br",    0.2778, True,  0.005, 10.0),
    (6, "Lorentz",     "En",    5.3315, True,  0.05,  15.0),
    (6, "Lorentz",     "Einf",  0.0,    False, 0.0,   20.0),
]

# Iter 10h best fit (hybrid: iter 8 + widened L3/L4a En bounds, L4a/L4b swapped)
ITER10 = [
    (1, "Drude",       "wp",    2.7149, False, 0.1,   100.0),
    (1, "Drude",       "gamma", 0.4447, False, 0.001, 10.0),
    (1, "Drude",       "einf",  0.0,    False, 0.0,   20.0),
    (2, "Lorentz",     "Am",    1.7778, True,  0.001, 200.0),  # L2
    (2, "Lorentz",     "Br",    0.6972, True,  0.005, 10.0),
    (2, "Lorentz",     "En",    1.2790, True,  0.7,   2.0),
    (2, "Lorentz",     "Einf",  0.0,    False, 0.0,   20.0),
    (3, "TaucLorentz", "Am",    2.8422, True,  0.001, 200.0),  # L3 = TL
    (3, "TaucLorentz", "C",     0.9877, True,  0.5,   1.5),
    (3, "TaucLorentz", "En",    3.6798, True,  2.8,   4.5),
    (3, "TaucLorentz", "Eg",    2.2347, True,  1.5,   3.5),
    (3, "TaucLorentz", "Einf",  0.0,    False, 0.0,   20.0),
    (4, "Lorentz",     "Am",    0.2810, True,  0.001, 1.5),    # L4a (swapped: En=2.20)
    (4, "Lorentz",     "Br",    0.7827, True,  0.1,   1.5),
    (4, "Lorentz",     "En",    2.2038, True,  1.0,   2.3),
    (4, "Lorentz",     "Einf",  0.0,    False, 0.0,   20.0),
    (5, "Lorentz",     "Am",    2.5104, True,  0.001, 200.0),  # L4b (swapped: En=1.74)
    (5, "Lorentz",     "Br",    0.8852, True,  0.5,   1.5),
    (5, "Lorentz",     "En",    1.7390, True,  1.5,   2.5),
    (5, "Lorentz",     "Einf",  0.4140, True,  0.0,   20.0),
    (6, "Lorentz",     "Am",    1.5337, True,  0.001, 200.0),  # L5
    (6, "Lorentz",     "Br",    0.3384, True,  0.005, 10.0),
    (6, "Lorentz",     "En",    5.3595, True,  0.05,  15.0),
    (6, "Lorentz",     "Einf",  0.0,    False, 0.0,   20.0),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iter", type=int, default=2, choices=[2, 5, 8, 10],
                        help="Iteration to save (2 = iter 2/4, 5 = iter 5, 8 = iter 8, 10 = iter 10h hybrid)")
    args = parser.parse_args()

    if args.iter == 2:
        rows = ITER24
        out = Path(__file__).parent / "data" / "oscillators_sc_iter4_0808.csv"
    elif args.iter == 5:
        rows = ITER5
        out = Path(__file__).parent / "data" / "oscillators_sc_iter5_0808.csv"
    elif args.iter == 8:
        rows = ITER8
        out = Path(__file__).parent / "data" / "oscillators_sc_iter8_0808.csv"
    else:
        rows = ITER10
        out = Path(__file__).parent / "data" / "oscillators_sc_iter10h_0808.csv"

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_idx", "kind", "pname", "value", "vary", "lb", "ub"])
        for row in rows:
            w.writerow(row)
    print(f"Saved {len(rows)} rows to {out}")
    print()
    if args.iter == 2:
        print("Snapshot of best fit (iter 2/4, 1 Drude + 4 Lorentz):")
        print("  Drude:   wp=2.557  gamma=0.366  einf=0")
        print("  L2:      Am=3.42   Br=0.80     En=1.31 (fixed)  Einf=0")
        print("  L3:      Am=1.58   Br=0.95     En=3.76         Einf=0")
        print("  L4:      Am=2.55   Br=0.92     En=1.88 (fixed)  Einf=0.47 (vary)")
        print("  L5:      Am=1.74   Br=0.47     En=5.35         Einf=0")
    elif args.iter == 5:
        print("Snapshot of best fit (iter 5, 1 Drude + 5 Lorentz, L4 split):")
        print("  Drude:   wp=2.764  gamma=0.467  einf=0")
        print("  L2:      Am=2.38   Br=0.69     En=1.29 (vary)  Einf=0")
        print("  L3:      Am=1.24   Br=0.88     En=3.77         Einf=0")
        print("  L4a:     Am=0.12   Br=0.42     En=1.64         Einf=0")
        print("  L4b:     Am=1.80   Br=0.91     En=2.03         Einf=0.41 (vary)")
        print("  L5:      Am=2.37   Br=0.52     En=5.43         Einf=0")
    elif args.iter == 8:
        print("Snapshot of best fit (iter 8, 1 Drude + 5 osc, L3=TaucLorentz):")
        print("  Drude:       wp=2.697   gamma=0.437   einf=0")
        print("  L2:          Am=2.64    Br=0.74      En=1.30 (vary)  Einf=0")
        print("  TaucLorentz: Am=4.34    C=0.93       En=3.65         Eg=2.61    Einf=0")
        print("  L4a:         Am=0.24    Br=0.56      En=1.68         Einf=0")
        print("  L4b:         Am=1.85    Br=1.06      En=2.07         Einf=0.41 (vary)")
        print("  L5:          Am=1.22    Br=0.28      En=5.33         Einf=0")
    else:
        print("Snapshot of best fit (iter 10h hybrid, L3=TL, L4a/L4b swapped):")
        print("  Drude:       wp=2.715   gamma=0.445   einf=0")
        print("  L2:          Am=1.78    Br=0.70      En=1.28 (vary)  Einf=0")
        print("  TaucLorentz: Am=2.84    C=0.99       En=3.68         Eg=2.23    Einf=0")
        print("  L4a:         Am=0.28    Br=0.78      En=2.20         Einf=0")
        print("  L4b:         Am=2.51    Br=0.89      En=1.74         Einf=0.41 (vary)")
        print("  L5:          Am=1.53    Br=0.34      En=5.36         Einf=0")


if __name__ == "__main__":
    main()
