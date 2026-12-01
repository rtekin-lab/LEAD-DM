#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LEAD-DM  |  Cesitlilik olceginin benzetimli dogrulamasi
========================================================

Amac
----
Kosul-eslesmis RMSE oranindan tureyen cesitlilik olcegi

    rho = RMSE(uretilen, gercek) / RMSE(gercek, gercek)
    pi  = (rho - 1/sqrt(2)) / (1 - 1/sqrt(2))

bilinen ureteclerde ne rapor ediyor? Burada (yanlilik, degiskenlik) ikilisi
onceden bilinen ureticler kurulur ve olcegin ciktisi gercek degerlerle
karsilastirilir.

Bulgu
-----
1. pi, [0,1] araliginda DEGIL. Kaydirilmis veya gurultulu ureticler %100'u
   asar.
2. pi, yanlilik ile degiskenligi AYIRT EDEMEZ. Sifir degiskenlikli ama bir
   standart sapma kaydirilmis bir uretec, mukemmel uretecle ayni puani alir.
3. 2*rho^2 - 1 niceligi, ortalama-kare sapma oranini verir. Uretec YANSIZ
   ise bu dogrudan varyans oranidir; yanlilik varsa onu da icerir.
4. Sentetik-sentetik RMSE dejenerasyonu kirar:
       degiskenlik = (RMSE(uretilen, uretilen') / RMSE(gercek, gercek))^2
       yanlilik^2  = (2*rho^2 - 1) - degiskenlik
   Her iki nicelik de bilinen degerleri uc ondalik basamaga kadar geri verir.

Kullanim
--------
    python simulate_scale.py                 # ekrana tablo
    python simulate_scale.py --xlsx          # results/SCALE_SIMULATION.xlsx
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

INV_SQRT2 = 1.0 / np.sqrt(2.0)

# (ad, yanlilik delta (s birimi), degiskenlik sg (s birimi))
CASES = [
    ("perfect generator",            0.0, 1.0),
    ("collapsed to conditional mean", 0.0, 0.0),
    ("collapsed, offset 1 SD",       1.0, 0.0),
    ("collapsed, offset 2 SD",       2.0, 0.0),
    ("amplitude scaled to 70 %",     0.0, 0.7),
    ("amplitude scaled to 50 %",     0.0, 0.5),
    ("over-dispersed, 1.5x",         0.0, 1.5),
    ("biased and under-dispersed",   0.5, 0.7),
]


def rmse_pairs(a: np.ndarray, b: np.ndarray) -> float:
    """Kayit basina RMSE, sonra kayitlar uzerinde ortalama.

    metrics.py'daki rmse_pairs ile ayni tanim.
    """
    return float(np.sqrt(((a - b) ** 2).mean(axis=1)).mean())


def pi_of(rho: float) -> float:
    return (rho - INV_SQRT2) / (1.0 - INV_SQRT2)


def simulate(n: int = 4000, d: int = 1000, sigma: float = 1.0,
             seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    mu = rng.normal(0.0, 3.0, size=(n, d))        # kosul ortalamalari

    real1 = mu + rng.normal(0.0, sigma, (n, d))
    real2 = mu + rng.normal(0.0, sigma, (n, d))
    rr = rmse_pairs(real1, real2)                 # gercek-gercek referans

    out = []
    for name, delta, sg in CASES:
        gen1 = mu + delta * sigma + rng.normal(0.0, sg * sigma, (n, d))
        gen2 = mu + delta * sigma + rng.normal(0.0, sg * sigma, (n, d))

        rho = rmse_pairs(gen1, real1) / rr
        gg = rmse_pairs(gen1, gen2) / rr

        var_hat = gg ** 2                         # sg^2 / s^2
        msd_hat = 2.0 * rho ** 2 - 1.0            # (delta^2 + sg^2) / s^2
        bias2_hat = msd_hat - var_hat

        out.append({
            "generator": name,
            "true bias (SD)": delta,
            "true variability (SD)": sg,
            "rho": rho,
            "pi (%)": pi_of(rho) * 100.0,
            "2rho^2-1": msd_hat,
            "synth-synth ratio": gg,
            "variability estimate": var_hat,
            "true variability": sg ** 2,
            "bias^2 estimate": bias2_hat,
            "true bias^2": delta ** 2,
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--d", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--xlsx", action="store_true",
                    help="results/SCALE_SIMULATION.xlsx yaz")
    args = ap.parse_args()

    rows = simulate(args.n, args.d, seed=args.seed)

    w = 32
    print("=" * 110)
    print("LEAD-DM | Cesitlilik olceginin benzetimli dogrulamasi")
    print("=" * 110)
    print(f"{'generator':{w}} {'pi (%)':>8} {'2rho^2-1':>9} "
          f"{'synth-synth':>12} {'var. est.':>10} {'true var.':>10} "
          f"{'bias^2 est.':>12} {'true bias^2':>12}")
    print("-" * 110)
    for r in rows:
        print(f"{r['generator']:{w}} {r['pi (%)']:8.1f} {r['2rho^2-1']:9.3f} "
              f"{r['synth-synth ratio']:12.4f} {r['variability estimate']:10.3f} "
              f"{r['true variability']:10.2f} {r['bias^2 estimate']:12.3f} "
              f"{r['true bias^2']:12.2f}")
    print()
    print("Okuma notlari")
    print("  - 'collapsed, offset 1 SD' satiri: pi ~ %100, yani sifir")
    print("    degiskenlikli bir uretec mukemmel uretecle ayni puani alir.")
    print("  - 'offset 2 SD' ve 'over-dispersed' satirlari %100'u asar;")
    print("    pi [0,1] araliginda degildir.")
    print("  - 'variability estimate' sutunu her satirda gercek degeri verir,")
    print("    yanlilik olsa bile. Sentetik-sentetik olcum dejenerasyonu kirar.")

    if args.xlsx:
        import pandas as pd
        out = Path("results") / "SCALE_SIMULATION.xlsx"
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_excel(out, index=False)
        print(f"\nyazildi: {out}")


if __name__ == "__main__":
    main()
