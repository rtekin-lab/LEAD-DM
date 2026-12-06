#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LEAD-DM | Cesitlilik olceginin benzetimli dogrulamasi  (Ek Tablo S17)
=====================================================================
Kosullu degiskenlik olcegini, gercek degerleri TANIM GEREGI bilinen
ureticler uzerinde sinar. Her senaryo icin iki nicelik bilinir:

    Var(S)/Var(R)   kosul ici degiskenligin gercege orani
    offset^2        kosullu ortalamalar arasindaki kare sapma

ve olcegin bu ikisini geri kazanip kazanmadigi olculur.

Toplulastirma
-------------
Uzakliklar HAVUZLANMIS kareli hatanin karekoku olarak alinir:

    d(a, b) = sqrt( mean over all samples and channels of (a - b)^2 )

Bu, scale_analysis.py'nin (Ek Tablo S2) kullandigi tanimla aynidir.
Betigin onceki surumu kayit basina RMSE alip kayitlar uzerinde
ortaliyordu; iki taban farkli sayilar verdigi icin burada S2 ile ayni
olana gecilmistir.

Yapilandirilmis sinyal
----------------------
Gercek kayitlardaki kosul ici degiskenlik beyaz gurultu degildir; zaman
icinde iliskilidir. Bu yuzden hem gercek hem uretilmis sapmalar
duzlestirilmis (iliskili) gurultudan uretilir. Tabloda hancer (dagger)
ile isaretli iki satir bu yapiyi dogrudan sinar: biri dogru VARYANSI
yapisiz beyaz gurultuyle uretir, digeri dogru yapiya fazladan beyaz
gurultu ekler. Olcek varyansi dogru okur ama yapiyi goremez; satirlarin
amaci bu siniri gostermektir.

Kullanim:
    python simulate_scale.py --xlsx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

INV_SQRT2 = 1.0 / np.sqrt(2.0)

# Senaryo adlari uygulanan deneyi tarif eder. Her uretec, kosula ozgu
# ortalamayi (mu) KULLANIR; delta bu ortalamaya eklenen sapma, sg ise kosul ici
# degiskenligin olcegidir. Bu yuzden hicbir satir "kosullamayi yok sayan" bir
# uretec degildir: 1 SS sapmali satirlar, kosullu ortalamasi kaymis
# ureteclerdir. Olcegin gosterdigi sey, sifir kosul ici degiskenlige ragmen
# yeterli bir sapmanin uzaklik oranini bire tasidigidir.
#
# (ad, yanlilik delta (s birimi), degiskenlik sg (s birimi), tur)
#   tur "structured" : sapma, gercek kayitlardaki gibi iliskili gurultudur
#   tur "white"      : sapma yapisiz beyaz gurultudur, varyansi eslenir
#   tur "plus_white" : dogru yapili sapma + fazladan beyaz gurultu
CASES = [
    ("collapsed onto the conditional mean",             0.0, 0.0, "structured"),
    ("half the conditional variability",                0.0, 0.5, "structured"),
    ("full conditional variability",                    0.0, 1.0, "structured"),
    ("over-dispersed, 1.5x",                            0.0, 1.5, "structured"),
    ("no conditional variability, offset 1 SD",         1.0, 0.0, "structured"),
    ("full conditional variability, offset 1 SD",       1.0, 1.0, "structured"),
    ("offset 0.5 SD, half variability",                 0.5, 0.5, "structured"),
    ("variability from white noise, matched variance",  0.0, 1.0, "white"),
    ("correct variability plus 0.5 SD added noise",     0.0, 1.0, "plus_white"),
]
EXTRA_WHITE = 0.5          # "plus_white" satirinda eklenen gurultunun SD'si
SMOOTH_WIN = 9             # iliskili sapmayi ureten duzlestirme penceresi


def rmse_pooled(a: np.ndarray, b: np.ndarray) -> float:
    """Havuzlanmis kareli hatanin karekoku.

    scale_analysis.py'nin rmse_pooled tanimiyla aynidir.
    """
    return float(np.sqrt(((a - b) ** 2).mean()))


def pi_of(rho: float) -> float:
    """Geri cekilen yuzde okumasi; tabloda yalnizca yaniltici oldugunu
    gostermek icin tutulur."""
    return (rho - INV_SQRT2) / (1.0 - INV_SQRT2)


def structured(rng, n: int, d: int, win: int = SMOOTH_WIN) -> np.ndarray:
    """Birim varyansli, zaman icinde iliskili sapma."""
    w = rng.normal(0.0, 1.0, (n, d + win - 1))
    k = np.ones(win) / win
    e = np.apply_along_axis(lambda r: np.convolve(r, k, mode="valid"), 1, w)
    return e / e.std()


def simulate(n: int = 4000, d: int = 1000, sigma: float = 1.0,
             seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    mu = rng.normal(0.0, 3.0, size=(n, d))         # kosul ortalamalari

    real1 = mu + sigma * structured(rng, n, d)
    real2 = mu + sigma * structured(rng, n, d)
    rr = rmse_pooled(real1, real2)                 # gercek-gercek referans

    out = []
    for name, delta, sg, kind in CASES:
        def draw():
            if kind == "white":
                e = rng.normal(0.0, 1.0, (n, d))
            elif kind == "plus_white":
                e = (structured(rng, n, d)
                     + EXTRA_WHITE * rng.normal(0.0, 1.0, (n, d)))
            else:
                e = structured(rng, n, d)
            return mu + delta * sigma + sg * sigma * e

        gen1, gen2 = draw(), draw()
        rho = rmse_pooled(gen1, real1) / rr
        gg = rmse_pooled(gen1, gen2) / rr

        var_hat = gg ** 2                          # Var(S) / Var(R)
        msd_hat = 2.0 * rho ** 2 - 1.0             # (delta^2 + Var(S)) / Var(R)
        bias2_hat = msd_hat - var_hat

        true_var = sg ** 2
        if kind == "plus_white":
            true_var = sg ** 2 + EXTRA_WHITE ** 2

        out.append({
            "generator": name,
            "structured": kind != "structured",
            "true Var(S)/Var(R)": true_var,
            "true offset^2": delta ** 2,
            "rho": rho,
            "pi (%)": pi_of(rho) * 100.0,
            "synth-synth ratio": gg,
            "variability estimate": var_hat,
            "offset^2 estimate": bias2_hat,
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

    w = 48
    print("=" * 112)
    print("LEAD-DM | Cesitlilik olceginin benzetimli dogrulamasi (Tablo S17)")
    print(f"n={args.n}  d={args.d}  seed={args.seed}  "
          f"toplulastirma=havuzlanmis kareli hata")
    print("=" * 112)
    print(f"{'generator':{w}} {'trueVar':>8} {'trueOff2':>9} {'rho':>7} "
          f"{'pi (%)':>8} {'var est':>8} {'off2 est':>9}")
    print("-" * 112)
    for r in rows:
        mark = " †" if r["structured"] else ""
        print(f"{r['generator'] + mark:{w}} {r['true Var(S)/Var(R)']:8.2f} "
              f"{r['true offset^2']:9.2f} {r['rho']:7.3f} {r['pi (%)']:8.0f} "
              f"{r['variability estimate']:8.3f} {r['offset^2 estimate']:9.2f}")

    if args.xlsx:
        import pandas as pd
        out = Path("results") / "SCALE_SIMULATION.xlsx"
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_excel(out, index=False)
        print(f"\nyazildi: {out}")


if __name__ == "__main__":
    main()
