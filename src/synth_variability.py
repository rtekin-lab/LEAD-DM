#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LEAD-DM  |  Sentetik-sentetik degiskenlik olcumu
=================================================

Neden
-----
Kosul-eslesmis oran

    rho = RMSE(uretilen, gercek) / RMSE(gercek, gercek)

yanlilik ile degiskenligi AYIRT EDEMEZ. Sifir degiskenlikli ama kaydirilmis
bir uretec, mukemmel uretecle ayni puani alir (simulate_scale.py bunu
gosterir). Dejenerasyon ancak ucuncu bir olcumle kirilir:

    RMSE(uretilen, uretilen')   ayni kosullar, farkli ornekleme tohumu

Bu betik o olcumu yapar ve ayrismayi raporlar:

    degiskenlik = (RMSE_gg / RMSE_rr)^2          ~ sigma_g^2 / sigma^2
    yanlilik^2  = (2*rho^2 - 1) - degiskenlik    ~ delta^2  / sigma^2

Onkosul
-------
Ayni modelden, ayni kosullar altinda, FARKLI ornekleme tohumuyla ikinci bir
uretim. --limit VERILMEDEN kosulmalidir: alt orneklem secimi de ayni tohumdan
suruldugu icin --limit ile iki kume farkli kosullara duser.

    python generate.py --dataset ptbxl --dm-name M2_final \\
           --ddim 250 --guidance-all 1.25                    # tohum 42
    python generate.py --dataset ptbxl --dm-name M2_final \\
           --ddim 250 --guidance-all 1.25 --seed 777         # tohum 777

Kullanim
--------
    python synth_variability.py --dataset ptbxl \\
        --gen-a ptbxl__M2_final__gall1.25 \\
        --gen-b ptbxl__M2_final__gall1.25__s777
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from lead_dm.config import RESULTS_DIR
from metrics import h5_gather, load_real, load_gen, rmse_pairs, match_real_pairs

INV_SQRT2 = 1.0 / np.sqrt(2.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ptbxl")
    ap.add_argument("--gen-a", required=True, help="birinci uretim etiketi")
    ap.add_argument("--gen-b", required=True, help="ikinci uretim etiketi")
    ap.add_argument("--n", type=int, default=1500,
                    help="cift sayisi (metrics.py ile ayni varsayilan)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--age-tol", type=int, default=3,
                    help="gercek-gercek eslemede yas toleransi (yil). "
                         "metrics.py varsayilani 3. Daha dar tolerans "
                         "referansi sikilastirir.")
    ap.add_argument("--xlsx", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    fr, mr, lr, ir = load_real(args.dataset)
    fa, ma, la, ia = load_gen(args.gen_a)
    fb, mb, lb, ib = load_gen(args.gen_b)

    print("=" * 74)
    print("LEAD-DM | Sentetik-sentetik degiskenlik")
    print("=" * 74)
    print(f"A : {args.gen_a}   ({len(ma)} kayit)")
    print(f"B : {args.gen_b}   ({len(mb)} kayit)")

    # --- iki uretimi source_record uzerinden eslestir ---
    a_of = {r: i for i, r in enumerate(ma["source_record"].tolist())}
    b_of = {r: i for i, r in enumerate(mb["source_record"].tolist())}
    r_of = {r: i for i, r in enumerate(mr["record"].tolist())}
    common = [r for r in a_of if r in b_of and r in r_of]
    if not common:
        print("[!] Ortak source_record yok. Iki uretim ayni kosullar uzerinde "
              "kosulmamis. --limit vermeden tekrar uretin.")
        return
    print(f"Ortak kosul: {len(common)} kayit")

    rng.shuffle(common)
    common = common[:args.n]
    ai = np.array([a_of[r] for r in common])
    bi = np.array([b_of[r] for r in common])
    ri = np.array([r_of[r] for r in common])

    A = h5_gather(fa["signals"], ai)
    B = h5_gather(fb["signals"], bi)
    R = h5_gather(fr["signals"], ri)

    gg = float(rmse_pairs(A, B).mean())
    gr = float(rmse_pairs(A, R).mean())

    # --- gercek-gercek referans, metrics.py ile ayni yordam ---
    rp = match_real_pairs(mr, lr, ir, np.random.default_rng(args.seed),
                          args.n, age_tol=args.age_tol)
    R1 = h5_gather(fr["signals"], np.array([p[0] for p in rp]))
    R2 = h5_gather(fr["signals"], np.array([p[1] for p in rp]))
    rr = float(rmse_pairs(R1, R2).mean())

    rho = gr / rr
    pi = (rho - INV_SQRT2) / (1.0 - INV_SQRT2)
    msd = 2.0 * rho ** 2 - 1.0
    var_hat = (gg / rr) ** 2
    bias2_hat = msd - var_hat

    print()
    print(f"{'RMSE(uretilen, gercek)':34} {gr:.4f}")
    print(f"{'RMSE(uretilen, uretilen prime)':34} {gg:.4f}")
    print(f"{'RMSE(gercek, gercek)':34} {rr:.4f}   "
          f"(yas tolerans +-{args.age_tol}, {len(rp)} cift)")
    print("-" * 74)
    print(f"{'rho = GR / RR':34} {rho:.4f}")
    print(f"{'pi (eski olcek, %)':34} {pi*100:.1f}")
    print(f"{'2 rho^2 - 1 (ort. kare sapma)':34} {msd:.4f}")
    print("-" * 74)
    print(f"{'degiskenlik  (GG/RR)^2':34} {var_hat:.4f}")
    print(f"{'yanlilik^2   fark':34} {bias2_hat:.4f}")
    print()
    rr_closing = float(np.sqrt(max(2 * gr ** 2 - gg ** 2, 0.0)))
    print(f"{'ayrisma icin gereken RR':34} {rr_closing:.4f}  "
          f"(olculen {rr:.4f}, fark %{100*(rr/rr_closing-1):+.1f})")
    print()
    if bias2_hat < -0.02:
        print("Yanlilik^2 negatif. Gercek-gercek referansi, uretilen-gercek")
        print("olcumuyle ayni kosullandirma uzerinde degil: referans iki FARKLI")
        print("hastayi esliyor, uretilen-gercek ise ayni hastanin kendi kaydiyla")
        print("karsilastiriyor. Gevsek esleme referansi sisiriyor. --age-tol 0")
        print("ile sikilastirip duyarliligi olcun.")
    if bias2_hat > 0.05:
        pay = 100.0 * bias2_hat / msd if msd else float("nan")
        print(f"Ortalama kare sapmanin yaklasik %{pay:.0f} kadari yanliliktan "
              f"geliyor, degiskenlikten degil.")
    print(f"Uretecin kosul-ici degiskenligi, gercek kayitlarin "
          f"degiskenliginin %{var_hat*100:.1f} kadari.")

    if args.xlsx:
        out = RESULTS_DIR / f"SYNTHVAR_{args.gen_a}.xlsx"
        pd.DataFrame([{
            "gen_a": args.gen_a, "gen_b": args.gen_b, "n_pairs": len(common),
            "RMSE_gen_real": gr, "RMSE_gen_gen": gg, "RMSE_real_real": rr,
            "rho": rho, "pi_percent": pi * 100, "msd_ratio": msd,
            "variability": var_hat, "bias_squared": bias2_hat,
        }]).to_excel(out, index=False)
        print(f"\nyazildi: {out}")


if __name__ == "__main__":
    main()
