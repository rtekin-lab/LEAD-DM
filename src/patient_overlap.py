#!/usr/bin/env python
"""
LEAD-DM | Gercek-gercek referansinda ayni hasta denetimi

NEDEN
-----
match_real_pairs ayni tani vektoru, ayni cinsiyet ve yakin yas ile gercek cift
kuruyor. Ayni hastanin iki ayri kaydi bu olcutlerin hepsini sagladigi icin
eslesmede en uygun adaydir. Boyle bir cift, iki FARKLI hastanin cifti degildir
ve aralarindaki uzaklik yapay olarak kucuktur. Bu da referansi sikilastirip
rho'yu sisirir.

Hazirlanmis meta dosyasinda patient_id yok, ama parent_record PTB-XL'in ecg_id
degeri. Bu yuzden orijinal ptbxl_database.csv ile birlestirmek yeterli.

Bu betik:
  1. Referans ciftlerini mevcut kodla aynen uretir
  2. Kac ciftin ayni hastadan geldigini sayar
  3. Ayni hastayi disarida birakarak referansi yeniden hesaplar
  4. Iki degeri ve rho uzerindeki etkisini raporlar

Yeni bir uretim ya da egitim gerektirmez.

KULLANIM
--------
    python patient_overlap.py --ptbxl-db "D:\\yol\\ptbxl_database.csv" \
        --gen ptbxl__M2_final__gall1.25 --n 100000

ptbxl_database.csv, PTB-XL veri setinin kok klasorundedir. Yolu bilmiyorsaniz:
    Get-ChildItem -Recurse -Filter ptbxl_database.csv D:\\ | Select -First 1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lead_dm.config import RESULTS_DIR
from metrics import h5_gather, load_real, load_gen, match_real_pairs

SQRT_HALF = 1.0 / np.sqrt(2.0)


def match_excluding(meta, labels, idx, rng, n, patient, age_tol=3):
    """match_real_pairs ile ayni, ama ayni hastayi aday listesinden cikarir."""
    sub = meta.iloc[idx].reset_index(drop=True)
    lab = labels[idx]
    key = [tuple(lab[i]) + (int(sub.loc[i, "sex"]),) for i in range(len(sub))]
    ages = sub["age"].to_numpy()
    pat = patient[idx]

    groups = {}
    for i, k in enumerate(key):
        groups.setdefault(k, []).append(i)

    pairs, skipped = [], 0
    keys = [k for k, v in groups.items() if len(v) >= 2]
    rng.shuffle(keys)
    for k in keys:
        members = np.array(groups[k])
        rng.shuffle(members)
        for a in members:
            ok = (np.abs(ages[members] - ages[a]) <= age_tol) & (members != a)
            ok &= (pat[members] != pat[a])          # ayni hastayi disla
            cand = members[ok]
            if len(cand):
                pairs.append((idx[a], idx[rng.choice(cand)]))
            else:
                skipped += 1
            if len(pairs) >= n:
                break
        if len(pairs) >= n:
            break
    return pairs, skipped


def rmse_mean(a, b):
    return float(np.sqrt(((a - b) ** 2).mean(axis=(1, 2))).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptbxl-db", required=True,
                    help="orijinal ptbxl_database.csv yolu")
    ap.add_argument("--gen", default="ptbxl__M2_final__gall1.25")
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--age-tol", type=int, default=3)
    args = ap.parse_args()

    print("=" * 74)
    print("LEAD-DM | Gercek-gercek referansinda ayni hasta denetimi")
    print("=" * 74)

    fr, mr, lr, ir = load_real("ptbxl")
    print(f"Gercek kayit: {len(ir)}")

    db = pd.read_csv(args.ptbxl_db)
    if "ecg_id" not in db.columns or "patient_id" not in db.columns:
        print("[!] ptbxl_database.csv icinde ecg_id ya da patient_id yok.")
        print("    Sutunlar:", list(db.columns)[:15])
        return
    e2p = dict(zip(db["ecg_id"].astype(str), db["patient_id"]))

    parent = mr["parent_record"].astype(str)
    patient = parent.map(e2p).to_numpy()
    n_miss = int(pd.isna(patient).sum())
    print(f"patient_id eslesen : {len(patient) - n_miss} / {len(patient)}")
    if n_miss:
        print(f"[!] {n_miss} kayit eslesmedi, ornek parent_record: "
              f"{parent.iloc[0]!r}")
        if n_miss == len(patient):
            print("    Eslesme basarisiz, adlandirma farkli. Devam edilemez.")
            return
        # eslesmeyenlere benzersiz sahte kimlik ver, kendileriyle eslesmesinler
        patient = pd.Series(patient).fillna(
            pd.Series([f"_x{i}" for i in range(len(patient))])).to_numpy()

    uniq = pd.Series(patient).nunique()
    print(f"benzersiz hasta    : {uniq}  "
          f"(kayit basina {len(patient)/uniq:.3f})")

    # --- mevcut kodun urettigi ciftler ---
    rp = match_real_pairs(mr, lr, ir, np.random.default_rng(args.seed),
                          args.n, age_tol=args.age_tol)
    a = np.array([p[0] for p in rp]); b = np.array([p[1] for p in rp])
    same = (patient[a] == patient[b])
    print(f"\n[1] Mevcut eslestirme")
    print(f"  cift sayisi      : {len(rp)}")
    print(f"  ayni hastadan    : {int(same.sum())}  "
          f"({100*same.mean():.2f}%)")

    RA = h5_gather(fr["signals"], a); RB = h5_gather(fr["signals"], b)
    rr_all = rmse_mean(RA, RB)
    print(f"  RMSE (tumu)      : {rr_all:.6f}")
    if same.any():
        print(f"  RMSE (ayni hasta): {rmse_mean(RA[same], RB[same]):.6f}")
        print(f"  RMSE (farkli)    : {rmse_mean(RA[~same], RB[~same]):.6f}")

    # --- ayni hasta disarida ---
    rp2, skipped = match_excluding(mr, lr, ir,
                                   np.random.default_rng(args.seed),
                                   args.n, patient, age_tol=args.age_tol)
    a2 = np.array([p[0] for p in rp2]); b2 = np.array([p[1] for p in rp2])
    RA2 = h5_gather(fr["signals"], a2); RB2 = h5_gather(fr["signals"], b2)
    rr_cln = rmse_mean(RA2, RB2)
    print(f"\n[2] Ayni hasta disarida")
    print(f"  cift sayisi      : {len(rp2)}  (es bulunamayan capa: {skipped})")
    print(f"  RMSE             : {rr_cln:.6f}")

    # --- etki ---
    fg, mg, lg, ig = load_gen(args.gen)
    rec2row = {r: i for i, r in enumerate(mr["record"].tolist())}
    rng = np.random.default_rng(args.seed)
    pr = [(rec2row[s], j) for j, s in enumerate(mg["source_record"].tolist())
          if s in rec2row]
    rng.shuffle(pr); pr = pr[:args.n]
    G = h5_gather(fg["signals"], np.array([p[1] for p in pr]))
    Rm = h5_gather(fr["signals"], np.array([p[0] for p in pr]))
    gr = rmse_mean(Rm, G)

    print(f"\n[3] Etki")
    print(f"  sentetik-gercek  : {gr:.6f}")
    print(f"{'':20}{'referans':>12}{'rho':>10}{'pi %':>9}")
    for lab, v in [("mevcut", rr_all), ("ayni hasta disarida", rr_cln)]:
        rho = gr / v
        print(f"  {lab:18}{v:12.6f}{rho:10.4f}{(rho-SQRT_HALF)/(1-SQRT_HALF)*100:9.1f}")
    print(f"\n  referans degisimi: {100*(rr_cln-rr_all)/rr_all:+.2f}%")

    fr.close(); fg.close()

    out = RESULTS_DIR / "PATIENT_OVERLAP_ptbxl.xlsx"
    pd.DataFrame([{
        "cift_tumu": len(rp), "ayni_hasta": int(same.sum()),
        "ayni_hasta_yuzde": 100 * float(same.mean()),
        "RR_mevcut": rr_all, "RR_temiz": rr_cln,
        "GR": gr, "rho_mevcut": gr / rr_all, "rho_temiz": gr / rr_cln,
    }]).to_excel(out, index=False)
    print(f"\nyazildi: {out}")


if __name__ == "__main__":
    main()
