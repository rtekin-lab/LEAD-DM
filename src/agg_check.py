#!/usr/bin/env python
"""
LEAD-DM | Toplulastirma duzeyi denetimi ve varyans ayrismasi  (surum 2)

SURUM 2'DE DEGISENLER
---------------------
1. Ayrisma icin onyukleme guven araligi eklendi. Tek nokta tahmininden
   "yanlilik sifir" sonucu cikarilamaz; aralikla raporlanmali.
2. Birincil gercek-gercek referansi artik AYNI HASTAYI DISLIYOR. Ayni hastanin
   iki kaydi cift ici kosullu bagimsizlik varsayimini ihlal ediyor; payin kucuk
   olmasi bagimliligi gidermiyor. Dahil edilmis hali duyarlilik analizi olarak
   ayrica raporlaniyor.  (--ptbxl-db verildiginde etkin)
3. Onyuklemede sentetik-gercek ve sentetik-sentetik ortak capa kumesi uzerinden
   BIRLIKTE yeniden orneklenlyor; gercek-gercek ayri. Boylece uc tahmin
   arasindaki paylasim yok sayilmiyor.

NEDEN TOPLULASTIRMA ONEMLI
--------------------------
metrics.py cift basina RMSE hesaplayip ortaliyor, yani E[sqrt(MSE_cift)].
Ayrisma kimligi ise MSE duzeyinde gecerli. Iki toplulastirma bu verilerde
yaklasik yuzde alti ayrisiyor. Fark, cift basina kareli hatanin dagiliminin
genisligiyle ilgili ama bu dagilimin degisim katsayisi farkin BUYUKLUGUNU
belirlemiyor: CPSC2018'in katsayisi PTB-XL'inkinden kucuk oldugu halde farki
daha buyuk. Bu yuzden betik iki degeri de olcup raporluyor, aciklamiyor.

AYRISMA
-------
R, R' kosul-eslestirilmis iki gercek kayit; S ayni kosul icin uretilen sentetik
kayit; S' bagimsiz ornekleme tohumuyla uretilen ikinci sentetik kayit.
Cift ici kosullu bagimsizlik altinda:

    MSE_SR - (MSE_RR + MSE_SS)/2   ->  kosullu ortalamalar arasi karesel fark
    MSE_SS / MSE_RR                ->  kosul ici varyans orani

KULLANIM
--------
    python agg_check.py --dataset ptbxl \
        --gen-a ptbxl__M2_final__gall1.25 \
        --gen-b ptbxl__M2_final__gall1.25__s777 \
        --n 100000 --n-boot 2000 --xlsx \
        --ptbxl-db "D:\\...\\ptb_xl\\ptbxl_database.csv"

    python agg_check.py --dataset cpsc2018 \
        --gen-a cpsc2018__M2_final__gall1.0 \
        --gen-b cpsc2018__M2_final__gall1.0__s777 --n 100000 --xlsx

--gen-b verilmezse ayrisma atlanir, yalniz toplulastirma karsilastirilir.
--ptbxl-db yalniz ptbxl icin gecerlidir; verilmezse ayni hasta dislamasi
yapilamaz ve bu cikti da belirtilir.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from lead_dm.config import RESULTS_DIR
from metrics import h5_gather, load_real, load_gen

SQRT_HALF = 1.0 / np.sqrt(2.0)


def mse_per_pair(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return ((a - b) ** 2).mean(axis=(1, 2))


def summarise(m: np.ndarray) -> dict:
    return {
        "mean_rmse": float(np.sqrt(m).mean()),
        "rms_mse": float(np.sqrt(m.mean())),
        "mse": float(m.mean()),
        "mse_cv": float(m.std() / m.mean()),
        "n": int(len(m)),
    }


def match_real_pairs_v2(meta, labels, idx, rng, n, age_tol=3, patient=None):
    """
    metrics.py'daki match_real_pairs ile ayni, iki farkla:
      - erken kesme yok sayilacak kadar buyuk n ile cagrilmali
      - patient verilirse ayni hastayi aday listesinden cikarir
    Doner: (pairs, es_bulunamayan_capa_sayisi)
    """
    sub = meta.iloc[idx].reset_index(drop=True)
    lab = labels[idx]
    key = [tuple(lab[i]) + (int(sub.loc[i, "sex"]),) for i in range(len(sub))]
    ages = sub["age"].to_numpy()
    pat = None if patient is None else np.asarray(patient)[idx]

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
            if pat is not None:
                ok = ok & (pat[members] != pat[a])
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


def decompose(sr: np.ndarray, ss: np.ndarray | None, rr: np.ndarray) -> dict:
    """Tek bir ornekten ayrisma buyuklukleri."""
    out = {"rho_mse": float(np.sqrt(sr.mean() / rr.mean()))}
    if ss is not None:
        out["bias2"] = float(sr.mean() - (rr.mean() + ss.mean()) / 2)
        out["var_ratio"] = float(ss.mean() / rr.mean())
        out["bias2_rel_tau2"] = float(out["bias2"] / (rr.mean() / 2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ptbxl")
    ap.add_argument("--gen-a", required=True)
    ap.add_argument("--gen-b", default="")
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--age-tol", type=int, default=3)
    ap.add_argument("--ptbxl-db", default="",
                    help="ptbxl_database.csv yolu; ayni hasta dislamasi icin")
    ap.add_argument("--xlsx", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    print("=" * 74)
    print("LEAD-DM | Toplulastirma ve varyans ayrismasi (surum 2)")
    print("=" * 74)

    fr, mr, lr, ir = load_real(args.dataset)
    fa, ma, la, ia = load_gen(args.gen_a)
    print(f"Gercek : {len(ir)} kayit")
    print(f"A      : {args.gen_a}  ({len(ia)} kayit)")

    # ---------- hasta kimligi ----------
    patient = None
    if args.ptbxl_db:
        if args.dataset != "ptbxl":
            print("[!] --ptbxl-db yalniz ptbxl icin gecerli, yok sayiliyor.")
        else:
            db = pd.read_csv(args.ptbxl_db)
            e2p = dict(zip(db["ecg_id"].astype(str), db["patient_id"]))
            p = mr["parent_record"].astype(str).map(e2p)
            miss = int(p.isna().sum())
            if miss == len(p):
                print("[!] patient_id eslesmedi, dislama yapilamiyor.")
            else:
                if miss:
                    p = p.fillna(pd.Series([f"_x{i}" for i in range(len(p))]))
                patient = p.to_numpy()
                print(f"patient_id eslesen : {len(p)-miss} / {len(p)}")
    if patient is None:
        print("[i] Ayni hasta dislamasi YOK. Birincil referans bu kosullarda "
              "cift ici bagimsizligi garanti etmiyor.")

    # ---------- sentetik-gercek, ortak capa kumesi ----------
    rec2row = {r: i for i, r in enumerate(mr["record"].tolist())}
    srcs = ma["source_record"].tolist()
    common = [(rec2row[s], j, s) for j, s in enumerate(srcs) if s in rec2row]
    rng.shuffle(common)
    common = common[:args.n]
    R = h5_gather(fr["signals"], np.array([c[0] for c in common]))
    A = h5_gather(fa["signals"], np.array([c[1] for c in common]))
    m_sr = mse_per_pair(R, A)
    print(f"\nSentetik-gercek  : {len(m_sr)} cift")

    # ---------- sentetik-sentetik, AYNI capalar ----------
    m_ss = None
    if args.gen_b:
        fb, mb, lb, ib = load_gen(args.gen_b)
        print(f"B      : {args.gen_b}  ({len(ib)} kayit)")
        b_src = {s: i for i, s in enumerate(mb["source_record"].tolist())}
        sel = [(c[1], b_src[c[2]]) for c in common if c[2] in b_src]
        if len(sel) < 50:
            print("[!] Ortak kosul az, sentetik-sentetik atlaniyor.")
        else:
            A2 = h5_gather(fa["signals"], np.array([s[0] for s in sel]))
            B2 = h5_gather(fb["signals"], np.array([s[1] for s in sel]))
            m_ss_full = mse_per_pair(A2, B2)
            # capa hizalamasi: ayni sirada olmasi icin maskeyi sakla
            keep = np.array([c[2] in b_src for c in common])
            m_ss = np.full(len(m_sr), np.nan)
            m_ss[keep] = m_ss_full
            print(f"Sentetik-sentetik: {int(keep.sum())} cift (ayni capalar)")
        fb.close()

    # ---------- gercek-gercek, birincil ve duyarlilik ----------
    rp_pri, sk_pri = match_real_pairs_v2(
        mr, lr, ir, np.random.default_rng(args.seed), args.n,
        age_tol=args.age_tol, patient=patient)
    RA = h5_gather(fr["signals"], np.array([p[0] for p in rp_pri]))
    RB = h5_gather(fr["signals"], np.array([p[1] for p in rp_pri]))
    m_rr = mse_per_pair(RA, RB)
    lbl = "farkli hasta" if patient is not None else "hasta ayrimi yok"
    print(f"Gercek-gercek    : {len(m_rr)} cift  ({lbl}, "
          f"es bulunamayan capa: {sk_pri})")

    m_rr_inc = None
    if patient is not None:
        rp_inc, _ = match_real_pairs_v2(
            mr, lr, ir, np.random.default_rng(args.seed), args.n,
            age_tol=args.age_tol, patient=None)
        RA2 = h5_gather(fr["signals"], np.array([p[0] for p in rp_inc]))
        RB2 = h5_gather(fr["signals"], np.array([p[1] for p in rp_inc]))
        m_rr_inc = mse_per_pair(RA2, RB2)
        print(f"  duyarlilik     : {len(m_rr_inc)} cift (ayni hasta dahil)")

    # ---------- toplulastirma ----------
    print("\n" + "-" * 74)
    print(f"{'kume':24} {'ort.RMSE':>10} {'sqrt(MSE)':>10} {'fark %':>8} {'CV':>7}")
    print("-" * 74)
    rows = []
    items = [("sentetik-gercek", m_sr)]
    if m_ss is not None:
        items.append(("sentetik-sentetik", m_ss[~np.isnan(m_ss)]))
    items.append((f"gercek-gercek ({lbl})", m_rr))
    if m_rr_inc is not None:
        items.append(("gercek-gercek (ayni hasta dahil)", m_rr_inc))
    for lab, m in items:
        d = summarise(m)
        diff = 100 * (d["rms_mse"] - d["mean_rmse"]) / d["mean_rmse"]
        print(f"{lab:24} {d['mean_rmse']:10.4f} {d['rms_mse']:10.4f} "
              f"{diff:+8.2f} {d['mse_cv']:7.3f}")
        rows.append({"kume": lab, **d, "fark_yuzde": diff})

    # ---------- ayrisma + onyukleme ----------
    print("\n" + "-" * 74)
    print("Ayrisma (havuzlanmis MSE, cift ici kosullu bagimsizlik varsayimiyla)")
    print("-" * 74)

    point = decompose(m_sr, None if m_ss is None else m_ss[~np.isnan(m_ss)],
                      m_rr)
    tau2 = m_rr.mean() / 2
    print(f"  rho                      {point['rho_mse']:.4f}")
    if m_ss is not None:
        print(f"  yanlilik^2               {point['bias2']:+.6f}")
        print(f"    gercek varyansa orani  {100*point['bias2_rel_tau2']:+.2f}%")
        print(f"  varyans orani            {point['var_ratio']:.4f}")
        print(f"    standart sapma olcegi  {np.sqrt(point['var_ratio']):.4f}")

    boot = {k: [] for k in ("rho_mse", "bias2", "var_ratio")}
    brng = np.random.default_rng(0)
    nsr, nrr = len(m_sr), len(m_rr)
    ss_ok = None if m_ss is None else ~np.isnan(m_ss)
    for _ in range(args.n_boot):
        # SR ve SS ortak capalar uzerinden BIRLIKTE; RR ayri
        i1 = brng.integers(0, nsr, nsr)
        i2 = brng.integers(0, nrr, nrr)
        sr_b = m_sr[i1]
        rr_b = m_rr[i2]
        if ss_ok is not None:
            sel = i1[ss_ok[i1]]
            if len(sel) < 50:
                continue
            ss_b = m_ss[sel]
        else:
            ss_b = None
        d = decompose(sr_b, ss_b, rr_b)
        for k in boot:
            if k in d:
                boot[k].append(d[k])

    print()
    for k, lab in [("rho_mse", "rho"), ("bias2", "yanlilik^2"),
                   ("var_ratio", "varyans orani")]:
        if not boot[k]:
            continue
        v = np.array(boot[k])
        lo, hi = np.percentile(v, [2.5, 97.5])
        extra = ""
        if k == "bias2":
            extra = ("   sifir araligin ICINDE" if lo <= 0 <= hi
                     else "   sifir araligin DISINDA")
        print(f"  {lab:16} %95 GA [{lo:+.4f}, {hi:+.4f}]{extra}")
        rows.append({"kume": f"GA_{k}", "mean_rmse": np.nan,
                     "rms_mse": np.nan, "mse": float(v.mean()),
                     "mse_cv": np.nan, "n": len(v),
                     "fark_yuzde": np.nan, "GA_alt": lo, "GA_ust": hi})

    if m_rr_inc is not None and m_ss is not None:
        p2 = decompose(m_sr, m_ss[~np.isnan(m_ss)], m_rr_inc)
        print(f"\n  Duyarlilik (ayni hasta dahil):")
        print(f"    rho {p2['rho_mse']:.4f}   yanlilik^2 {p2['bias2']:+.6f}"
              f"   varyans orani {p2['var_ratio']:.4f}")

    fr.close(); fa.close()

    if args.xlsx:
        p = RESULTS_DIR / f"AGGCHECK2_{args.gen_a}.xlsx"
        pd.DataFrame(rows).to_excel(p, index=False)
        print(f"\nyazildi: {p}")


if __name__ == "__main__":
    main()
