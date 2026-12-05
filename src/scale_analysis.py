#!/usr/bin/env python
"""
LEAD-DM | Kosullu degiskenlik olcegi, tutulmus test kumesi uzerinde

`agg_check.py`'in YERINE GECER. O betik uc kusur tasiyordu ve bu betik ucunu de
gideriyor. Kusurlar `metrics.py`'dan devralinmisti:

KUSUR 1 — CS/DR orneklemesi bolmeyi yok sayiyordu.
    metrics.py satir 437:  sr = rng.choice(len(ir), nD, replace=False)
    `ir` secilmis kayitlarin INDEKS dizisi; choice onun UZUNLUGUNDAN 0..n-1
    cekip dogrudan HDF5 satir numarasi olarak kullaniyor. Bolme verilmediginde
    ir = arange(n) oldugu icin konum ile indeks cakisiyor ve tesadufen dogru
    calisiyor. Bolme verildiginde HDF5'in ILK nD satirini alir. Hata sessiz.
    Dogrusu: rng.choice(ir, nD, replace=False)

KUSUR 2 — sentetik-gercek eslestirmesi bolmeyi yok sayiyordu.
    Eslestirme tam meta tablolari uzerinden kuruluyordu; ir ve ig hic
    kullanilmiyordu.

KUSUR 3 — RR, SR ve SS farkli capalar kullaniyordu.
    Ayrisma kimligi ucunun AYNI kosul kumesinden gelmesini gerektirir. Bu
    betik once ORTAK CAPA KUMESI kuruyor ve uc uzakligi da onun uzerinden
    hesapliyor.

AYRISMA (cift ici kosullu bagimsizlik altinda)
    MSE(S,R) - [MSE(R,R') + MSE(S,S')] / 2   ->  kosullu ortalamalar arasi
                                                  karesel fark
    MSE(S,S') / MSE(R,R')                     ->  kosul ici varyans orani

    Ikinci buyukluk kosullu ortalama kaymasindan etkilenmez, cunku iki terim
    de kume ici uzakliktir. 1 degeri "tam degiskenlik" degil, HAVUZLANMIS
    KOSUL ICI VARYANSLARIN ESITLIGI demektir; kosullamayi tamamen yok sayan
    bir ureteç de 1 alabilir.

GUVEN ARALIKLARI
    Varsayilan: capa duzeyinde yeniden ornekleme.
    --patient-boot ile hasta duzeyinde; ayni hastanin birden cok capasi birlikte
    cekilir. PTB-XL ana sonuclari icin bu kullanilmali, cunku cift duzeyi
    yeniden ornekleme bagimliligi yok sayip araliklari dar gosterir.

KULLANIM
    python scale_analysis.py --dataset ptbxl \
        --gen-a ptbxl__M2_final__gall1.25 \
        --gen-b ptbxl__M2_final__gall1.25__s777 \
        --split test --patient-boot \
        --ptbxl-db "D:\\...\\ptb_xl\\ptbxl_database.csv" --xlsx

    --split verilmezse tum kohort uzerinde calisir (duyarlilik analizi icin).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from lead_dm.config import RESULTS_DIR
from metrics import (h5_gather, load_real, load_gen, _features,
                     coverage_recall, dtw_multilead, spectral_coherence)
from check_duplicates import duplicate_audit


# ---------------------------------------------------------------- yardimcilar
def mse_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(N,12,T) x (N,12,T) -> (N,) cift basina ortalama karesel hata."""
    return ((a - b) ** 2).mean(axis=(1, 2))


def load_patients(meta: pd.DataFrame, db_path: str) -> np.ndarray | None:
    """PTB-XL hasta kimlikleri. parent_record = ecg_id."""
    if not db_path:
        return None
    db = pd.read_csv(db_path)
    if not {"ecg_id", "patient_id"} <= set(db.columns):
        print("[!] ptbxl_database.csv ecg_id/patient_id tasimiyor")
        return None
    e2p = dict(zip(db["ecg_id"].astype(str), db["patient_id"]))
    p = meta["parent_record"].astype(str).map(e2p)
    miss = int(p.isna().sum())
    if miss == len(p):
        print("[!] patient_id eslesmedi")
        return None
    if miss:
        p = p.fillna(pd.Series([f"_x{i}" for i in range(len(p))]))
        print(f"[!] {miss} kayit icin patient_id yok, benzersiz sahte kimlik")
    return p.to_numpy()


def real_partner(meta, labels, pool, rng, patient, age_tol):
    """Her capa icin kosul-eslesmis GERCEK es. Doner: {capa: es}."""
    sub = meta.iloc[pool].reset_index(drop=True)
    lab = labels[pool]
    key = [tuple(lab[i]) + (int(sub.loc[i, "sex"]),) for i in range(len(sub))]
    ages = sub["age"].to_numpy()
    pat = None if patient is None else np.asarray(patient)[pool]

    groups: dict = {}
    for i, k in enumerate(key):
        groups.setdefault(k, []).append(i)

    out = {}
    for k, mem in groups.items():
        mem = np.array(mem)
        if len(mem) < 2:
            continue
        for a in mem:
            ok = (np.abs(ages[mem] - ages[a]) <= age_tol) & (mem != a)
            if pat is not None:
                ok = ok & (pat[mem] != pat[a])
            cand = mem[ok]
            if len(cand):
                out[int(pool[a])] = int(pool[rng.choice(cand)])
    return out


def boot_ci(stat_fn, groups, n_boot, seed=0):
    """groups: yeniden ornekleme birimi basina capa indeksi listesi."""
    rng = np.random.default_rng(seed)
    G = len(groups)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, G, G)
        sel = np.concatenate([groups[i] for i in pick])
        v = stat_fn(sel)
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    a = np.array(vals)
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)), len(a)


# --------------------------------------------------------------------- ana
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ptbxl")
    ap.add_argument("--gen-a", required=True)
    ap.add_argument("--gen-b", default="")
    ap.add_argument("--split", default="", help="test / val / train; bos = tum kohort")
    ap.add_argument("--ptbxl-db", default="")
    ap.add_argument("--patient-boot", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--age-tol", type=int, default=3)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--dtw", action="store_true",
                    help="DTW ve SC de hesapla (ayni capalar uzerinden)")
    ap.add_argument("--band", type=int, default=25)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-twin", action="store_true",
                    help="bir kopya grubuna uye olan TUM gercek kayitlari "
                         "disla (Ek Tablo S18 duyarlilik analizi)")
    ap.add_argument("--xlsx", action="store_true")
    args = ap.parse_args()

    split = args.split or None
    rng = np.random.default_rng(args.seed)

    print("=" * 74)
    print("LEAD-DM | Kosullu degiskenlik olcegi")
    print(f"veri seti: {args.dataset}   bolme: {split or 'TUM KOHORT'}")
    print("=" * 74)

    # Bolme sureci YALNIZ gercek taraftan uygulanir. Bolme kaynak kaydin
    # ozelligi; uretim meta tablosunda 'split' sutunu olmayabilir ve olsa bile
    # tek dogru kaynak gercek tablodur. Capalar ir'den kuruldugu icin uretim
    # tarafi otomatik olarak suzulmus olur.
    fr, mr, lr, ir = load_real(args.dataset, split)
    # --no-twin: ir'yi burada suzmek yeterli. real_rows, partner ve anchors
    # hepsi ir'den turuyor, bu yuzden tek filtre noktasi tum zinciri kapsiyor.
    # privacy_check.py'den FARKLI bir kume kullaniliyor: orada yalnizca
    # sizintili TEST kayitlari onemliydi, burada ise bir kopya grubunun IKI
    # uyesi gercek-gercek referans cifti olarak secilebilir, bu yuzden
    # gruplarin TUM uyeleri cikariliyor.
    if args.no_twin:
        _, dup_rows, _, _ = duplicate_audit(args.dataset)
        before = len(ir)
        ir = ir[np.array([i not in dup_rows for i in ir])]
        print(f"[--no-twin] gercek kayit {before} -> {len(ir)} "
              f"({before - len(ir)} kopya grubu uyesi cikarildi)")
        if len(ir) == before:
            print("[--no-twin] bu veri setinde birebir kopya yok")
    fa, ma, la, ia = load_gen(args.gen_a)
    print(f"gercek   : {len(ir)} kayit")
    print(f"uretim A : {args.gen_a}  ({len(ia)} kayit)")

    patient = load_patients(mr, args.ptbxl_db) if args.dataset == "ptbxl" else None
    if patient is None and args.patient_boot:
        print("[!] hasta kimligi yok, capa duzeyi onyuklemeye donuluyor")

    # ---- ORTAK CAPA KUMESI --------------------------------------------
    # Capa: test bolmesindeki bir GERCEK kayit. Kabul kosullari:
    #   (1) A uretiminde karsiligi var
    #   (2) B verilmisse B uretiminde de karsiligi var
    #   (3) kosul-eslesmis, FARKLI hastadan bir gercek esi var
    real_rows = {r: i for i, r in zip(ir, mr["record"].iloc[ir])}
    a_of = {s: j for j, s in zip(ia, ma["source_record"].iloc[ia])}
    b_of = {}
    if args.gen_b:
        fb, mb, lb, ib = load_gen(args.gen_b)
        print(f"uretim B : {args.gen_b}  ({len(ib)} kayit)")
        b_of = {s: j for j, s in zip(ib, mb["source_record"].iloc[ib])}

    partner = real_partner(mr, lr, ir, rng, patient, args.age_tol)

    anchors = []
    drop = {"uretim_a": 0, "uretim_b": 0, "gercek_es": 0}
    for rec, row in real_rows.items():
        if rec not in a_of:
            drop["uretim_a"] += 1; continue
        if args.gen_b and rec not in b_of:
            drop["uretim_b"] += 1; continue
        if row not in partner:
            drop["gercek_es"] += 1; continue
        anchors.append((row, partner[row], a_of[rec],
                        b_of[rec] if args.gen_b else -1))
    if not anchors:
        print("[!] ortak capa bulunamadi"); return

    A = np.array(anchors)
    print(f"\nortak capa    : {len(A)}")
    print(f"  elenen      : uretim A yok {drop['uretim_a']}, "
          f"uretim B yok {drop['uretim_b']}, gercek es yok {drop['gercek_es']}")
    if patient is not None:
        pa = patient[A[:, 0]]
        print(f"  hasta sayisi: {len(np.unique(pa))}")
        same = int((patient[A[:, 0]] == patient[A[:, 1]]).sum())
        print(f"  ayni hasta cifti: {same} (dislama aktifse 0 olmali)")
    if split:
        sp = mr["split"].astype(str).to_numpy()
        allin = bool((sp[A[:, 0]] == split).all() and (sp[A[:, 1]] == split).all())
        print(f"  tum capalar '{split}' bolmesinde: {allin}")
        if not allin:
            print("  [!] bolme disi kayit var, durduruldu"); return

    # ---- uzakliklar, AYNI capalar uzerinden ----------------------------
    R  = h5_gather(fr["signals"], A[:, 0])
    RP = h5_gather(fr["signals"], A[:, 1])
    GA = h5_gather(fa["signals"], A[:, 2])
    m_rr = mse_rows(R, RP)
    m_sr = mse_rows(R, GA)
    m_ss = None
    if args.gen_b:
        GB = h5_gather(fb["signals"], A[:, 3])
        m_ss = mse_rows(GA, GB)

    def stats(sel):
        rr, sr = m_rr[sel].mean(), m_sr[sel].mean()
        if rr <= 0:
            return None
        d = {"rho": float(np.sqrt(sr / rr))}
        if m_ss is not None:
            ss = m_ss[sel].mean()
            d["var_ratio"] = float(ss / rr)
            d["bias2_rel"] = float((sr - (rr + ss) / 2) / (rr / 2))
        return d

    full = np.arange(len(A))
    point = stats(full)
    print("\n" + "-" * 74)
    print(f"  RMSE havuzlanmis  gercek-gercek   {np.sqrt(m_rr.mean()):.4f}")
    print(f"                    sentetik-gercek {np.sqrt(m_sr.mean()):.4f}")
    if m_ss is not None:
        print(f"                    sentetik-sent.  {np.sqrt(m_ss.mean()):.4f}")
    print(f"  rho               {point['rho']:.4f}")
    if m_ss is not None:
        print(f"  varyans orani     {point['var_ratio']:.4f}")
        print(f"  yanlilik^2 / tau2 {100*point['bias2_rel']:+.2f}%")

    # ---- onyukleme ------------------------------------------------------
    if args.patient_boot and patient is not None:
        pa = patient[A[:, 0]]
        groups = [np.where(pa == u)[0] for u in np.unique(pa)]
        unit = f"hasta ({len(groups)})"
    else:
        groups = [np.array([i]) for i in range(len(A))]
        unit = f"capa ({len(groups)})"
    print(f"\n  onyukleme birimi: {unit}, {args.n_boot} tekrar")
    ci = {}
    for key in (["rho", "var_ratio", "bias2_rel"] if m_ss is not None else ["rho"]):
        r = boot_ci(lambda s, k=key: (stats(s) or {}).get(k), groups,
                    args.n_boot, seed=0)
        if r:
            lo, hi, nv = r
            ci[key] = (lo, hi, nv)
            extra = ""
            if key == "bias2_rel":
                lo, hi = 100 * lo, 100 * hi
                extra = "   sifir ICERIDE" if lo <= 0 <= hi else "   sifir DISARIDA"
                print(f"  {key:12} %95 GA [{lo:+.2f}%, {hi:+.2f}%]{extra}")
                continue
            print(f"  {key:12} %95 GA [{lo:.4f}, {hi:.4f}]")

    # ---- DTW ve SC, AYNI capalar uzerinden ------------------------------
    # metrics.py bunlari tum kohort ve cift basina toplulastirmayla
    # hesapliyordu. Ayni tabloda iki kapsam karismasin diye burada, ortak
    # capa kumesi uzerinden yeniden hesaplaniyor.
    extra = {}
    if args.dtw:
        import torch
        dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
        print(f"\n  DTW/SC hesaplaniyor ({dev})...")
        for nm, X, Y in [("rr", R, RP), ("sr", R, GA)] + (
                [("ss", GA, GB)] if m_ss is not None else []):
            d = float(dtw_multilead(X, Y, band=args.band, device=dev).mean())
            s = spectral_coherence(X, Y)
            s = float(np.nanmean(s))
            extra[f"dtw_{nm}"] = d
            extra[f"sc_{nm}"] = s
            print(f"    {nm}: DTW {d:.4f}   SC {s:.4f}")
        if "dtw_rr" in extra and extra["dtw_rr"] > 0:
            print(f"    DTW orani (sr/rr): {extra['dtw_sr']/extra['dtw_rr']:.3f}")

    # ---- CS / DR, DUZELTILMIS indeksleme --------------------------------
    nD = min(3000, len(ir), len(ia))
    sr_i = np.sort(rng.choice(ir, nD, replace=False))   # DUZELTME: ir, len(ir) degil
    sg_i = np.sort(rng.choice(ia, nD, replace=False))
    cs, dr = coverage_recall(_features(h5_gather(fr["signals"], sr_i)),
                             _features(h5_gather(fa["signals"], sg_i)), k=args.k)
    print(f"\n  CS = {cs:.3f}   DR = {dr:.3f}   (n={nD}, k={args.k})")

    fr.close(); fa.close()
    if args.gen_b:
        fb.close()

    # ---- manifest -------------------------------------------------------
    man = {
        "dataset": args.dataset, "split": split or "all",
        "gen_a": args.gen_a, "gen_b": args.gen_b or None,
        "anchors": int(len(A)), "dropped": drop,
        "patients": int(len(np.unique(patient[A[:, 0]]))) if patient is not None else None,
        "bootstrap_unit": unit, "n_boot": args.n_boot,
        "age_tol": args.age_tol, "seed": args.seed,
        "no_twin": bool(args.no_twin),
        "rmse_pooled": {"rr": float(np.sqrt(m_rr.mean())),
                        "sr": float(np.sqrt(m_sr.mean())),
                        "ss": float(np.sqrt(m_ss.mean())) if m_ss is not None else None},
        "point": point, "ci": {k: v[:2] for k, v in ci.items()},
        "cs": float(cs), "dr": float(dr), "cs_dr_n": int(nD),
        **extra,
    }
    # --no-twin ciktisi ayri dosyaya yazilir, birincil sonucun uzerine YAZMAZ
    tag = f"{args.gen_a}__{split or 'all'}" + ("__notwin" if args.no_twin else "")
    (RESULTS_DIR / f"SCALE_{tag}.json").write_text(
        json.dumps(man, indent=2), encoding="utf-8")
    np.savetxt(RESULTS_DIR / f"SCALE_{tag}_anchors.csv", A, fmt="%d",
               delimiter=",", header="real,real_partner,gen_a,gen_b", comments="")
    print(f"\nyazildi: results/SCALE_{tag}.json ve _anchors.csv")

    if args.xlsx:
        rows = [{"quantity": k, "point": point.get(k),
                 "ci_lo": ci.get(k, (None, None))[0],
                 "ci_hi": ci.get(k, (None, None))[1]} for k in point]
        pd.DataFrame(rows).to_excel(RESULTS_DIR / f"SCALE_{tag}.xlsx", index=False)
        print(f"yazildi: results/SCALE_{tag}.xlsx")


if __name__ == "__main__":
    main()
