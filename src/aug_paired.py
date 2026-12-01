#!/usr/bin/env python
"""
LEAD-DM | Artirma ve asiri ornekleme icin eslesmis bootstrap

NEDEN
-----
T15 ve T16 sayfalari her modelin KENDI guven araligini veriyor, farkin
araligini vermiyor. Tek model araliklari yaklasik +-1.7 F1 puani genis,
oysa olculen farklar 0.1 ile 1.3 puan arasinda. Boyle bir farkin sifirdan
ayrilip ayrilmadigi, ancak AYNI yeniden ornekleme uzerinde iki modeli
birlikte olcen eslesmis bootstrap ile soylenebilir.

Uc karsilastirma kuruluyor:
    aug - base      sentetik artirma yardim ediyor mu
    ovs - base      gercek azinlik kayitlarini cogaltmak yardim ediyor mu
    aug - ovs       sentetik veri, cogaltmadan daha mi iyi   <- asil kontrol

p degeri Phipson-Smyth tahmin edicisiyle, iki yonlu:
    p = (2 * min(b_alt, b_ust) + 1) / (B + 1)
Holm-Bonferroni her metrik icin ayri aile olarak uygulanir.

Model yeniden egitilmez, kayitli tahmin dosyalari kullanilir.

KULLANIM
    python aug_paired.py --dataset ptbxl --gen ptbxl__M2_final__gall1.25
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from lead_dm.config import DATASET_CLASSES, RESULTS_DIR

B = 2000
SEED = 0


def macro_f1(yt: np.ndarray, yp: np.ndarray) -> float:
    return float(f1_score(yt, (yp >= 0.5).astype(int),
                          average="macro", zero_division=0) * 100)


def macro_auc(yt: np.ndarray, yp: np.ndarray) -> float:
    v = [roc_auc_score(yt[:, j], yp[:, j]) for j in range(yt.shape[1])
         if 0 < yt[:, j].sum() < len(yt)]
    return float(np.mean(v) * 100) if v else float("nan")


def subset_acc(yt: np.ndarray, yp: np.ndarray) -> float:
    return float(((yp >= 0.5).astype(int) == yt).all(1).mean() * 100)


METRICS = {"subset_acc": subset_acc, "F1": macro_f1, "AUC": macro_auc}


def paired(yt: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> dict:
    """pa ve pb ayni test kumesinde. Dondurulen: a eksi b."""
    rng = np.random.default_rng(SEED)
    n = len(yt)
    out = {}
    draws = [rng.integers(0, n, n) for _ in range(B)]
    for name, fn in METRICS.items():
        point = fn(yt, pa) - fn(yt, pb)
        d = []
        for idx in draws:
            y = yt[idx]
            if y.sum() == 0:
                continue
            v = fn(y, pa[idx]) - fn(y, pb[idx])
            if not np.isnan(v):
                d.append(v)
        d = np.asarray(d)
        lo, hi = np.percentile(d, [2.5, 97.5])
        b_lo = int((d <= 0).sum())
        b_hi = int((d >= 0).sum())
        p = (2 * min(b_lo, b_hi) + 1) / (len(d) + 1)
        out[name] = {"delta": point, "lo": float(lo), "hi": float(hi),
                     "p": float(min(p, 1.0)), "n_boot": int(len(d))}
    return out


def holm(items: list[tuple[str, float]]) -> dict[str, float]:
    """items: (etiket, p). Doner: etiket -> duzeltilmis p."""
    s = sorted(items, key=lambda t: t[1])
    m = len(s)
    adj, prev = {}, 0.0
    for i, (k, p) in enumerate(s):
        v = min(1.0, (m - i) * p)
        prev = max(prev, v)
        adj[k] = prev
    return adj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--classifiers", nargs="*",
                    default=["xresnet1d50", "inceptiontime"])
    args = ap.parse_args()

    pdir = Path(RESULTS_DIR) / "predictions"

    def load(cname: str, tag: str):
        p = pdir / f"{args.gen}__{cname}__{tag}.npz"
        if not p.exists():
            return None
        d = np.load(p)
        return d["y_true"].astype(int), d["y_prob"]

    print("=" * 78)
    print(f"LEAD-DM | Eslesmis bootstrap   {args.dataset}   B={B}  seed={SEED}")
    print("=" * 78)

    rows, pvals = [], []
    for cname in args.classifiers:
        base = load(cname, "base")
        if base is None:
            print(f"\n[atlandi] {cname}: base tahmini yok")
            continue
        yt, pbase = base

        tags = {}
        for t in sorted(p.stem.split("__")[-1] for p in
                        pdir.glob(f"{args.gen}__{cname}__*.npz")):
            if t.startswith(("aug", "ovs")):
                r = load(cname, t)
                if r is not None and len(r[0]) == len(yt):
                    tags[t] = r[1]

        if not tags:
            print(f"\n[atlandi] {cname}: aug/ovs tahmini yok")
            continue
        print(f"\n### {cname}   referans: base ###")
        print(f"    bulunan kosu: {sorted(tags)}")

        pairs = [(t, "base", tags[t], pbase) for t in sorted(tags)]
        # ayni orandaki aug ile ovs karsilastirmasi
        for a, o in itertools.product([t for t in tags if t.startswith("aug")],
                                      [t for t in tags if t.startswith("ovs")]):
            if a[3:] == o[3:]:
                pairs.append((a, o, tags[a], tags[o]))

        for ta, tb, pa, pb in pairs:
            res = paired(yt, pa, pb)
            print(f"\n  {ta} eksi {tb}")
            for k in METRICS:
                r = res[k]
                star = "" if r["lo"] <= 0 <= r["hi"] else "  *"
                print(f"    {k:11} {r['delta']:+7.3f}  "
                      f"[{r['lo']:+7.3f}, {r['hi']:+7.3f}]  p={r['p']:.4f}{star}")
                lbl = f"{cname}|{ta}-{tb}|{k}"
                pvals.append((lbl, r["p"], k))
                rows.append({"classifier": cname, "a": ta, "b": tb,
                             "metric": k, "delta": r["delta"],
                             "lo": r["lo"], "hi": r["hi"], "p_raw": r["p"]})

    if not rows:
        print("\nkarsilastirilacak kosu bulunamadi"); return

    # Holm, her metrik icin ayri aile
    for k in METRICS:
        fam = [(l, p) for l, p, m in pvals if m == k]
        adj = holm(fam)
        for r in rows:
            lbl = f"{r['classifier']}|{r['a']}-{r['b']}|{r['metric']}"
            if r["metric"] == k and lbl in adj:
                r["p_holm"] = adj[lbl]
                r["family_n"] = len(fam)

    df = pd.DataFrame(rows)
    print("\n" + "=" * 78)
    print("HOLM DUZELTMESI SONRASI (her metrik ayri aile)")
    print("=" * 78)
    sig = df[df["p_holm"] < 0.05]
    if len(sig):
        print(sig[["classifier", "a", "b", "metric", "delta",
                   "p_raw", "p_holm"]].to_string(index=False))
    else:
        print("  hicbir karsilastirma Holm sonrasi 0.05 esigini gecmiyor")

    out = RESULTS_DIR / f"AUG_PAIRED_{args.gen}.xlsx"
    df.to_excel(out, index=False)
    (RESULTS_DIR / f"AUG_PAIRED_{args.gen}.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nyazildi: {out.name}")

    # ----- sinif bazli duyarlilik, PPV, F1  (Hakem 1 #1) -----
    classes = DATASET_CLASSES[args.dataset]
    prows = []
    rng = np.random.default_rng(SEED)
    for cname in args.classifiers:
        base = load(cname, "base")
        if base is None:
            continue
        yt, pbase = base
        best = None
        for t in sorted(pdir.glob(f"{args.gen}__{cname}__aug*.npz")):
            tag = t.stem.split("__")[-1]
            r = load(cname, tag)
            if r is None or len(r[0]) != len(yt):
                continue
            s = macro_f1(yt, r[1])
            if best is None or s > best[1]:
                best = (tag, s, r[1])
        series = [("base", pbase)] + ([(best[0], best[2])] if best else [])
        draws = [rng.integers(0, len(yt), len(yt)) for _ in range(B)]
        for tag, prob in series:
            pred = (prob >= 0.5).astype(int)
            for j, cl in enumerate(classes):
                tp = int(((pred[:, j] == 1) & (yt[:, j] == 1)).sum())
                fp = int(((pred[:, j] == 1) & (yt[:, j] == 0)).sum())
                fn = int(((pred[:, j] == 0) & (yt[:, j] == 1)).sum())
                sen = 100.0 * tp / max(tp + fn, 1)
                ppv = 100.0 * tp / max(tp + fp, 1)
                f1 = 0.0 if sen + ppv == 0 else 2 * sen * ppv / (sen + ppv)
                bs, bp, bf = [], [], []
                for idx in draws:
                    y, q = yt[idx, j], pred[idx, j]
                    a = int(((q == 1) & (y == 1)).sum())
                    b_ = int(((q == 1) & (y == 0)).sum())
                    c = int(((q == 0) & (y == 1)).sum())
                    if a + c == 0:
                        continue
                    s1 = 100.0 * a / (a + c)
                    p1 = 100.0 * a / max(a + b_, 1)
                    bs.append(s1); bp.append(p1)
                    bf.append(0.0 if s1 + p1 == 0 else 2 * s1 * p1 / (s1 + p1))
                q = lambda v: np.percentile(v, [2.5, 97.5]) if v else [np.nan] * 2
                qs, qp, qf = q(bs), q(bp), q(bf)
                prows.append({"classifier": cname, "run": tag, "class": cl,
                              "n_pos": int(yt[:, j].sum()),
                              "sens": sen, "sens_lo": qs[0], "sens_hi": qs[1],
                              "ppv": ppv, "ppv_lo": qp[0], "ppv_hi": qp[1],
                              "f1": f1, "f1_lo": qf[0], "f1_hi": qf[1]})

    if prows:
        dp = pd.DataFrame(prows)
        print("\n" + "=" * 78)
        print("SINIF BAZLI DUYARLILIK, PPV, F1   (%95 bootstrap)")
        print("=" * 78)
        for cname in dp["classifier"].unique():
            sub = dp[dp["classifier"] == cname]
            print(f"\n### {cname} ###")
            for run in sub["run"].unique():
                print(f"  -- {run} --")
                for _, r in sub[sub["run"] == run].iterrows():
                    print(f"    {r['class']:6} n={r['n_pos']:5.0f}  "
                          f"sens {r['sens']:6.2f} [{r['sens_lo']:6.2f},"
                          f"{r['sens_hi']:6.2f}]  "
                          f"PPV {r['ppv']:6.2f} [{r['ppv_lo']:6.2f},"
                          f"{r['ppv_hi']:6.2f}]  "
                          f"F1 {r['f1']:6.2f} [{r['f1_lo']:6.2f},"
                          f"{r['f1_hi']:6.2f}]")
        o2 = RESULTS_DIR / f"PERCLASS_{args.gen}.xlsx"
        dp.to_excel(o2, index=False)
        print(f"\nyazildi: {o2.name}")


if __name__ == "__main__":
    main()
