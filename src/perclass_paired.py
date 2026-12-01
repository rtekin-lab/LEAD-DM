#!/usr/bin/env python
"""
LEAD-DM | Sinif bazli eslesmis bootstrap  (Hakem 1 #1)

NEDEN
-----
PERCLASS_ptbxl.xlsx her kosunun KENDI araligini veriyor. Iki kosu arasindaki
farkin araligini vermiyor. Bulunan en ilginc desen su:

    InceptionTime, HYP (n=255):  duyarlilik 44.31 -> 54.51   (+10.20)
    xresnet1d50,   HYP (n=255):  duyarlilik 42.75 -> 45.49   (+2.74)

Yani artirma, en nadir sinifta duyarliligi yukseltiyor gibi gorunuyor. Bunu
iddia edebilmek icin ayni yeniden ornekleme uzerinde iki modeli birlikte olcen
eslesmis bootstrap gerekir.

Olculen: her sinif icin duyarlilik, PPV ve F1 farki, %95 eslesmis aralik,
Phipson-Smyth p, ve her metrik icin ayri Holm ailesi.

Model yeniden egitilmez.

KULLANIM
    python perclass_paired.py --dataset ptbxl --gen ptbxl__M2_final__gall1.25
    python perclass_paired.py --dataset ptbxl --gen ptbxl__M2_final__gall1.25 \
        --runs xresnet1d50:aug0.25 inceptiontime:aug0.5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lead_dm.config import DATASET_CLASSES, RESULTS_DIR

B = 2000
SEED = 0


def cell(y: np.ndarray, q: np.ndarray) -> tuple[float, float, float]:
    """Tek sinif icin duyarlilik, PPV, F1 (yuzde)."""
    tp = float(((q == 1) & (y == 1)).sum())
    fp = float(((q == 1) & (y == 0)).sum())
    fn = float(((q == 0) & (y == 1)).sum())
    sen = 100.0 * tp / (tp + fn) if tp + fn else float("nan")
    ppv = 100.0 * tp / (tp + fp) if tp + fp else 0.0
    f1 = 0.0 if (sen != sen or sen + ppv == 0) else 2 * sen * ppv / (sen + ppv)
    return sen, ppv, f1


def holm(items: list[tuple[str, float]]) -> dict[str, float]:
    s = sorted(items, key=lambda t: t[1])
    m, adj, prev = len(s), {}, 0.0
    for i, (k, p) in enumerate(s):
        prev = max(prev, min(1.0, (m - i) * p))
        adj[k] = prev
    return adj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--classifiers", nargs="*",
                    default=["xresnet1d50", "inceptiontime"],
                    help="Taranacak siniflandiricilar. Tahmini bulunmayanlar "
                         "sessizce atlanir.")
    ap.add_argument("--runs", nargs="*", default=None,
                    help="siniflandirici:kosu  cifti. Verilmezse makro F1'i "
                         "en yuksek aug kosusu secilir.")
    args = ap.parse_args()

    pdir = Path(RESULTS_DIR) / "predictions"
    classes = DATASET_CLASSES[args.dataset]

    def load(cname: str, tag: str):
        p = pdir / f"{args.gen}__{cname}__{tag}.npz"
        if not p.exists():
            return None
        d = np.load(p)
        return d["y_true"].astype(int), d["y_prob"]

    pairs: list[tuple[str, str]] = []
    if args.runs:
        for spec in args.runs:
            c, _, t = spec.partition(":")
            pairs.append((c, t))
    else:
        from sklearn.metrics import f1_score
        for cname in args.classifiers:
            b = load(cname, "base")
            if b is None:
                continue
            best = None
            for p in sorted(pdir.glob(f"{args.gen}__{cname}__aug*.npz")):
                tag = p.stem.split("__")[-1]
                r = load(cname, tag)
                if r is None or len(r[0]) != len(b[0]):
                    continue
                s = f1_score(r[0], (r[1] >= 0.5).astype(int),
                             average="macro", zero_division=0)
                if best is None or s > best[1]:
                    best = (tag, s)
            if best:
                pairs.append((cname, best[0]))

    print("=" * 86)
    print(f"LEAD-DM | Sinif bazli eslesmis bootstrap   {args.dataset}   "
          f"B={B}  seed={SEED}")
    print("=" * 86)

    rows, pv = [], []
    for cname, tag in pairs:
        b = load(cname, "base")
        a = load(cname, tag)
        if b is None or a is None or len(b[0]) != len(a[0]):
            print(f"\n[atlandi] {cname} / {tag}: tahmin yok veya satir uyusmaz")
            continue
        yt, pb = b
        _, pa = a
        qa = (pa >= 0.5).astype(int)
        qb = (pb >= 0.5).astype(int)

        rng = np.random.default_rng(SEED)
        draws = [rng.integers(0, len(yt), len(yt)) for _ in range(B)]

        print(f"\n### {cname}   {tag} eksi base ###")
        print(f"{'sinif':7}{'n':>6}  {'metrik':6} "
              f"{'taban':>8}{'artirma':>9}{'fark':>9}   {'%95 aralik':>20}"
              f"   {'p':>8}")
        for j, cl in enumerate(classes):
            y = yt[:, j]
            base_v = cell(y, qb[:, j])
            aug_v = cell(y, qa[:, j])
            acc = {0: [], 1: [], 2: []}
            for idx in draws:
                yy = y[idx]
                if yy.sum() == 0:
                    continue
                bv = cell(yy, qb[idx, j])
                av = cell(yy, qa[idx, j])
                for k in range(3):
                    d = av[k] - bv[k]
                    if d == d:
                        acc[k].append(d)
            for k, mname in enumerate(("sens", "PPV", "F1")):
                d = np.asarray(acc[k])
                lo, hi = np.percentile(d, [2.5, 97.5])
                p = (2 * min(int((d <= 0).sum()), int((d >= 0).sum())) + 1) \
                    / (len(d) + 1)
                p = min(p, 1.0)
                star = "" if lo <= 0 <= hi else "  *"
                print(f"{cl:7}{int(y.sum()):6}  {mname:6} "
                      f"{base_v[k]:8.2f}{aug_v[k]:9.2f}"
                      f"{aug_v[k]-base_v[k]:+9.2f}   "
                      f"[{lo:+8.2f}, {hi:+8.2f}]   {p:8.4f}{star}")
                lbl = f"{cname}|{cl}|{mname}"
                pv.append((lbl, p, mname))
                rows.append({"classifier": cname, "run": tag, "class": cl,
                             "n_pos": int(y.sum()), "metric": mname,
                             "base": base_v[k], "aug": aug_v[k],
                             "delta": aug_v[k] - base_v[k],
                             "lo": float(lo), "hi": float(hi), "p_raw": p})

    if not rows:
        print("\nkarsilastirilacak kosu bulunamadi")
        return

    for mname in ("sens", "PPV", "F1"):
        fam = [(l, p) for l, p, m in pv if m == mname]
        adj = holm(fam)
        for r in rows:
            lbl = f"{r['classifier']}|{r['class']}|{r['metric']}"
            if r["metric"] == mname and lbl in adj:
                r["p_holm"] = adj[lbl]
                r["family_n"] = len(fam)

    df = pd.DataFrame(rows)
    print("\n" + "=" * 86)
    print("HOLM SONRASI AYAKTA KALANLAR  (her metrik ayri aile)")
    print("=" * 86)
    sig = df[df["p_holm"] < 0.05]
    if len(sig):
        print(sig[["classifier", "class", "n_pos", "metric", "base", "aug",
                   "delta", "p_raw", "p_holm"]].to_string(index=False))
    else:
        print("  hicbir sinif bazli fark Holm sonrasi 0.05 esigini gecmiyor")

    out = RESULTS_DIR / f"PERCLASS_PAIRED_{args.gen}.xlsx"
    df.to_excel(out, index=False)
    (RESULTS_DIR / f"PERCLASS_PAIRED_{args.gen}.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nyazildi: {out.name}")


if __name__ == "__main__":
    main()
