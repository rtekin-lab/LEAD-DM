#!/usr/bin/env python3
"""
LEAD-DM | Tablo 2 (negatif kontroller) icin eslenmis bootstrap araliklari.

Her maskeli kosulun referans kosudan (gall1.0) farkini, ayni degerlendirme
kayitlari uzerinde eslenmis bootstrap ile raporlar. Makalenin baska
yerlerinde kullanilan yontemle ayni: 2000 yeniden orneklem, Holm-Bonferroni.

Tablo 2'nin dort sutununu da kapsar:
  * yas MAE (yil)      -> 605 uretilmis test kaydi  (predictions/physio__*__gen.npz)
  * cinsiyet AUC       -> 605 uretilmis test kaydi  (ayni dosya)
  * tani sadakat AUC   -> 605 uretilmis test kaydi  (predictions/*__fid.npz)
  * tani cesitlilik F1 -> 2122 gercek test kaydi    (predictions/*__div.npz)

Eslestirme: bes senaryonun y_true dizileri birebir ayni oldugundan (betik
bunu dogrular) her bootstrap yinelemesinde ayni indeks kumesi tum
senaryolara uygulanir. Fark dagilimi boylece eslenmis olur.

Kullanim:
    python negctrl_paired.py --pred results/predictions --out results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, f1_score

REF = "gall1.0"
SCENARIOS = ["no_age", "no_sex", "only_dl", "only_psi"]
LABEL = {"no_age": "age", "no_sex": "sex",
         "only_dl": "age + sex", "only_psi": "diagnosis"}
STEM = "ptbxl__M2_final__{sc}__n6000__xresnet1d50__{kind}.npz"
PHYSIO = "physio__ptbxl__M2_final__{sc}__n6000__gen.npz"


def load(pred: Path, sc: str, kind: str):
    f = pred / STEM.format(sc=sc, kind=kind)
    if not f.exists():
        raise SystemExit(f"[negctrl_paired] dosya yok: {f}")
    z = np.load(f)
    return z["y_true"], z["y_prob"]


def load_physio(pred: Path, sc: str):
    f = pred / PHYSIO.format(sc=sc)
    if not f.exists():
        raise SystemExit(f"[negctrl_paired] dosya yok: {f}")
    z = np.load(f)
    return z["age_true"], z["age_pred"], z["sex_true"], z["sex_prob"]


def age_mae(at, ap_):
    return float(np.abs(at - ap_).mean())


def sex_auc(st, sp):
    if not (0 < st.sum() < len(st)):
        return np.nan
    return roc_auc_score(st, sp) * 100


def run_physio(pred: Path, which: str, n_boot: int, seed: int):
    """which: 'age' (MAE, yil) veya 'sex' (AUC, %)."""
    at_ref, ap_ref, st_ref, sp_ref = load_physio(pred, REF)
    data = {}
    for sc in SCENARIOS:
        at, ap_, st, sp = load_physio(pred, sc)
        if not (np.array_equal(at, at_ref) and np.array_equal(st, st_ref)):
            raise SystemExit(
                f"[negctrl_paired] physio {sc}: hedef dizisi referanstan "
                f"farkli; eslenmis bootstrap gecersiz olurdu.")
        data[sc] = (ap_, sp)
    n = len(at_ref)
    if which == "age":
        base_fn = lambda idx: age_mae(at_ref[idx], ap_ref[idx])
        sc_fn = lambda sc, idx: age_mae(at_ref[idx], data[sc][0][idx])
    else:
        base_fn = lambda idx: sex_auc(st_ref[idx], sp_ref[idx])
        sc_fn = lambda sc, idx: sex_auc(st_ref[idx], data[sc][1][idx])
    full = np.arange(n)
    point = {sc: sc_fn(sc, full) - base_fn(full) for sc in SCENARIOS}

    rng = np.random.default_rng(seed)
    draws = {sc: [] for sc in SCENARIOS}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        b = base_fn(idx)
        for sc in SCENARIOS:
            draws[sc].append(sc_fn(sc, idx) - b)

    out, praw = {}, []
    for sc in SCENARIOS:
        d = np.asarray(draws[sc], float); d = d[~np.isnan(d)]
        lo, hi = np.percentile(d, [2.5, 97.5])
        frac = min((d <= 0).mean(), (d >= 0).mean())
        pv = min(1.0, 2 * max(frac, 1.0 / (len(d) + 1)))
        out[sc] = {"delta": point[sc], "lo": lo, "hi": hi,
                   "p_raw": pv, "n_boot": int(len(d))}
        praw.append(pv)
    return out, praw, n


def macro_auc(y, p):
    # Bootstrap orneginde tek sinifli kolon olabilir; o kolon atlanir.
    cols = [j for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
    if not cols:
        return np.nan
    return roc_auc_score(y[:, cols], p[:, cols], average="macro") * 100


def macro_f1(y, p):
    return f1_score(y, (p >= 0.5).astype(int), average="macro",
                    zero_division=0) * 100


def holm(pvals):
    """Holm-Bonferroni; girdi sirasinda duzeltilmis p dondurur."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, float)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, (m - i) * pvals[idx])
        adj[idx] = min(1.0, run)
    return adj


def run_column(pred: Path, kind: str, metric, n_boot: int, seed: int):
    yt_ref, yp_ref = load(pred, REF, kind)
    probs = {}
    for sc in SCENARIOS:
        yt, yp = load(pred, sc, kind)
        if not np.array_equal(yt, yt_ref):
            raise SystemExit(
                f"[negctrl_paired] {kind}: {sc} etiket dizisi referanstan "
                f"farkli; eslenmis bootstrap gecersiz olurdu.")
        probs[sc] = yp
    n = len(yt_ref)
    point = {sc: metric(yt_ref, probs[sc]) - metric(yt_ref, yp_ref)
             for sc in SCENARIOS}

    rng = np.random.default_rng(seed)
    draws = {sc: [] for sc in SCENARIOS}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        y = yt_ref[idx]
        base = metric(y, yp_ref[idx])
        for sc in SCENARIOS:
            draws[sc].append(metric(y, probs[sc][idx]) - base)

    out = {}
    praw = []
    for sc in SCENARIOS:
        d = np.asarray(draws[sc], float)
        d = d[~np.isnan(d)]
        lo, hi = np.percentile(d, [2.5, 97.5])
        # Iki yonlu bootstrap p: sifirin dagilimdaki konumu.
        frac = min((d <= 0).mean(), (d >= 0).mean())
        p = min(1.0, 2 * max(frac, 1.0 / (len(d) + 1)))
        out[sc] = {"delta": point[sc], "lo": lo, "hi": hi,
                   "p_raw": p, "n_boot": int(len(d))}
        praw.append(p)
    return out, praw, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="results/predictions")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    pred = Path(a.pred)

    cols = [("age", "Age MAE (years)", None),
            ("sex", "Sex AUC (%)", None),
            ("fid", "Dx fidelity AUC (%)", macro_auc),
            ("div", "Dx diversity F1 (%)", macro_f1)]
    results, allp, keys = {}, [], []
    for kind, title, metric in cols:
        if kind in ("age", "sex"):
            res, praw, n = run_physio(pred, kind, a.n_boot, a.seed)
        else:
            res, praw, n = run_column(pred, kind, metric, a.n_boot, a.seed)
        results[kind] = {"title": title, "n_records": n, "rows": res}
        for sc in SCENARIOS:
            allp.append(res[sc]["p_raw"])
            keys.append((kind, sc))

    # Holm, Tablo 2'nin sekiz farki tek aile sayilarak uygulanir.
    adj = holm(np.asarray(allp))
    for (kind, sc), q in zip(keys, adj):
        results[kind]["rows"][sc]["p_holm"] = float(q)
    for kind, _, _ in cols:
        results[kind]["family_n"] = len(allp)

    print("=" * 74)
    print(f"Tablo 2 eslenmis bootstrap ({a.n_boot} yeniden orneklem, "
          f"tohum {a.seed}, Holm ailesi {len(allp)})")
    print("=" * 74)
    for kind, title, _ in cols:
        blk = results[kind]
        print(f"\n{title}   n = {blk['n_records']}")
        for sc in SCENARIOS:
            r = blk["rows"][sc]
            star = "*" if r["p_holm"] < 0.05 else " "
            print(f"  {LABEL[sc]:<12s} {r['delta']:+7.2f} "
                  f"[{r['lo']:+6.2f}, {r['hi']:+6.2f}]{star}  "
                  f"p_raw={r['p_raw']:.4f}  p_holm={r['p_holm']:.4f}")

    outp = Path(a.out) / "NEGCTRL_PAIRED_ptbxl__M2_final.json"
    outp.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nyazildi: {outp}")


if __name__ == "__main__":
    main()
