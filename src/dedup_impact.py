#!/usr/bin/env python
"""
LEAD-DM | Bolmeler arasi kopyalarin siniflandirici sonuclarina etkisi

NEDEN
-----
check_duplicates.py sunu buldu:

    veri seti    kopya kayit        egitimde ikizi olan TEST kaydi
    PTB-XL       0 / 21053          0 / 2122   (resmi strat_fold, hasta duzeyi)
    CPSC2018     501 / 6796 (%7.4)  45 / 679   (%6.6)
    Chapman      28 / 10621 (%0.3)  2 / 1062   (%0.19)

Kopyalar veri setlerinin ozelligi. Ancak bu kopyalarin egitim ile test arasina
dagilmasi, CPSC2018 ve Chapman icin BIZIM kayit duzeyi rastgele bolmemizin
sonucudur; PTB-XL resmi hasta duzeyi katlamayi kullandigi icin etkilenmemistir.

Soru su: bu sizinti raporlanan sayilari ne kadar sisiriyor? Betik, egitimde
ikizi bulunan test kayitlarini test kumesinden cikarip metrikleri YENIDEN
EGITMEDEN yeniden hesaplar. Mevcut tahmin dosyalari yeterlidir.

KAPSAM
------
Gercek test kumesi uzerinde calisan protokoller: taban (R->R) ve cesitlilik
(G-Train -> R-Test). Aslilik protokolu sentetik test kumesi kullandigi icin
burada ele alinmaz, ayrica degerlendirilmelidir.

KULLANIM
    python dedup_impact.py --dataset cpsc2018 --gen cpsc2018__M2_final__gall1.0
    python dedup_impact.py --dataset chapman  --gen chapman__M2_final__gall1.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from lead_dm.config import RESULTS_DIR
from metrics import h5_gather, load_real


def digest(block: np.ndarray) -> list[str]:
    b = np.ascontiguousarray(block.astype(np.float32))
    return [hashlib.blake2b(b[i].tobytes(), digest_size=16).hexdigest()
            for i in range(len(b))]


def metrics(yt: np.ndarray, yp: np.ndarray) -> dict:
    pred = (yp >= 0.5).astype(int)
    auc = [roc_auc_score(yt[:, j], yp[:, j]) for j in range(yt.shape[1])
           if 0 < yt[:, j].sum() < len(yt)]
    return {"subset_acc": float((pred == yt).all(1).mean() * 100),
            "F1": float(f1_score(yt, pred, average="macro",
                                 zero_division=0) * 100),
            "AUC": float(np.mean(auc) * 100) if auc else float("nan")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--classifiers", nargs="*",
                    default=["xresnet1d50", "inceptiontime"])
    ap.add_argument("--chunk", type=int, default=2000)
    args = ap.parse_args()

    f, meta, labels, _ = load_real(args.dataset)
    sp = meta["split"].astype(str).to_numpy()
    n = len(meta)
    print("=" * 72)
    print(f"LEAD-DM | Kopya etkisi   veri seti: {args.dataset}")
    print("=" * 72)

    h = []
    for s in range(0, n, args.chunk):
        idx = np.arange(s, min(s + args.chunk, n))
        h.extend(digest(h5_gather(f["signals"], idx)))
    f.close()
    h = np.array(h)

    groups = defaultdict(list)
    for i, k in enumerate(h):
        groups[k].append(i)

    # egitim/dogrulama kumesinde ikizi olan test kayitlari
    leaked = set()
    for v in groups.values():
        if len(v) < 2:
            continue
        s = set(sp[v])
        if "test" in s and ({"train", "val"} & s):
            leaked.update(i for i in v if sp[i] == "test")

    test_idx = np.where(sp == "test")[0]          # load_real ile ayni sira
    mask = np.array([i not in leaked for i in test_idx])
    print(f"test kaydi: {len(test_idx)}   sizintili: {int((~mask).sum())} "
          f"({100.0*(~mask).sum()/len(test_idx):.2f}%)")
    if mask.all():
        print("sizinti yok, karsilastirma gerekmiyor"); return

    pd_dir = Path(RESULTS_DIR) / "predictions"
    rows = []
    for cname in args.classifiers:
        for prot in ("base", "div"):
            p = pd_dir / f"{args.gen}__{cname}__{prot}.npz"
            if not p.exists():
                print(f"  [atlandi] {p.name}")
                continue
            d = np.load(p)
            yt, yp = d["y_true"].astype(int), d["y_prob"]
            if len(yt) != len(test_idx):
                print(f"  [!] {p.name}: {len(yt)} satir, test {len(test_idx)}; "
                      f"sira eslesmiyor, atlandi")
                continue
            full, cut = metrics(yt, yp), metrics(yt[mask], yp[mask])
            print(f"\n  {cname} / {prot}")
            for k in ("subset_acc", "F1", "AUC"):
                print(f"    {k:11} tum {full[k]:7.3f}   "
                      f"sizintisiz {cut[k]:7.3f}   fark {cut[k]-full[k]:+7.3f}")
            rows.append({"classifier": cname, "protocol": prot,
                         **{f"full_{k}": full[k] for k in full},
                         **{f"dedup_{k}": cut[k] for k in cut},
                         **{f"delta_{k}": cut[k] - full[k] for k in cut}})

    if rows:
        out = RESULTS_DIR / f"DEDUP_IMPACT_{args.dataset}.xlsx"
        pd.DataFrame(rows).to_excel(out, index=False)
        (RESULTS_DIR / f"DEDUP_IMPACT_{args.dataset}.json").write_text(
            json.dumps({"dataset": args.dataset,
                        "n_test": int(len(test_idx)),
                        "n_leaked": int((~mask).sum()),
                        "rows": rows}, indent=2), encoding="utf-8")
        print(f"\nyazildi: {out.name}")


if __name__ == "__main__":
    main()
