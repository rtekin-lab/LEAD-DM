#!/usr/bin/env python
"""
LEAD-DM | Gizlilik denetimi: ezberleme ve uyelik cikarimi

NEDEN
-----
Hakem 1 #4 ve Hakem 2 #4, uretilen kayitlarin egitim verisini ezberleyip
ezberlemedigini soruyor. Sentetik EKG'nin amaci paylasilabilir veri uretmekse,
uretilen bir kaydin bir egitim hastasinin kopyasi olmadigi gosterilmelidir.

NE OLCULUYOR
------------
1. EN YAKIN KOMSU UZAKLIGI
   Her uretilen kayit icin en yakin EGITIM kaydina uzaklik. Ezberleme olsaydi
   bu dagilim sifira yaslanirdi. Tek basina anlamsizdir; karsilastirma
   gerekir:
     - gercek TEST kayitlarinin en yakin egitim kaydina uzakligi
       (ezberleme ICERMEYEN dogal taban cizgisi)
   Uretilen kayitlarin dagilimi bu taban cizgisinden DAHA YAKIN degilse,
   ezberleme kanitina rastlanmamis demektir.

2. UYELIK CIKARIMI
   Bir sald1rgan, elindeki gercek kaydin egitim kumesinde olup olmadigini
   uretilen kayitlara bakarak anlayabilir mi? Her gercek kayit icin en yakin
   URETILEN kayda uzaklik hesaplanir ve bu uzakligin egitim uyeligini ne kadar
   ayirt ettigi AUC ile olculur. 0.5 = ayirt edemiyor.

   AUC'nin yonu onemli: uyelik sizintisi, egitim kayitlarinin uretilenlere
   DAHA YAKIN olmasi demektir, yani negatif uzaklikla pozitif AUC.

UZAY SECIMI
-----------
Ham sinyalde en yakin komsu, 12x1000 boyutta ve on binlerce kayitla pahali.
Betik iki uzayda birden calisir:
  - ozellik uzayi: makalede CS/DR icin kullanilan _features ile ayni
  - ham sinyal: rastgele bir altkume uzerinde, ozellik uzayinin yanilticilik
    yapmadigini dogrulamak icin
Ikisi ayni sonucu vermezse rapor edilmelidir.

KULLANIM
    python privacy_check.py --dataset ptbxl --gen ptbxl__M2_final__gall1.25
    python privacy_check.py --dataset cpsc2018 --gen cpsc2018__M2_final__gall1.0
    python privacy_check.py --dataset chapman --gen chapman__M2_final__gall1.0
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score

from lead_dm.config import RESULTS_DIR
from metrics import h5_gather, load_real, load_gen, _features
from check_duplicates import duplicate_audit


def nn_dist(query: np.ndarray, base: np.ndarray, drop_self: bool = False):
    """Her query satiri icin base icindeki en yakin komsuya oklid uzakligi."""
    k = 2 if drop_self else 1
    nn = NearestNeighbors(n_neighbors=k, algorithm="auto").fit(base)
    d, _ = nn.kneighbors(query)
    return d[:, -1] if drop_self else d[:, 0]


def summarise(name: str, d: np.ndarray) -> dict:
    q = np.percentile(d, [1, 5, 25, 50, 75])
    print(f"  {name:28} n={len(d):6d}  ort={d.mean():8.4f}  "
          f"ortanca={q[3]:8.4f}  %1={q[0]:8.4f}  min={d.min():8.4f}")
    return {"name": name, "n": int(len(d)), "mean": float(d.mean()),
            "p1": float(q[0]), "p5": float(q[1]), "median": float(q[3]),
            "min": float(d.min())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ptbxl")
    ap.add_argument("--gen", required=True)
    ap.add_argument("--n-raw", type=int, default=1500,
                    help="ham sinyal kontrolunde kullanilacak kayit sayisi")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-twin", action="store_true",
                    help="egitim/dogrulama tarafinda birebir esi olan TEST "
                         "kayitlarini disla (Ek Tablo S18 duyarlilik analizi)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    print("=" * 74)
    print(f"LEAD-DM | Gizlilik denetimi   veri seti: {args.dataset}")
    print("=" * 74)

    fr, mr, lr, _ = load_real(args.dataset)
    fg, mg, lg, ig = load_gen(args.gen)
    sp = mr["split"].astype(str).to_numpy()
    i_tr = np.where(sp == "train")[0]
    i_te = np.where(sp == "test")[0]
    # --no-twin: i_te'yi burada suzmek yeterli. F_te, d_te, d_te_g, oran ve
    # uyelik AUC'sinin hepsi i_te'den turuyor, bu yuzden tek filtre noktasi
    # tum zinciri kapsiyor. Egitim tarafi kasten dokunulmadan birakiliyor:
    # soru, GERCEK TEST kaydinin egitimde ikizi olup olmadigi.
    if args.no_twin:
        _, _, leaked, _ = duplicate_audit(args.dataset)
        before = len(i_te)
        i_te = i_te[np.array([i not in leaked for i in i_te])]
        print(f"[--no-twin] test kaydi {before} -> {len(i_te)} "
              f"({before - len(i_te)} ikiz cikarildi)")
        if len(i_te) == before:
            print("[--no-twin] bu veri setinde bolmeler arasi kopya yok")

    print(f"gercek egitim: {len(i_tr)}   gercek test: {len(i_te)}   "
          f"uretilen: {len(ig)}")

    # ---------- ozellik uzayi ----------
    print("\n[1] Ozellik uzayi (CS/DR ile ayni gosterim)")
    F_tr = _features(h5_gather(fr["signals"], i_tr))
    F_te = _features(h5_gather(fr["signals"], i_te))
    F_g = _features(h5_gather(fg["signals"], ig))
    # olcekleme: egitim istatistiklerine gore, sizinti olmasin diye
    mu, sd = F_tr.mean(0), F_tr.std(0) + 1e-8
    F_tr, F_te, F_g = (F_tr - mu) / sd, (F_te - mu) / sd, (F_g - mu) / sd

    rows = []
    print("\n  En yakin EGITIM kaydina uzaklik:")
    d_g = nn_dist(F_g, F_tr)
    d_te = nn_dist(F_te, F_tr)
    d_tr = nn_dist(F_tr, F_tr, drop_self=True)
    rows.append(summarise("uretilen -> egitim", d_g))
    rows.append(summarise("gercek test -> egitim", d_te))
    rows.append(summarise("gercek egitim -> egitim", d_tr))
    ratio = float(np.median(d_g) / np.median(d_te))
    print(f"\n  ortanca orani (uretilen / gercek test) = {ratio:.3f}")
    print("  1'in altinda ve belirgin dusukse ezberleme suphesi, "
          "1 civarinda ise kanit yok")

    print("\n  Uyelik cikarimi (gercek kayitlarin uretilenlere uzakligi):")
    d_tr_g = nn_dist(F_tr, F_g)
    d_te_g = nn_dist(F_te, F_g)
    y = np.r_[np.ones(len(d_tr_g)), np.zeros(len(d_te_g))]
    s = -np.r_[d_tr_g, d_te_g]          # yakin olmak uyelik lehine
    auc = float(roc_auc_score(y, s))
    print(f"    egitim ortanca {np.median(d_tr_g):.4f}   "
          f"test ortanca {np.median(d_te_g):.4f}")
    print(f"    AUC = {auc:.4f}   (0.5 = ayirt edilemiyor)")

    # ---------- ham sinyal kontrolu ----------
    print("\n[2] Ham sinyal kontrolu (altkume)")
    n = min(args.n_raw, len(i_tr), len(i_te), len(ig))
    s_tr = np.sort(rng.choice(i_tr, n, replace=False))
    s_te = np.sort(rng.choice(i_te, n, replace=False))
    s_g = np.sort(rng.choice(ig, n, replace=False))
    R_tr = h5_gather(fr["signals"], s_tr).reshape(n, -1)
    R_te = h5_gather(fr["signals"], s_te).reshape(n, -1)
    G = h5_gather(fg["signals"], s_g).reshape(n, -1)
    rd_g = nn_dist(G, R_tr)
    rd_te = nn_dist(R_te, R_tr)
    rows.append(summarise("ham: uretilen -> egitim", rd_g))
    rows.append(summarise("ham: gercek test -> egitim", rd_te))
    raw_ratio = float(np.median(rd_g) / np.median(rd_te))
    print(f"\n  ortanca orani (ham) = {raw_ratio:.3f}")
    raw_auc = float(roc_auc_score(
        np.r_[np.ones(n), np.zeros(n)],
        -np.r_[nn_dist(R_tr, G), nn_dist(R_te, G)]))
    print(f"  ham uyelik AUC = {raw_auc:.4f}")

    fr.close(); fg.close()

    out = {"dataset": args.dataset, "gen": args.gen,
           "n_train": int(len(i_tr)), "n_test": int(len(i_te)),
           "n_gen": int(len(ig)), "feature_ratio": ratio,
           "feature_membership_auc": auc, "raw_n": int(n),
           "raw_ratio": raw_ratio, "raw_membership_auc": raw_auc,
           "distributions": rows}
    suffix = "_notwin" if args.no_twin else ""
    out["no_twin"] = bool(args.no_twin)
    p = RESULTS_DIR / f"PRIVACY_{args.gen}{suffix}.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_excel(
        RESULTS_DIR / f"PRIVACY_{args.gen}{suffix}.xlsx", index=False)
    print(f"\nyazildi: results/PRIVACY_{args.gen}{suffix}.json ve .xlsx")


if __name__ == "__main__":
    main()
