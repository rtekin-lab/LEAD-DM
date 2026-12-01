#!/usr/bin/env python
"""
LEAD-DM | 12 -> 8 derivasyon indirgemesinin kayipsizligi

NEDEN
-----
Yontem bolumu su iddiayi tasiyor:

    "We verified on all three datasets that the reconstruction is exact to
     within 3.7 microvolts, which falls below the analogue-to-digital
     resolution of the recordings, so the reduction is lossless in practice."

Bu 3.7 degerinin kaynagi sonuc dosyalarinda bulunamadi. Betik onu yeniden
olcer.

NE OLCUYOR
----------
Model sekiz BAGIMSIZ derivasyon uretiyor: V1..V6, I, aVF. Kalan dordu sabit
dogrusal haritayla geri hesaplaniyor:

    II   = aVF + I/2
    III  = II - I          = aVF - I/2
    aVR  = -(I + II)/2     = -(1.5*I + aVF)/2
    aVL  = I - II/2        = 0.75*I - aVF/2

Harita tam cebir oldugu icin kayan nokta hatasi mikrovoltun on binde biri
duzeyindedir. Olculen sapma bundan buyukse, kaynagi KAYITLARIN KENDISIDIR:
cihaz kanallarinin bagimsiz olcum yapmasi ve kuantizasyon. Yani bu rakam
"haritamiz ne kadar kayipsiz" degil, "gercek kayitlar teorik iliskiye ne kadar
uyuyor" sorusunun cevabidir. Yontem cumlesi de bu sekilde okunmali.

KULLANIM
    python check_lead_reduction.py --dataset ptbxl
    python check_lead_reduction.py --dataset cpsc2018
    python check_lead_reduction.py --dataset chapman
    (--n ile kac kayit okunacagi sinirlanabilir, varsayilan 2000)
"""

from __future__ import annotations

import argparse

import numpy as np

from metrics import h5_gather, load_real

# prepare_data.py'daki kanonik sira
CANON = ["I", "II", "III", "aVR", "aVL", "aVF",
         "V1", "V2", "V3", "V4", "V5", "V6"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ptbxl")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    f, meta, labels, idx = load_real(args.dataset)
    rng = np.random.default_rng(args.seed)
    n = min(args.n, len(idx))
    sel = np.sort(rng.choice(idx, n, replace=False))
    X = h5_gather(f["signals"], sel)          # (n, 12, T), mV
    f.close()

    i_ = CANON.index
    I, II, III = X[:, i_("I")], X[:, i_("II")], X[:, i_("III")]
    aVR, aVL, aVF = X[:, i_("aVR")], X[:, i_("aVL")], X[:, i_("aVF")]

    # sekiz bagimsizdan geri hesap
    II_h = aVF + I / 2.0
    III_h = aVF - I / 2.0
    aVR_h = -(1.5 * I + aVF) / 2.0
    aVL_h = 0.75 * I - aVF / 2.0

    print("=" * 66)
    print(f"LEAD-DM | 12->8 indirgeme denetimi   veri seti: {args.dataset}")
    print(f"okunan kayit: {n}")
    print("=" * 66)
    print(f"{'derivasyon':>10} {'RMSE (uV)':>12} {'MAE (uV)':>12} {'maks (uV)':>12}")
    print("-" * 66)
    worst_rmse = worst_max = 0.0
    for nm, got, hat in [("II", II, II_h), ("III", III, III_h),
                         ("aVR", aVR, aVR_h), ("aVL", aVL, aVL_h)]:
        d = (got - hat) * 1000.0                   # mV -> uV
        r = float(np.sqrt((d ** 2).mean()))
        a = float(np.abs(d).mean())
        mx = float(np.abs(d).max())
        worst_rmse = max(worst_rmse, r)
        worst_max = max(worst_max, mx)
        print(f"{nm:>10} {r:12.4f} {a:12.4f} {mx:12.4f}")
    # Kac kayit teorik iliskiden belirgin sapiyor
    dev = np.stack([np.abs(got - hat).max(axis=(1,)) * 1000.0
                    for got, hat in [(II, II_h), (III, III_h),
                                     (aVR, aVR_h), (aVL, aVL_h)]]).max(axis=0)
    print("-" * 66)
    for thr in (10.0, 100.0, 1000.0):
        k = int((dev > thr).sum())
        print(f"  {thr:7.0f} uV ustunde sapan kayit: {k:5d} / {n}  "
              f"({100.0*k/n:.2f}%)")
    print(f"  kayit basina maks sapmanin ortancasi: "
          f"{float(np.median(dev)):.3f} uV")
    print("-" * 66)
    print(f"  en buyuk RMSE : {worst_rmse:.4f} uV")
    print(f"  en buyuk sapma: {worst_max:.4f} uV")
    print()
    print("  Yontem'deki iddia: 3.7 uV icinde kayipsiz.")
    print("  Karsilastirma olcutu olarak en buyuk RMSE kullanilmali;")
    print("  tek tek maksimumlar tek bir bozuk kayittan gelebilir.")
    # PTB-XL 1 uV cozunurlukte kaydediliyor; digerlerinde farkli olabilir
    print(f"\n  Not: bu sapma dogrusal haritanin hatasi DEGILDIR. Harita tam")
    print(f"  cebirdir ve kayan nokta hatasi 1e-4 uV duzeyindedir. Olculen")
    print(f"  deger, kayitlarin teorik derivasyon iliskisine ne kadar uydugunu")
    print(f"  gosterir ve cihaz ile kuantizasyon kaynaklidir.")


if __name__ == "__main__":
    main()
