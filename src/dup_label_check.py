#!/usr/bin/env python
"""
LEAD-DM | Kopya gruplarinda etiket ve meta tutarliligi

NEDEN
-----
dedup_impact.py sunu gosterdi: CPSC2018'de egitimde ikizi bulunan 45 test
kaydi, test kumesinin geri kalanindan belirgin olcude DAHA ZOR.

    model / protokol        45 sizintili kayit    kalan 634 kayit
    xresnet / taban         %48.8                 %76.7
    xresnet / cesitlilik    %35.5                 %68.6

Sizinti normalde skoru sisirir. Burada tersi oluyor. Tek makul aciklama,
bayt bayt ayni iki kaydin FARKLI etiketlenmis olmasi. O durumda siniflandirici
ikisini birlikte dogru bilemez ve ezberledigi cevap yanlis olandir.

Bu betik kopya gruplarinda su uc seyi karsilastirir:
    - etiket vektoru        (ayni sinyal, farkli teshis?)
    - yas                   (ayni sinyal, farkli hasta?)
    - cinsiyet

Cikti, hangi aciklamanin dogru oldugunu belirler ve metinde kurulacak cumleyi
degistirir.

KULLANIM
    python dup_label_check.py --dataset cpsc2018
    python dup_label_check.py --dataset chapman
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from lead_dm.config import DATASET_CLASSES, RESULTS_DIR
from metrics import h5_gather, load_real


def digest(block: np.ndarray) -> list[str]:
    b = np.ascontiguousarray(block.astype(np.float32))
    return [hashlib.blake2b(b[i].tobytes(), digest_size=16).hexdigest()
            for i in range(len(b))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--chunk", type=int, default=2000)
    args = ap.parse_args()

    f, meta, labels, _ = load_real(args.dataset)
    sp = meta["split"].astype(str).to_numpy()
    rec = meta["record"].astype(str).to_numpy()
    age = meta["age"].to_numpy() if "age" in meta.columns else None
    sex = meta["sex"].to_numpy() if "sex" in meta.columns else None
    n = len(meta)

    print("=" * 74)
    print(f"LEAD-DM | Kopya gruplarinda etiket tutarliligi   {args.dataset}")
    print("=" * 74)

    h = []
    for s in range(0, n, args.chunk):
        idx = np.arange(s, min(s + args.chunk, n))
        h.extend(digest(h5_gather(f["signals"], idx)))
    f.close()

    groups = defaultdict(list)
    for i, k in enumerate(h):
        groups[k].append(i)
    dup = [v for v in groups.values() if len(v) > 1]

    cross, lab_conflict, age_conflict, sex_conflict = [], [], [], []
    for v in dup:
        s = set(sp[v])
        is_cross = "test" in s and ({"train", "val"} & s)
        L = labels[v]
        same_lab = bool((L == L[0]).all())
        same_age = True if age is None else bool(
            np.allclose(np.asarray(age, float)[v],
                        float(np.asarray(age, float)[v][0]), equal_nan=True))
        same_sex = True if sex is None else bool((sex[v] == sex[v][0]).all())
        if is_cross:
            cross.append(v)
        if not same_lab:
            lab_conflict.append(v)
        if not same_age:
            age_conflict.append(v)
        if not same_sex:
            sex_conflict.append(v)

    print(f"\nkopya grubu              : {len(dup)}")
    print(f"bolmeler arasi grup      : {len(cross)}")
    print(f"etiketi celisen grup     : {len(lab_conflict)} "
          f"({100.0*len(lab_conflict)/max(1,len(dup)):.1f}% kopya grubunun)")
    print(f"yasi celisen grup        : {len(age_conflict)}")
    print(f"cinsiyeti celisen grup   : {len(sex_conflict)}")

    # bolmeler arasi gruplarin icinde etiket celiskisi orani ayrica onemli
    cx_conf = [v for v in cross if not (labels[v] == labels[v][0]).all()]
    print(f"\nbolmeler arasi gruplardan etiketi celisen: "
          f"{len(cx_conf)} / {len(cross)}")

    classes = DATASET_CLASSES[args.dataset]
    print("\n--- ornekler (bolmeler arasi, etiketi celisen) ---")
    def names(i: int) -> list[str]:
        return [classes[j] for j in np.where(labels[i] > 0)[0]]

    for v in cx_conf[:6]:
        print(f"  {[rec[i] for i in v]}")
        for i in v:
            extra = ""
            if age is not None and sex is not None:
                extra = f"  yas={np.asarray(age,float)[i]:g} cins={sex[i]}"
            print(f"      {rec[i]:34} bolme={sp[i]:5} "
                  f"etiket={names(i)}{extra}")

    if cross and not cx_conf:
        print("\n--- ornekler (bolmeler arasi, etiketi AYNI) ---")
        for v in cross[:6]:
            print(f"  {[rec[i] for i in v]}  bolme={[sp[i] for i in v]} "
                  f"etiket={names(v[0])}")

    # sizintili test kayitlarinin sinif dagilimi
    leaked = sorted({i for v in cross for i in v if sp[i] == "test"})
    if leaked:
        print("\n--- sizintili test kayitlarinin sinif dagilimi ---")
        Lk = labels[leaked]
        Lt = labels[np.where(sp == "test")[0]]
        for j in range(labels.shape[1]):
            name = classes[j] if j < len(classes) else f"sinif{j}"
            print(f"  {name:10} sizintili {Lk[:,j].sum():4.0f}/{len(Lk)} "
                  f"(%{100*Lk[:,j].mean():5.1f})   "
                  f"tum test {Lt[:,j].sum():5.0f}/{len(Lt)} "
                  f"(%{100*Lt[:,j].mean():5.1f})")

    out = {"dataset": args.dataset,
           "n_dup_groups": len(dup), "n_cross": len(cross),
           "n_label_conflict": len(lab_conflict),
           "n_cross_label_conflict": len(cx_conf),
           "n_age_conflict": len(age_conflict),
           "n_sex_conflict": len(sex_conflict),
           "cross_groups": [[rec[i] for i in v] for v in cross]}
    p = RESULTS_DIR / f"DUP_LABELS_{args.dataset}.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nyazildi: {p.name}")


if __name__ == "__main__":
    main()
