#!/usr/bin/env python
"""
LEAD-DM | Veri setlerinde birebir kopya denetimi

NEDEN
-----
Gizlilik denetiminde (privacy_check.py) ham sinyal uzayinda su gorundu:

    gercek test -> egitim  minimum uzaklik
        PTB-XL     11.90
        CPSC2018    0.0000
        Chapman     0.0000

Sifir uzaklik, bir test kaydinin bir egitim kaydiyla BIREBIR ayni olmasi
demektir. Oyleyse o veri setlerinde raporlanan butun siniflandirici sonuclari
sisirilmis olur, cunku model test zamaninda daha once gordugu bir kaydi tekrar
gorur. Bu bizim sonuclarimizi da, literaturdekileri de etkiler.

Betik bunu sayar. Karsilastirma ham sinyal uzerinden ve tam esitlik araniyor;
yakinlik degil, ozdeslik.

NE RAPORLANIYOR
---------------
  - test kumesinde, egitim kumesinde birebir esi olan kayit sayisi
  - egitim kumesi icinde birebir kopya cifti sayisi
  - ayni kopyalarin hasta kimligi tasiyip tasimadigi (PTB-XL icin)

YONTEM
------
Her kaydin bayt duzeyinde karmasi (hash) alinir ve ayni karmaya sahip kayitlar
gruplanir. Kayan nokta esitligi icin kayitlar once float32'ye indirgenir, ki
bu zaten HDF5'te saklandiklari bicimdir.

KULLANIM
    python check_duplicates.py --dataset ptbxl
    python check_duplicates.py --dataset cpsc2018
    python check_duplicates.py --dataset chapman
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict

import numpy as np

from lead_dm.config import RESULTS_DIR
from metrics import h5_gather, load_real


def digest(block: np.ndarray) -> list[str]:
    """Her kaydin bayt karmasi."""
    b = np.ascontiguousarray(block.astype(np.float32))
    return [hashlib.blake2b(b[i].tobytes(), digest_size=16).hexdigest()
            for i in range(len(b))]


def duplicate_audit(dataset: str, chunk: int = 2000):
    """
    Tek gecislik bayt duzeyi kopya denetimi. Karma YALNIZCA BIR KEZ alinir.

    Doner: (groups, dup_rows, leaked_test, sp)
      groups      {karma: [satir indeksi]}, yalnizca birden cok uyeli gruplar
      dup_rows    herhangi bir kopya grubuna uye TUM satirlar (kume)
      leaked_test egitim veya dogrulama tarafinda birebir esi olan TEST
                  satirlari (kume). dedup_impact.py ile ayni tanim.
      sp          bolme dizisi, meta sirasinda

    Indeksler load_real'in dondurdugu MUTLAK satir indeksleridir, yani
    privacy_check.py ve scale_analysis.py icindeki indekslerle dogrudan
    karsilastirilabilir.
    """
    f, meta, _, _ = load_real(dataset)
    sp = meta["split"].astype(str).to_numpy()
    n = len(meta)
    h = []
    for s0 in range(0, n, chunk):
        idx = np.arange(s0, min(s0 + chunk, n))
        h.extend(digest(h5_gather(f["signals"], idx)))
    f.close()

    g = defaultdict(list)
    for i, k in enumerate(h):
        g[k].append(i)
    groups = {k: v for k, v in g.items() if len(v) > 1}

    dup_rows = {i for v in groups.values() for i in v}
    leaked_test = set()
    for v in groups.values():
        kinds = set(sp[v])
        if "test" in kinds and ({"train", "val"} & kinds):
            leaked_test.update(i for i in v if sp[i] == "test")
    return groups, dup_rows, leaked_test, sp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ptbxl")
    ap.add_argument("--chunk", type=int, default=2000)
    args = ap.parse_args()

    f, meta, labels, _ = load_real(args.dataset)
    sp = meta["split"].astype(str).to_numpy()
    n = len(meta)
    print("=" * 70)
    print(f"LEAD-DM | Birebir kopya denetimi   veri seti: {args.dataset}")
    print(f"toplam kayit: {n}")
    print("=" * 70)

    # karma tablosu, parca parca
    h = []
    for s in range(0, n, args.chunk):
        idx = np.arange(s, min(s + args.chunk, n))
        h.extend(digest(h5_gather(f["signals"], idx)))
        print(f"  karma aliniyor... {min(s+args.chunk, n)}/{n}", end="\r")
    print(" " * 50, end="\r")
    f.close()
    h = np.array(h)

    groups = defaultdict(list)
    for i, k in enumerate(h):
        groups[k].append(i)
    dup_groups = {k: v for k, v in groups.items() if len(v) > 1}

    n_dup_rec = sum(len(v) for v in dup_groups.values())
    print(f"\n  birebir ayni olan kayit: {n_dup_rec} / {n} "
          f"({100.0*n_dup_rec/n:.2f}%)  -> {len(dup_groups)} ayri grup")

    # bolmeler arasi sizinti
    leaks = []
    for k, v in dup_groups.items():
        s = set(sp[v])
        if len(s) > 1:
            leaks.append((k, v, sorted(s)))
    print(f"  BOLMELER ARASI kopya grubu: {len(leaks)}")

    te_leak = set()
    for k, v, s in leaks:
        if "test" in s and ("train" in s or "val" in s):
            for i in v:
                if sp[i] == "test":
                    te_leak.add(i)
    n_te = int((sp == "test").sum())
    print(f"  egitim/dogrulama kumesinde esi bulunan TEST kaydi: "
          f"{len(te_leak)} / {n_te} ({100.0*len(te_leak)/max(n_te,1):.2f}%)")

    # hasta kimligi tasiyorlar mi
    if "parent_record" in meta.columns and leaks:
        ex = leaks[0][1][:4]
        print(f"\n  ornek kopya grubu kayitlari: "
              f"{list(meta['record'].iloc[ex])}")
        print(f"  parent_record: {list(meta['parent_record'].iloc[ex])}")

    out = {"dataset": args.dataset, "n": int(n),
           "duplicate_records": int(n_dup_rec),
           "duplicate_groups": int(len(dup_groups)),
           "cross_split_groups": int(len(leaks)),
           "test_records_with_train_twin": int(len(te_leak)),
           "n_test": n_te}
    (RESULTS_DIR / f"DUPLICATES_{args.dataset}.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nyazildi: results/DUPLICATES_{args.dataset}.json")


if __name__ == "__main__":
    main()
