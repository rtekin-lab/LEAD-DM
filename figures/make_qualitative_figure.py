#!/usr/bin/env python
"""
LEAD-DM | Nitel karsilastirma sekli  (Ek Sekil S2, eski Sekil 3)

NEDEN YENIDEN URETILIYOR
------------------------
Hakem 2 #4a: "the generated conduction-disturbance example lacks the QRS
widening seen in the real recording, and the normal example has an early beat.
Please show randomly selected examples."

Onceki sekil secilmis ornekler iceriyordu ve bu, secimin sonucu destekleyecek
sekilde yapildigi itirazina acikti. Bu betik ornekleri RASTGELE secer ve
kullanilan cekirdegi hem ekrana hem sekil altyazisina yazar, boylece baskasi
ayni sekli yeniden uretebilir.

SECIM KURALI
------------
Her ustsinif icin, test bolmesinde O ETIKETI TASIYAN kayitlar arasindan
duzgun dagilimla --per-class adet kayit (varsayilan 3) YERINE KOYMADAN
secilir. Hicbir gorsel olcut uygulanmaz. Tek bir cekilis yerine uc cekilis
gosterilmesi, okuyucunun tek ornege degil dagilima bakmasini saglar.
Uretilmis karsiligi, source_record alanindan eslenir: yani satirdaki iki kayit
AYNI kosullandirmayi paylasir. Uretec o kaydi yeniden kurmaya calismaz,
ayni kosul altinda bagimsiz bir ornek uretir; altyazi bunu belirtir.

NEREDEN CALISTIRILIR
--------------------
lead_dm_project klasorunden (prepared/ ve generated/ klasorlerinin yani
basindan). Cikti klasoru otomatik aranir; ekrana MUTLAK yol basilir,
yanlis yere yazip yazmadigi oradan dogrulanir.

KULLANIM
    python make_qualitative_figure.py --dataset ptbxl \
        --gen ptbxl__M2_final__gall1.25 --seed 20261130 --per-class 3
    python make_qualitative_figure.py --dataset ptbxl \
        --gen ptbxl__M2_final__gall1.25 --seed 20261130 --per-class 3 --lang tr
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lead_dm.config import CANON_12, DATASET_CLASSES
from metrics import h5_gather, load_gen, load_real

VERSION = "2026-11-30 r3"   # cikti basliginda gorunur
DPI = 400
C = {"blue": "#0072B2", "grey": "#7F7F7F"}
LEADS = ("II", "V1", "V4")
SECONDS = 4.0
FS = 100

LAB = {
    "en": {"real": "Real", "gen": "Generated", "time": "Time (s)", "mv": "1 mV", "lead": "lead"},
    "tr": {"real": "Gerçek", "gen": "Üretilmiş",
           "time": "Zaman (s)", "mv": "1 mV", "lead": "derivasyon"},
}


def setup() -> None:
    plt.rcParams.update({
        "savefig.dpi": DPI, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": 0.7, "lines.linewidth": 1.0,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })


def sex_label(v) -> str:
    s = str(v).strip().lower()
    if s in ("0", "0.0", "m", "male"):
        return "M"
    if s in ("1", "1.0", "f", "female"):
        return "F"
    return "?"


def resolve_figure_dir(lang: str) -> Path:
    """
    paper/figures/<lang> klasorunu bulundugumuz yerden yukari dogru arar.
    Betik lead_dm_project icinden calistirildiginda dogru hedef
    ../paper/figures/<lang> olur; outputs icinden calistirildiginda
    ./paper/figures/<lang>. Hicbiri yoksa ./paper/figures/<lang> uretilir.
    """
    here = Path.cwd()
    bases = [here, *list(here.parents)[:3]]
    for base in bases:                       # once tam hedef var mi
        if (base / "paper" / "figures" / lang).is_dir():
            return base / "paper" / "figures" / lang
    for base in bases:                       # sonra ust klasor var mi
        if (base / "paper" / "figures").is_dir():
            return base / "paper" / "figures" / lang
    return here / "paper" / "figures" / lang


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ptbxl")
    ap.add_argument("--gen", required=True)
    ap.add_argument("--seed", type=int, required=True,
                    help="Altyaziya yazilacak secim cekirdegi.")
    ap.add_argument("--per-class", type=int, default=3,
                    help="Sinif basina GOSTERILECEK ornek sayisi. "
                         "1 ise uc derivasyon, 1'den buyukse tek derivasyon "
                         "kullanilir (sekil boyutu ayni kalsin diye).")
    ap.add_argument("--draw", type=int, default=3,
                    help="Sinif basina CEKILECEK ornek sayisi. Gosterilen "
                         "ilk --per-class tanesidir. Ayni cekirdek ve ayni "
                         "--draw ile uretilen iki sekilde kayitlar ayni olur, "
                         "boylece 3 ornekli sekil 1 ornekli seklin kesin ust "
                         "kumesidir.")
    ap.add_argument("--name", default="fig10_qualitative",
                    help="Cikti dosya adi (uzantisiz). Ek sekli ayri bir adla "
                         "yazin, yoksa ana metin sekli uzerine yazilir.")
    ap.add_argument("--leads", nargs="*", default=None,
                    help="Gosterilecek derivasyonlar. Verilmezse "
                         "--per-class degerine gore secilir.")
    ap.add_argument("--lang", default="en", choices=["en", "tr"])
    ap.add_argument("--out", default=None,
                    help="Verilmezse paper/figures/<lang> klasoru aranir.")
    args = ap.parse_args()
    L = LAB[args.lang]
    out = Path(args.out) if args.out else resolve_figure_dir(args.lang)

    classes = list(DATASET_CLASSES[args.dataset])
    rf, rmeta, rlab, ridx = load_real(args.dataset, "test")
    gf, gmeta, glab, gidx = load_gen(args.gen, "test")

    if "source_record" not in gmeta.columns:
        raise SystemExit("[hata] uretilmis metada source_record yok")
    rrec = rmeta["record"].astype(str).to_numpy()
    gsrc = gmeta["source_record"].astype(str).to_numpy()
    src_to_g = {}
    for gi in gidx:
        src_to_g.setdefault(gsrc[gi], gi)

    leads = tuple(args.leads) if args.leads else (
        ("II",) if args.per_class > 1 else ("II", "V1", "V4"))
    rng = np.random.default_rng(args.seed)
    picks = []
    print("=" * 70)
    print(f"LEAD-DM | Nitel sekil   BETIK SURUMU {VERSION}")
    print(f"  cekirdek={args.seed}  dil={args.lang}  "
          f"cekilen={args.draw}  gosterilen={args.per_class}  "
          f"ad={args.name}")
    print("=" * 70)
    for ci, cname in enumerate(classes):
        cand = [i for i in ridx if rlab[i, ci] > 0 and rrec[i] in src_to_g]
        if not cand:
            raise SystemExit(f"[hata] {cname} icin eslesen kayit yok")
        # Cekilis her zaman --draw boyunda yapilir ve gosterilen ilk
        # --per-class tanesidir. Boylece ayni cekirdekle uretilen 1 ornekli
        # ana metin sekli, 3 ornekli Ek seklinin ilk sutunuyla ayni kayittir.
        k = min(args.draw, len(cand))
        sel = rng.choice(cand, size=k, replace=False)
        row = [(int(i), src_to_g[rrec[int(i)]]) for i in sel]
        row = row[:args.per_class]
        picks.append((cname, row, len(cand)))
        print(f"  {cname:5}  {len(cand):5} aday  |  cekilen: "
              + ", ".join(rrec[int(i)] for i in sel)
              + "  |  gosterilen: "
              + ", ".join(rrec[i] for i, _ in row))

    n = int(SECONDS * FS)
    li = [CANON_12.index(x) for x in leads]
    # Bir sinifta aday sayisi --per-class'tan azsa izgara o satira gore
    # daralmamali; gercekte gosterilen en buyuk ornek sayisini kullaniyoruz.
    shown = max(len(r) for _, r, _ in picks)
    per = shown * len(leads)                   # her yarida kac panel
    t = np.arange(n) / FS

    # ORTAK Y EKSENI: paneller ayri olceklenirse tek bir "1 mV" cubugu
    # yaniltici olur ve uretilmis kayitlarin genlik eksigi (gercegin ~%70'i)
    # sekilde gorunmez hale gelir. Tum paneller ayni araligi kullanir.
    sig = {}
    for cname, row, _ in picks:
        for ri, gi in row:
            sig[("r", ri)] = h5_gather(rf["signals"], np.array([ri]))[0]
            sig[("g", gi)] = h5_gather(gf["signals"], np.array([gi]))[0]
    flat = np.concatenate([v[li, :n].ravel() for v in sig.values()])
    ylim = float(np.percentile(np.abs(flat), 99.8)) * 1.12
    print(f"\n  ortak y ekseni: +-{ylim:.2f} mV")

    h = 1.36 * len(picks) + 0.9
    fig, ax = plt.subplots(len(picks), per * 2, figsize=(10.4, h),
                           sharex=True, squeeze=False,
                           gridspec_kw={"wspace": 0.12, "hspace": 0.22})

    for r, (cname, row, _) in enumerate(picks):
        for e, (ri, gi) in enumerate(row):
            for k, lead in enumerate(leads):
                slot = e * len(leads) + k
                for half, (key, col_c) in enumerate(
                        ((("r", ri), C["grey"]), (("g", gi), C["blue"]))):
                    a = ax[r, half * per + slot]
                    a.plot(t, sig[key][li[k], :n], color=col_c, lw=0.9)
                    a.set_ylim(-ylim, ylim)
                    a.set_yticks([])
                    for sp in ("top", "right", "left"):
                        a.spines[sp].set_visible(False)
                    if r == 0 and len(leads) > 1:
                        a.set_title(lead, pad=4)
                    a.set_xticks([0, 2])
                    if r == len(picks) - 1:
                        a.set_xlabel(L["time"])
        # Satirda artik birden cok kayit var, dolayisiyla tek bir yas/cinsiyet
        # etiketi yaniltici olurdu; satir yalnizca sinif adiyla etiketlenir.
        ax[r, 0].set_ylabel(cname, rotation=0, ha="right", va="center",
                            labelpad=14)

    lead_note = f" ({L['lead']} {leads[0]})" if len(leads) == 1 else ""
    fig.text(0.285, 1.0 - 0.35 / h, L["real"] + lead_note, ha="center",
             color=C["grey"], fontsize=11, fontweight="bold")
    fig.text(0.735, 1.0 - 0.35 / h, L["gen"] + lead_note, ha="center",
             color=C["blue"], fontsize=11, fontweight="bold")
    fig.lines.append(plt.Line2D([0.508, 0.508], [0.07, 1.0 - 0.5 / h],
                                transform=fig.transFigure,
                                color="#BBBBBB", lw=1.0))
    a = ax[-1, -1]
    a.plot([SECONDS * 1.06] * 2, [-0.5, 0.5], color="black", lw=1.8,
           solid_capstyle="butt", clip_on=False)
    a.text(SECONDS * 1.12, 0.0, L["mv"], va="center", ha="left", fontsize=8)

    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"{args.name}.{ext}", format=ext, dpi=DPI)
    plt.close(fig)
    rf.close()
    gf.close()
    print(f"\n  yazildi (MUTLAK YOL): {out.resolve()}")
    print(f"            {args.name}.pdf / .svg / .png")
    print(f"  ALTYAZIYA YAZILACAK CEKIRDEK: {args.seed}")


if __name__ == "__main__":
    main()
