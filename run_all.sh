#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# LEAD-DM | run_all.sh
#
# The full pipeline behind the paper, in the order it was run, with the exact
# arguments that produced the reported numbers.
#
# This script is documentation first and a runner second. Stage 2 trains three
# models and takes days on a single GPU, so the stages are guarded: run one at
# a time by passing its name.
#
#   bash run_all.sh prepare      data preparation only
#   bash run_all.sh train        autoencoders and diffusion models
#   bash run_all.sh generate     all generation scenarios
#   bash run_all.sh evaluate     classifiers, fidelity and diversity
#   bash run_all.sh analysis     every reported table
#   bash run_all.sh figures      every reported figure
#   bash run_all.sh list         print the stages and exit
#
# Paths come from src/lead_dm/config.py, which resolves them relative to the
# repository root. Run this script from that root.
# ---------------------------------------------------------------------------

set -euo pipefail

PY=${PY:-python}
STAGE=${1:-list}

# Generation tags used in the paper. Each dataset has a second run with a
# different seed, which the conditional variability scale needs in order to
# measure the distance between two synthetic recordings under one condition.
PTB_A="ptbxl__M2_final__gall1.25"
PTB_B="ptbxl__M2_final__gall1.25__s777"
CPSC_A="cpsc2018__M2_final__gall1.0"
CPSC_B="cpsc2018__M2_final__gall1.0__s777"
CHAP_A="chapman__M2_final__gall1.0"
CHAP_B="chapman__M2_final__gall1.0__s777"

say () { printf '\n=== %s\n' "$1"; }

# ---------------------------------------------------------------------------
case "$STAGE" in

list)
  sed -n '/^#   bash run_all.sh/,/^#   bash run_all.sh list/p' "$0" | sed 's/^# \{0,3\}//'
  exit 0
  ;;

# ---------------------------------------------------------------------------
prepare)
  say "Stage 1  Data preparation"
  # Each database is resampled to 100 Hz, cropped to 10 s and written to
  # ./prepared. PTB-XL follows the official patient-level folds. CPSC2018 and
  # Chapman do not publish patient identifiers, so they use a record-level
  # 8:1:1 split, which is why the duplicate audit in Stage 5 exists.
  # prepare_data.py --verify YALNIZCA dogrulama yapar ve hazirlamadan doner.
  # Hazirlama zaten bitiminde kendi dogrulamasini calistirir, bu yuzden
  # bayraksiz cagriliyor.
  $PY src/prepare_data.py --only ptbxl
  $PY src/prepare_data.py --only cpsc2018
  $PY src/prepare_data.py --only chapman

  say "Lossless 12 to 8 lead reduction check (Methods)"
  $PY src/check_lead_reduction.py --dataset ptbxl
  ;;

# ---------------------------------------------------------------------------
train)
  say "Stage 2a  Lead-structured autoencoders"
  for DS in ptbxl cpsc2018 chapman; do
    $PY src/train_autoencoder.py --dataset "$DS" --amp
  done

  say "Stage 2b  Flat-latent autoencoder, for the ablation of Table S7"
  $PY src/train_autoencoder.py --dataset ptbxl --flat-latent --amp

  say "Stage 2c  Diffusion models, 300 000 iterations"
  for DS in ptbxl cpsc2018 chapman; do
    $PY src/train_diffusion.py --dataset "$DS" --name M2_final --iters 300000 \
        --ablation A5_mcfarn --amp
  done

  say "Stage 2d  Seed replication at a reduced setting (100 000 iterations)"
  # Reported as a bound on run-to-run spread, not as a replication of the
  # full pipeline. The text states this limitation alongside the numbers.
  for S in 1 2 3; do
    $PY src/train_diffusion.py --dataset ptbxl --name "M2_seed${S}" \
        --iters 100000 --seed "$S" --ablation A5_mcfarn --amp
  done

  say "Stage 2e  Ablation variants"
  $PY src/run_ablations.py --dataset ptbxl --iters 100000
  ;;

# ---------------------------------------------------------------------------
generate)
  say "Stage 3a  Primary generation runs, two seeds per dataset"
  # Makale boyunca kullanilan ornekleyici DDIM-250'dir; --ddim verilmezse
  # generate.py tam DDPM'e duser (varsayilan None).
  #
  # Birincil kosular TAM KOHORT uzerinde uretilir; --limit VERILMEZ. Tablo 1,
  # Tablo 3 ve Ek Tablo S2 bu ciktilara dayanir ve cikti adlarinda n6000
  # etiketi tasimazlar. --limit eklenmesi sonraki asamalarin aradigi etiketleri
  # degistirir ve artirma analizlerini kirar.
  $PY src/generate.py --dataset ptbxl --dm-name M2_final --guidance-all 1.25 \
      --ddim 250
  $PY src/generate.py --dataset ptbxl --dm-name M2_final --guidance-all 1.25 \
      --ddim 250 --seed 777
  for DS in cpsc2018 chapman; do
    $PY src/generate.py --dataset "$DS" --dm-name M2_final --guidance-all 1.0 \
        --ddim 250
    $PY src/generate.py --dataset "$DS" --dm-name M2_final --guidance-all 1.0 \
        --ddim 250 --seed 777
  done

  say "Stage 3a2  Guidance sweep (Table S4), 6000 recordings per weight"
  # Tarama ve negatif kontroller 6000 kayitlik altorneklemde yurutulur, bu
  # yuzden cikti adlari n6000 tasir. Agirlik 1.0 koslusu ayni zamanda
  # Tablo 2'nin referans kosusudur.
  for W in 1.0 1.25 1.5 2.0; do
    $PY src/generate.py --dataset ptbxl --dm-name M2_final --guidance-all "$W" \
        --ddim 250 --limit 6000
  done

  say "Stage 3b  Negative controls (Table 2)"
  # Each scenario withholds one group of conditions at generation time. The
  # readout networks are unchanged, so a collapse can only come from the
  # generated signal.
  # Maskeli kollar --guidance-all VERILMEDEN uretilmistir; cikti adlarinda
  # gall etiketi bu yuzden yoktur. CFG agirligi 1.0, diffusion.py icinde
  # kosullu denoiser ciktisina cebirsel olarak esittir, dolayisiyla referans
  # kosu (gall1.0) ile maskeli kollar ayni ornekleme altinda karsilastirilir.
  for SC in no_age no_sex only_dl only_psi; do
    $PY src/generate.py --dataset ptbxl --dm-name M2_final --scenario "$SC" \
        --ddim 250 --limit 6000
  done

  say "Stage 3c  Condition robustness (Table S5)"
  $PY src/generate.py --dataset ptbxl --dm-name M2_final --scenario perturbed \
      --guidance-all 1.25 --ddim 250 --limit 6000
  ;;

# ---------------------------------------------------------------------------
evaluate)
  say "Stage 4a  Fidelity, diversity and the augmentation protocols"
  $PY src/evaluate.py --dataset ptbxl    --gen "$PTB_A"
  $PY src/evaluate.py --dataset cpsc2018 --gen "$CPSC_A"
  $PY src/evaluate.py --dataset chapman  --gen "$CHAP_A"

  say "Stage 4b  Downstream augmentation at three label budgets (Table 3)"
  # Tam butce (16830 kayit). Iki siniflandirici, artirma icin 0.25/0.5/1.0 ve
  # cogaltma icin 0.25/1.0 oranlari. Gercek egitim kumesi eksiksiz oldugu
  # icin --aug-match-source burada etkisizdir ve verilmez; cikti dosyasi
  # results/AUG_PAIRED_<gen>.json adiyla eksiz yazilir.
  $PY src/evaluate.py --dataset ptbxl --gen "$PTB_A" \
      --classifiers xresnet1d50 inceptiontime \
      --augment-ratios 0.25 0.5 1.0 --oversample-ratios 0.25 1.0

  # Indirgenmis butceler: rf 0.1 -> 1683 kayit, rf 0.25 -> 4208 kayit.
  # --aug-match-source, artirma havuzunu tabanin gordugu kayitlardan
  # uretilmis sentetik orneklere kisitlar, boylece artirma kolu tabanin
  # gormedigi kosullara erisemez. Cikti dosyalari __rf<oran>__ms ekiyle
  # yazilir ve Tablo 3'un 0.5 ile 1.0 satirlari bu kosulardan gelir.
  for RF in 0.1 0.25; do
    $PY src/evaluate.py --dataset ptbxl --gen "$PTB_A" \
        --real-fraction "$RF" --aug-match-source \
        --augment-ratios 0.5 1.0 --oversample-ratios 0.5 1.0
  done

  say "Stage 4c  Physiological attribute readouts (Table 2, Table S6)"
  # Okuyucu ag bes senaryoda da aynidir; bir kez egitilip kaydedilir ve
  # digerleri yukler. Kayit duzeyinde tahminler results/predictions/ altina
  # yazilir, Tablo 2'nin aralıklari bunlardan hesaplanir.
  RO="results/physio_readout_ptbxl_seed42.pt"

  # Referans kol. negctrl_paired.py esleme icin REF="gall1.0" ve n6000
  # ornegini arar, bu yuzden referans da maskeli kollarla ayni boyutta
  # ve ayni etiket semasiyla uretilmelidir. Tam kohort $PTB_A ciktisi
  # bu eslemeyi saglamaz.
  PTB_REF="ptbxl__M2_final__gall1.0__n6000"
  $PY src/physio_check.py --dataset ptbxl --gen "$PTB_REF" --readout-ckpt "$RO"
  $PY src/evaluate.py     --dataset ptbxl --gen "$PTB_REF" --skip-diversity
  for SC in no_age no_sex only_dl only_psi; do
    $PY src/physio_check.py --dataset ptbxl \
        --gen "ptbxl__M2_final__${SC}__n6000" --readout-ckpt "$RO"
    # Tablo 2'nin tani sutunlari icin kayit duzeyinde tahminler.
    $PY src/evaluate.py --dataset ptbxl \
        --gen "ptbxl__M2_final__${SC}__n6000" --skip-diversity
  done
  $PY src/negctrl_paired.py --pred results/predictions --out results
  ;;

# ---------------------------------------------------------------------------
analysis)
  say "Table S2  Signal-level and distribution-level metrics"
  $PY src/metrics.py --dataset ptbxl    --gen "$PTB_A"
  $PY src/metrics.py --dataset cpsc2018 --gen "$CPSC_A"
  $PY src/metrics.py --dataset chapman  --gen "$CHAP_A"

  say "Table S2  Conditional variability scale, Eq. (15)"
  # Supersedes the variance-ratio output of agg_check.py.
  $PY src/scale_analysis.py --dataset ptbxl    --gen-a "$PTB_A"  --gen-b "$PTB_B"  --split test --patient-boot --xlsx
  $PY src/scale_analysis.py --dataset cpsc2018 --gen-a "$CPSC_A" --gen-b "$CPSC_B" --split test --xlsx
  $PY src/scale_analysis.py --dataset chapman  --gen-a "$CHAP_A" --gen-b "$CHAP_B" --split test --xlsx

  say "Table S2  Synthetic-to-synthetic variability"
  $PY src/synth_variability.py --dataset ptbxl --gen-a "$PTB_A" --gen-b "$PTB_B" --xlsx

  say "Table S17  Simulated validation of the scale"
  $PY src/simulate_scale.py --xlsx

  say "Table S18  Aggregation-level comparison"
  $PY src/agg_check.py --dataset ptbxl --gen-a "$PTB_A" --gen-b "$PTB_B" --xlsx

  say "Table S7  Ablation, paired bootstrap"
  $PY src/compare_ablations.py --auto ptbxl

  say "Table 3 and Table S12  Augmentation, paired bootstrap and per class"
  # Tam butce (16830). Tablo 3'un ucuncu blogu ve Ek Tablo S12'nin tam butce
  # sutunlari bu ciktidan gelir.
  $PY src/aug_paired.py      --dataset ptbxl --gen "$PTB_A"
  $PY src/perclass_paired.py --dataset ptbxl --gen "$PTB_A"

  # Indirgenmis butceler. Asama 4b bu etiketlerle EVAL ciktilari yazar;
  # eslenmis testler de ayni etiketlerle calistirilmalidir, aksi halde
  # Tablo 3'un 1683 ve 4208 satirlari ile Ek Tablo S12'nin ilgili
  # sutunlari uretilmez.
  for SFX in "__rf0.1__ms" "__rf0.25__ms"; do
    $PY src/aug_paired.py      --dataset ptbxl --gen "${PTB_A}${SFX}"
    $PY src/perclass_paired.py --dataset ptbxl --gen "${PTB_A}${SFX}"
  done

  say "Table S10  Memorisation and membership inference"
  $PY src/privacy_check.py --dataset ptbxl    --gen "$PTB_A"
  $PY src/privacy_check.py --dataset cpsc2018 --gen "$CPSC_A"
  $PY src/privacy_check.py --dataset chapman  --gen "$CHAP_A"

  say "Table S11  Duplicate audit and its effect"
  # A record-level split cannot rule out identical recordings crossing the
  # split boundary, so the prepared splits are hashed at byte level.
  for DS in ptbxl cpsc2018 chapman; do
    $PY src/check_duplicates.py --dataset "$DS"
    $PY src/dup_label_check.py  --dataset "$DS"
  done
  $PY src/dedup_impact.py --dataset cpsc2018 --gen "$CPSC_A"
  $PY src/dedup_impact.py --dataset chapman  --gen "$CHAP_A"

  say "Table S11  Sensitivity of Tables S2 and S10 to the duplicates"
  # Only the two databases that contain duplicates. PTB-XL has none, and
  # running it is a check that the filter changes nothing when it should not.
  $PY src/privacy_check.py --dataset cpsc2018 --gen "$CPSC_A" --no-twin
  $PY src/privacy_check.py --dataset chapman  --gen "$CHAP_A" --no-twin
  $PY src/scale_analysis.py --dataset cpsc2018 --gen-a "$CPSC_A" --gen-b "$CPSC_B" --split test --no-twin --xlsx
  $PY src/scale_analysis.py --dataset chapman  --gen-a "$CHAP_A" --gen-b "$CHAP_B" --split test --no-twin --xlsx

  say "Methods  Same-patient check in the real-real reference"
  $PY src/patient_overlap.py --gen "$PTB_A"

  say "Table S13  Signal morphology and spectral content"
  $PY src/diagnose_signal.py --dataset ptbxl --dm-name M2_final --guidance 1.25

  say "Collect every result into one workbook"
  $PY src/collect_results.py
  ;;

# ---------------------------------------------------------------------------
figures)
  say "Main figures and supplementary figures S1, S4, S5"
  $PY figures/make_paper_figures.py --lang en
  $PY figures/make_paper_figures.py --lang tr

  say "Figure 5  Qualitative, three leads"
  $PY figures/make_figure10.py --seed 20261130

  say "Figures S2 and S3  Qualitative, randomly drawn"
  # One record per superclass, then three per superclass from the same draw,
  # so the first figure is contained in the second. Selection is uniform among
  # the test-split records carrying the label, with no visual criterion.
  $PY figures/make_qualitative_figure.py --seed 20261130 --per-class 1 --draw 3 --name fig10_qualitative
  $PY figures/make_qualitative_figure.py --seed 20261130 --per-class 3 --draw 3 --name fig11_qualitative_multi
  ;;

# ---------------------------------------------------------------------------
*)
  echo "Unknown stage: $STAGE" >&2
  echo "Run 'bash run_all.sh list' to see the stages." >&2
  exit 1
  ;;
esac

say "Stage '$STAGE' finished."
