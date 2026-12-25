# Next-Laya arm 1 — DecisionBank English + NexteraBERTv2-base (2026-12-24)

Proyek mandiri **Next-Laya**: membuat Laya yang lebih ringan dan lebih akurat.
Laporan ini tidak memakai arena atau champion Saya/judol.

## Tujuan dan posisi arm 1

- Target akhir: model keputusan Laya dengan parameter lebih ringan dari Laya 322M
  dan akurasi lebih tinggi pada arena yang sama.
- Arm 1 memakai `RikkaBotan/NexteraBERTv2-base` (128,75M) + kepala Laya 2 layer =
  **143,72M** total, full fine-tune pada DecisionBank English.
- Arm 1 adalah diagnostik awal: membandingkan before (encoder pretrained + kepala
  acak) vs after pada family unseen. Ini **belum** perbandingan langsung melawan
  baseline Laya donor; klaim "lebih akurat dari Laya" belum boleh dibuat sampai
  baseline itu dijalankan pada split yang sama.

## Artefak

- Notebook: `next-laya/notebooks/01-decisionbank-nextera.ipynb`
- Ringkasan: `next-laya/results-summary/v1-decisionbank-nextera/` (`metrik.csv`,
  `metrik-ringkas.csv`, `kalibrasi.json`, `manifest.json`, `data-siap.csv`,
  `sampling-plan.csv`, `split-families.json`, `training-history.json`,
  `eval-before.log`, `eval-after.log`, `train-ddp.log`, `status-run.csv`, README)
- Zip lokal lengkap: `next-laya/results/arm1-decisionbank-nextera-hasil.zip`
  (255 MB; berisi `test-per-baris.csv` + bobot final; tidak di-commit)
- Kernel Kaggle: `muhammadyusufsintara/saya-english-decisionbank-nextera`
  (nama kernel lama; T4×2; status COMPLETE; ±36 menit termasuk unduh data +
  training DDP ±24,8 menit)
- Catatan provenance: artefak mentah/log asli memakai path kerja
  `/kaggle/working/saya-en-decisionbank` dan label lama `en-nextera`/`en-db`
  karena run terjadi sebelum rename proyek. Isi ilmiah dan angka tidak diubah.

## Protokol

- Data: `jgeuter/DecisionBank` @ `fbeee67758966fe78bfb008b28fc771924c0bc71`,
  subset `DecisionBank-260k`, filter Inggris `language == "en"` atau
  (`language is None` dan `family != "j11_multilingual"`) = 250.797 baris dari
  261.561.
- Split level family unseen:
  - test 7 family (`mnli`, `boolq`, `helpsteer3_pref`, `prosocial_safety`, `imdb`,
    `rules_boolean`, `j11_llm_router`) = 21.399 baris
    (choice 9.198 / noul 6.341 / score 5.860).
  - dev 7 family (`qnli`, `rte`, `helpsteer2`, `stsb`, `sst2`, `commands`,
    `j11_fairness`) = 15.621 baris (choice 4.764 / noul 5.970 / score 4.887).
  - train 83 family = 213.777 baris; sampel latih cap komputasi 24.000
    (choice 15.453 / noul 5.819 / score 2.728), seed `20261224`; 0 skip.
- Model: encoder `RikkaBotan/NexteraBERTv2-base` @ `4c7e93df` (768 hidden, 20 layer,
  128,75M) + head Laya 2 layer; total 143,72M. Full fine-tune soft CE 2 epoch,
  LR encoder 2,5e-5 / head 1e-4, cosine, min LR 1e-6, AdamW wd 0,01, grad clip 1,0,
  fp16 autocast, gradient checkpointing encoder dalam + head, `MAX_LEN=512`,
  `HEAD_MAX_LEN=256`; tanpa augmentasi urutan/LoRA/encoder beku.
- DDP 2 GPU untuk training dan evaluasi before/after: `torchrun --nproc_per_node=2`,
  effective batch 64 = micro 8/GPU × 2 GPU × accum 4, `find_unused_parameters=True`,
  `no_sync` pada microstep non-update. Eval sharding urut panjang `order[rank::2]`
  lalu merge per indeks asli.

## Perbaikan bug T4 (FlexAttention)

Attempt pertama kernel ERROR sebelum training di eval-before: layer `swa` remote
encoder memanggil FlexAttention terkompilasi Triton; di T4 gagal
`No valid triton configs ... OutOfMemoryError: out of resource:
triton_tem_fused_flex_attention_0 Required: 65536 Hardware limit:65536`.
Perbaikan: `paksa_sdpa(model)` menyetel `HAS_FLEX_ATTENTION=False` pada modul
remote encoder sehingga `swa` memakai fallback SDPA (numerik setara); dipasang di
gate, loader checkpoint, script training, dan script eval. Attempt kedua COMPLETE;
gate save/reload `max_diff=9,49e-6`, smoke fwd+bwd DDP lolos (`loss=1,1166`,
`encoder_grad_norm=0,4260`, 253 grad encoder / 31 grad head).

## Metrik overall (dev & test, family unseen)

| split | tahap | n | loss | akurasi | mean conf | ECE | Brier | Brier top1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| dev | before (head acak) | 15.621 | 1,1040 | 0,3625 | 0,3701 | 0,0261 | 0,5145 | 0,2072 |
| dev | after raw | 15.621 | 0,9152 | 0,5638 | 0,6344 | 0,0708 | 0,3960 | 0,1950 |
| dev | after calibrated | 15.621 | 0,8863 | 0,5638 | 0,5764 | **0,0386** | **0,3852** | **0,1892** |
| test | before (head acak) | 21.399 | 1,1589 | 0,3399 | 0,3544 | 0,0254 | 0,5585 | 0,2049 |
| test | after raw | 21.399 | **0,7322** | **0,6662** | 0,6929 | **0,0450** | **0,3235** | **0,1666** |
| test | after calibrated | 21.399 | 0,7405 | 0,6662 | 0,6231 | 0,0579 | 0,3252 | 0,1695 |

## Test per qtype (raw before → after)

| qtype | n | akurasi before → after | loss after | ECE after | Brier after |
|---|---:|---:|---:|---:|---:|
| choice | 9.198 | 0,3752 → **0,7158** | 0,5777 | 0,0338 | 0,3056 |
| score | 5.860 | 0,1642 → **0,5852** | 1,1402 | 0,1050 | 0,3466 |
| noul | 6.341 | 0,4510 → **0,6690** | 0,5792 | 0,0359 | 0,3282 |

## Test per family unseen (raw before → after)

| family | n | akurasi before → after | loss after | ECE after |
|---|---:|---:|---:|---:|
| boolq | 2.094 | 0,6151 → **0,5086** (turun) | 0,7027 | 0,0259 |
| helpsteer3_pref | 2.094 | 0,1543 → 0,4537 | 1,4310 | 0,1515 |
| imdb | 2.094 | 0,5010 → 0,9021 | 0,2434 | 0,0354 |
| j11_llm_router | 8.835 | 0,2958 → 0,8423 | 0,4545 | 0,0239 |
| mnli | 2.094 | 0,3157 → 0,4475 | 1,0234 | 0,0812 |
| prosocial_safety | 2.094 | 0,1609 → 0,4327 | 1,4603 | 0,1532 |
| rules_boolean | 2.094 | 0,4785 → 0,5091 | 0,7035 | 0,0590 |

## Truncation (`MAX_LEN=512`, `HEAD_MAX_LEN=256`)

- train 2.376/24.000 (9,90%; choice 7,65%, score 30,54%, noul 6,20%)
- dev 3.013/15.621 (19,29%; score 30,98%)
- test 7.107/21.399 (**33,21%**; choice 25,29%, score **51,96%**, noul 27,38%)

Test lebih terpotong daripada train/dev; semua angka test adalah hasil di bawah
protokol terpotong ini.

## Bacaan apa adanya

- Belajar terjadi arah benar, tetapi tidak merata. Test soft CE turun 1,1589 → 0,7322,
  akurasi 0,3399 → 0,6662, Brier 0,5585 → 0,3235; dev 0,3625 → 0,5638. Angka before
  adalah encoder pretrained + head acak, bukan baseline terlatih; ECE rendah karena
  distribusi dekat uniform, bukan skill kalibrasi.
- 6/7 family test naik dibanding head acak, tetapi `boolq` turun 0,6151 → 0,5086;
  `mnli` (0,4475), `helpsteer3_pref` (0,4537), `prosocial_safety` (0,4327), dan
  `rules_boolean` (0,5091) masih rendah. Kenaikan terbesar dari `imdb` (0,9021) dan
  `j11_llm_router` (0,8423); dua family ini dominan menentukan overall. `score` tetap
  tipe paling lemah (akurasi 0,5852, loss 1,1402, ECE 0,1050) dan paling banyak
  terpotong (51,96% test).
- Kalibrasi temperature per qtype tidak generalisasi. Di dev temperatur
  [1,381; 1,609; 1,291] memperbaiki ECE 0,0708 → 0,0386 dan Brier 0,3960 → 0,3852;
  di test family unseen justru memperburuk ECE 0,0450 → 0,0579 dan Brier 0,3235 →
  0,3252. Jangan pakai kalibrasi dev ini sebagai klaim test.
- Lisensi DecisionBank campuran termasuk unknown/non-komersial; bobot/belum dirilis
  ke HF sebelum audit lisensi. Zip dan bobot hanya lokal dan gitignored.

## Headroom dan langkah berikutnya

Train baru memakai 24.000 dari 213.777 baris pool (11,2%), 2 epoch; loss epoch turun
1,0113 → 0,7022 dan dev/test loss juga turun, indikasi belum jenuh. Tetapi truncation,
kalibrasi yang gagal transfer, dan regresi `boolq` tidak otomatis sembuh dengan
menambah epoch. Kandidat arm berikut (satu variabel per run):

1. Skala data 24.000 → 96.000 baris (resep sama, 2 epoch) — kandidat terkuat.
2. Epoch 2 → 4 di 24.000 — cek plateau dengan biaya lebih murah.
3. Panjang/strategi truncation dalam batas posisi encoder — target test 33,21% dan
   score 51,96%.
4. Baseline Laya donor pada DecisionBank English yang sama — syarat klaim
   "lebih ringan dan lebih akurat".
5. Protokol kalibrasi terpisah; jangan klaim suhu fit dev untuk test.
