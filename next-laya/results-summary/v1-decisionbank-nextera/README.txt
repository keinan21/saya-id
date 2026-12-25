Next-Laya arm 1 -- DecisionBank + NexteraBERTv2-base
tujuan: membuat Laya lebih ringan dan lebih akurat; proyek mandiri terpisah dari Saya/judol
dataset: jgeuter/DecisionBank @ fbeee67758966fe78bfb008b28fc771924c0bc71 (DecisionBank-260k, filter bahasa Inggris)
split: level family unseen; train 24000 item (sampling cap 24000), dev 15621, test 21399; skip 0
model: RikkaBotan/NexteraBERTv2-base @ 4c7e93dfc8480cfd9e1d91e8070866242ea0da9c + head Laya 2 layer
latih: full fine-tune encoder+head, soft CE 2 epoch, LR encoder 2.5e-5 / head 1e-4, cosine, AdamW, wd 0.01, clip 1.0
paralel: DDP 2 GPU (micro 8/GPU x world 2 x accum 4 = effective batch 64); eval before/after sharded 2 GPU
kalibrasi: temperature per qtype fit di dev -> kalibrasi.json
catatan lisensi: campuran lisensi termasuk unknown/non-komersial; bobot di zip lokal, BELUM diunggah ke HF.
catatan: label proyek di README/manifest sudah disesuaikan; path runtime/log mentah asli masih memakai `/kaggle/working/saya-en-decisionbank` (sebelum rename ke Next-Laya), isi ilmiah tidak diubah.

Ringkas metrik overall (raw):
split stage    n      loss   acc     conf   ece    brier
dev   before  15621  1.1040  0.3625  0.3701 0.0261 0.5145
dev   after   15621  0.9152  0.5638  0.6344 0.0708 0.3960
test  before  21399  1.1589  0.3399  0.3544 0.0254 0.5585
test  after   21399  0.7322  0.6662  0.6929 0.0450 0.3235

Kalibrasi temperature di dev: dev setelah kalibrasi ECE 0.0708 -> 0.0386, Brier 0.3960 -> 0.3852;
test setelah kalibrasi justru ECE 0.0450 -> 0.0579, Brier 0.3235 -> 0.3252 (tidak generalisasi ke family test).

Test per qtype (raw before -> after):
choice 0.3752 -> 0.7158 (n 9198); score 0.1642 -> 0.5852 (n 5860); noul 0.4510 -> 0.6690 (n 6341).

Test per family (raw before -> after):
boolq 0.6151 -> 0.5086 (turun); helpsteer3_pref 0.1543 -> 0.4537; imdb 0.5010 -> 0.9021;
j11_llm_router 0.2958 -> 0.8423; mnli 0.3157 -> 0.4475; prosocial_safety 0.1609 -> 0.4327;
rules_boolean 0.4785 -> 0.5091.

Truncation MAX_LEN=512 / HEAD_MAX_LEN=256:
train 2376/24000 (9.90%); dev 3013/15621 (19.29%); test 7107/21399 (33.21%).
Per qtype test: choice 2326/9198 (25.29%), score 3045/5860 (51.96%), noul 1736/6341 (27.38%).
Test lebih banyak terpotong daripada train/dev; angka test adalah hasil di bawah protokol terpotong ini.

File ringkas: metrik.csv, metrik-ringkas.csv, kalibrasi.json, manifest.json, data-audit.json,
data-siap.csv, sampling-plan.csv, split-families.json, training-history.json, rl_agent_config-final.json,
eval-before.log, eval-after.log, train-ddp.log, status-run.csv.
Artefak lengkap (termasuk test-per-baris.csv dan bobot model/) ada di zip lokal
next-laya/results/arm1-decisionbank-nextera-hasil.zip (tidak di-commit).
