# Next-Laya

Proyek mandiri: membuat **Laya yang lebih ringan dan lebih akurat**.

Next-Laya terpisah dari proyek **Saya** (judol Bahasa Indonesia). Notebook, data,
hasil, dan klaim Next-Laya tidak dicampur dengan Saya; jangan memakai champion Saya
sebagai klaim Next-Laya dan sebaliknya.

## Tujuan

- **Lebih ringan:** kandidat encoder lebih kecil dari Laya 322M. Arm 1 memakai
  `RikkaBotan/NexteraBERTv2-base` 128,75M + kepala Laya 2 layer = **143,72M** total.
- **Lebih akurat:** target akhir adalah akurasi lebih tinggi daripada baseline Laya
  pada arena keputusan yang sama. Arm 1 baru mengukur before (kepala acak) vs after
  pada family unseen; perbandingan langsung melawan Laya donor belum dijalankan dan
  belum diklaim.

## Arena dan aturan

- Arena arm 1: **DecisionBank English** (`jgeuter/DecisionBank`, subset
  `DecisionBank-260k`, filter bahasa Inggris), split level family unseen
  (train 83 family, dev 7 family, test 7 family).
- Hanya dataset nyata; laporkan semua angka termasuk regresi, kegagalan, skip, dan
  truncation. Tidak ada cherry-picking.
- Kaggle gratis **2×T4**; run yang diparalelkan wajib benar-benar memakai 2 GPU dan
  gagal loud bila GPU < 2. Effective batch 64 dipertahankan.
- Setiap eksperimen mengubah satu variabel dibanding arm pembanding.
- Bobot/PDF/zip tidak masuk git; artefak lokal ada di `next-laya/results/`
  (gitignored). Bobot belum boleh dirilis ke HF sebelum audit lisensi DecisionBank
  (campuran lisensi termasuk unknown/non-komersial).

## Status: arm 1 selesai (diagnostik awal)

Kernel: `muhammadyusufsintara/saya-english-decisionbank-nextera` (nama kernel lama,
T4×2, COMPLETE ±36 menit; artefak mentah/log masih memuat path lama
`/kaggle/working/saya-en-decisionbank` karena dibuat sebelum rename proyek).

| arena | tahap | loss | akurasi | ECE | Brier |
|---|---|---:|---:|---:|---:|
| dev (15.621) | before → after raw | 1,1040 → 0,9152 | 0,3625 → 0,5638 | 0,0261 → 0,0708 | 0,5145 → 0,3960 |
| test (21.399) | before → after raw | 1,1589 → 0,7322 | 0,3399 → **0,6662** | 0,0254 → 0,0450 | 0,5585 → 0,3235 |

Catatan penting: test kalibrasi suhu per qtype yang di-fit di dev justru memburuk
(ECE 0,0450 → 0,0579; Brier 0,3235 → 0,3252), regresi `boolq` (0,6151 → 0,5086),
dan 33,21% item test terpotong (`score` 51,96%). Rincian lengkap dan bacaan apa adanya:
[`docs/01-arm-decisionbank-nextera.md`](docs/01-arm-decisionbank-nextera.md).

## Isi folder

| Path | Isi |
|---|---|
| `notebooks/01-decisionbank-nextera.ipynb` | Notebook arm 1 (DDP 2 GPU training + eval paralel 2 GPU) |
| `results-summary/v1-decisionbank-nextera/` | Ringkasan hasil, manifest, log, status (committed) |
| `docs/01-arm-decisionbank-nextera.md` | Laporan arm 1 lengkap + batasan |
| `results/arm1-decisionbank-nextera-hasil.zip` | Zip lokal 255 MB termasuk bobot + prediksi per baris (tidak di-commit) |

## Langkah berikutnya (satu variabel per run)

1. **Skala data** — 24.000 → 96.000 baris dari pool 213.777, resep sama, 2 epoch.
2. **Epoch** — 2 → 4 epoch di 24.000 bila ingin cek plateau lebih murah.
3. **Truncation/panjang** — tangani test truncation 33,21% dan score 51,96% dalam
   batas posisi encoder.
4. **Baseline Laya** — ukur Laya donor pada DecisionBank English yang sama agar klaim
   "lebih ringan dan lebih akurat" punya pembanding langsung.
5. **Kalibrasi** — protokol terpisah; jangan pakai suhu fit dev untuk klaim test.
