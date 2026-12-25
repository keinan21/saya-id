# ai-project — Model Keputusan Kecil untuk Deteksi Penipuan & Judi Online (ID)

Proyek: membangun **decision model** kecil (encoder ~150–400M atau Qwen3-0.6B) yang
membaca satu pesan lalu menjawab pertanyaan bertipe — tanpa menulis kalimat.

> **Proyek terpisah:** eksperimen Bahasa Inggris ada di folder mandiri
> [`next-laya/`](next-laya/README.md) — tujuan: membuat Laya lebih ringan dan
> lebih akurat. Tidak dicampur dengan Saya (judol Indonesia) di dokumen ini.

Konteks: riset awal dilakukan pada katalog
[awesome-system-one](https://github.com/andyrewlee/awesome-system-one) untuk memetakan
model kecil, kelemahannya, dan celah risetnya. Semua temuan dipindahkan ke folder ini.

## Isi folder

| File | Isi |
|---|---|
| `docs/01-riset-model-kecil.md` | Inventaris model <1B + angka & kelemahan yang terdokumentasi |
| `docs/02-celah-riset.md` | Celah riset yang diurutkan (novelty × kelayakan) |
| `docs/03-peta-benchmark.md` | Benchmark yang ada, siapa yang mengukur apa, matriks gap |
| `docs/04-kontrak-keputusan.md` | Rancangan kontrak keputusan untuk domain scam/judi |
| `docs/05-audit-data.md` | Hasil audit ketersediaan data (status verifikasi per 2026-12-11) |
| `docs/06-rencana-kerja.md` | Rencana 3 minggu + anggaran Kaggle T4×2 |
| `docs/07-rencana-model.md` | Arsitektur IndoBERT + kepala, loss, tahapan latihan |
| `docs/08-katalog-rencana.md` | Kerangka katalog/benchmark Indonesia |
| `catalog/README.md` | Katalog System One Indonesia v0.1 (model, benchmark, dataset) |

## Status

- Riset model & gap: selesai (4 lane, 3 berhasil, 1 macet lalu diambil alih).
- Audit data: **sebagian**. Hugging Face sudah dicek langsung. Kaggle dan GitHub
  belum terverifikasi karena akses jaringan/model terbatas saat audit.
- Belum ada kode.

## Langkah berikutnya

1. Verifikasi data Kaggle/GitHub (lihat `docs/05-audit-data.md` bagian "Belum dicek").
2. Putuskan: pakai dataset publik, atau kumpulkan 2.000–3.000 contoh sendiri.
3. Baseline murah dulu: TF-IDF + logistic regression, lalu probe linear di encoder beku.

## Artefak terpublikasi (versioning)

- **Model champion di Hugging Face:**
  [`keinan21/saya-base-v2`](https://huggingface.co/keinan21/saya-base-v2) (sebelumnya `laya-id-base-v2`, diganti nama 2026-12-12)
  — kepala Laya ditransplantasi ke IndoBERT-base, fine-tune sequential DDP 2×T4
  pada mixture 15 dataset. Metrik ketiga run (v2 sequential, v3 format-fix,
  v4 parallel) ada di folder `eval/` repo tersebut, termasuk prediksi per baris.
- **Notebook:** `notebooks/02-laya-id.ipynb` (24 sel, termasuk smoke test
  layout parallel dan jalur DDP resmi Laya). Artefak besar (`results/`) tidak
  masuk git — ambil dari HF di atas bila perlu.
- **Ringkasan hasil & diagnosis:** `docs/11-ringkasan-hasil.md`;
  metrik ringkas per run di `results-summary/`.
