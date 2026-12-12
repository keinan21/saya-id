# 08 — Rencana katalog & benchmark Indonesia

Status: draf, 2026-12-11. Terinspirasi `awesome-system-one` (CC0).
Prinsip: satu entri = satu URL yang bisa dicek. Tanpa URL → tidak masuk.

## 1. Prinsip

1. Model, benchmark, dataset, skor dipisah ke tabel berbeda. Jangan campur.
2. Angka wajib membawa konteks: split, prompt, metrik, tanggal, sumber.
3. Kosong lebih baik daripada angka campur.
4. Lisensi = kolom wajib, bukan catatan kaki.
5. Skor vendor / pihak ketiga / own dibedakan.

## 2. Seksi

```
0. Tentang & skala verifikasi
1. Model        (Open weights / Hosted / Extraction / Encoder kecil ID)
2. Benchmark & leaderboard
3. Dataset evaluasi
4. Baseline klasik (TF-IDF, fastText, IndoBERT probe)
5. Runtime & serving
6. SDK & adapter
7. Aplikasi domain ID (scam/judi, safety, keuangan, kesehatan, pemerintah)
8. Evaluasi      (papan skor / dataset komponen / probe & studi)
9. Bacaan        (paper, survei, tulisan)
10. Model kami   (own, internal sampai rilis)
```

## 3. Skema tabel

### models
`id`, `nama`, `organisasi`, `rilis`, `kelas` (encoder/decoder/hybrid/extraction),
`param`, `arsitektur`, `base_model`, `tokenizer`, `konteks`, `bahasa` (`id`, `id-colloquial`, `jv`, `su`, …),
`bobot_url`, `akses` (open/gated/API), `lisensi`, `komersial` (Y/N/cek),
`benchmark_dilaporkan`, `status_verifikasi` (A–D), `snapshot_date`.

### benchmarks
`id`, `nama`, `versi`, `url`, `pemilik`, `tahun`, `modality`, `bahasa`, `tugas`,
`n_item`, `split` (publik/privat/sealed), `metrik`, `lisensi`, `leaderboard` (Y/N + URL),
`model_sub1b` (Y/N + daftar), `kontaminasi`, `hash`, `status_verifikasi`.

### scores (satu baris per pengukuran)
`model_id`, `benchmark_id`, `benchmark_version`, `split`, `shots`, `prompt_id`,
`metrik`, `nilai`, `stderr_ci`, `seed`, `tanggal_run`, `hardware`,
`latensi_p50/p95`, `biaya`, `ece`, `brier`, `sumber`, `jenis` (vendor/third-party/own), `catatan`.

### datasets
`id`, `nama`, `url`, `isi`, `domain`, `bahasa`, `ukuran`, `format`, `label`, `split`,
`lisensi`, `pii`, `sensitif`, `duplikat`, `kualitas`, `status_verifikasi`.

## 4. Kriteria masuk

- **Model:** bobot/API publik, ada kartu model, parameter + lisensi diketahui,
  minimal satu angka benchmark dengan URL. Prioritas <1B.
- **Benchmark:** URL + data publik atau protokol sealed jelas, metrik terdefinisi,
  lisensi, minimal satu skor publik atau skrip reproduksi, versi/hash.
- **Dataset:** lisensi, ukuran, label, split, audit PII. Scam/judi = sensitif;
  jangan distribusikan ulang tanpa dasar hukum.
- **Skor:** wajib split + prompt + metrik + tanggal + sumber.

## 5. Aturan angka

1. Jangan rata-ratakan skor dari prompt/benchmark berbeda.
2. Bedakan vendor / third-party / own.
3. Simpan versi benchmark + hash. Benchmark berubah = baris baru.
4. Kalibrasi (ECE/Brier) terpisah dari akurasi.
5. Tulis "tidak sebanding" kalau prompt/split beda.
6. Laporkan CI/seed; tidak ada → `n/a`, jangan dikarang.
7. Snapshot angka + tanggal akses, bukan tautan hidup.

## 6. Skala verifikasi

| Kode | Arti |
|---|---|
| A | dicek langsung (API/file/run) |
| B | dibaca dari paper/kartu resmi |
| C | klaim pihak ketiga |
| D | belum diverifikasi |

## 7. Slot model sendiri

- Namespace `own/<nama>/<versi>`, mis. `own/indodecide/0.1`.
- Wajib: checkpoint hash, tanggal, konfigurasi, lisensi.
- Tabel sama seperti model publik; jangan tabel terpisah.
- Fresh holdout privat + evaluasi benchmark publik.
- Status `internal` sampai rilis.
- Laporkan dua angka terpisah: publik (bisa dibandingkan) dan privat (tidak).

## 8. Status ekosistem Indonesia (snapshot 2026-12-11)

| Nama | URL | Catatan | Verifikasi |
|---|---|---|---|
| IndoNLU | https://indonlp.github.io/ + HF `indonlp/indonlu` | 12 tugas + IndoBERT family; papan skor indobenchmark (tua) | lisensi HF MIT (dicek) |
| SEACrowd | https://seacrowd.org | data hub Asia Tenggara; 434 dataset HF; tanpa papan skor | B |
| IndoMMLU | https://huggingface.co/datasets/indolem/IndoMMLU | 14.906 soal, 63 tugas; lisensi **konflik** (HF MIT vs README CC BY-NC-SA) | lisensi HF MIT (dicek) |
| IndoSafety | https://github.com/falensiazmi/IndoSafety | safety eval ID, 2.514 prompt, Apache-2.0 | B |
| IndoBERT family | https://huggingface.co/indobenchmark | base 124,5M / large 335,2M / lite 11,7M–17,7M | B |
| IndoBERTweet | https://huggingface.co/indolem/indobertweet-base-uncased | BERT Twitter ID | B |
| mmBERT | https://huggingface.co/jhu-clsp/mmBERT-small | encoder multilingual ModernBERT | B |
| Sahabat-AI / Merak / Komodo | — | LLM generatif ID, semua ≥7B | B |

Tidak terverifikasi (jangan masuk katalog dulu): IndoGLUE, KomodoBench, HaluEval-ID.

Celah: hampir tidak ada model ID publik <1B selain encoder; tidak ada papan skor
Indonesia yang fokus model kecil.
