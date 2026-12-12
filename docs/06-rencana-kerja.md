# 06 — Rencana kerja & anggaran

Tujuan realistis: **belajar + portofolio**, dan kalau hasilnya bagus, jadi bahan publikasi.
Artinya: utamakan pipeline lengkap dan angka yang jujur, bukan mengejar SOTA.

## Anggaran Kaggle T4×2 (30 GB total)

| Fase | Isi | Jam GPU |
|---|---|---|
| 0 | Cek data + bersihkan + dedup | 0 |
| 1 | Baseline TF-IDF + logistic regression | 0,5 |
| 2 | Probe linear di encoder beku (IndoBERT/mmBERT) | 1 |
| 3 | Latih kepala encoder, 3 seed | 1,5–2 |
| 4 | Kalibrasi + pilih ambang + evaluasi silang | 0,5 |
| 5 | Ekspor ONNX + ukur latensi + demo | 1 |
| **Total** | | **< 5 jam** |

Sisa kuota (30 jam/minggu) aman. Jangan jadwalkan eksperimen besar di akhir minggu —
kuota habis berarti tunggu Senin.

Catatan teknis Kaggle:
- T4 tidak punya bf16 → pakai `fp16` + gradient scaling.
- Flash Attention 2 tidak jalan → ModernBERT pakai SDPA (lebih lambat, tetap jalan).
- Sesi mati di 12 jam → simpan checkpoint tiap beberapa ratus langkah ke
  `/kaggle/working` atau push ke Hugging Face.
- T4×2 biasanya dihitung ~2 jam kuota per jam dinding → rencanakan wall-clock, bukan
  hanya jam GPU.

## Urutan kerja 3 minggu

**Minggu 1 — data & baseline**
1. Verifikasi Kaggle/GitHub/paper (lihat `05-audit-data.md`).
2. Kumpulkan 2.500 contoh, sensor data pribadi, buang duplikat.
3. Buat split: train / dev / test-silang / fresh-holdout.
4. Baseline: TF-IDF + logistic regression. **Catat angkanya.**
5. Zero-shot: coba bekko-400M atau GLiNER2.5-Decide pada data ini.

Keluaran: tabel baseline + contoh 100 error pertama.

**Minggu 2 — model**
6. Probe linear di encoder beku (ini sering mengejutkan: bisa mengalahkan model yang di-fine-tune).
7. Latih kepala encoder, 3 seed, simpan semua run.
8. Kalibrasi temperatur di dev; pilih ambang untuk presisi target.
9. Evaluasi: akurasi, ECE, Brier, flip rate (acak opsi 5×), cakupan.
10. Uji silang sumber (latih SMS → uji komentar, dan sebaliknya).
11. Bongkar 100 error; perbaiki data, bukan model dulu.

Keluaran: satu model + tabel hasil + catatan error.

**Minggu 3 — produk kecil**
12. Ekspor ONNX, ukur p50/p95 latensi di CPU.
13. Demo: satu halaman/CLI yang menerima teks dan menampilkan kategori + keyakinan +
    tindakan (blokir/tinjau/biarkan).
14. Tulis README hasil: apa yang berhasil, apa yang gagal, berapa biaya per 1.000 keputusan.

## Pembanding yang wajib ada

| Pembanding | Kenapa |
|---|---|
| TF-IDF + logistic regression | kalau kalah dari ini, proyeknya belum layak |
| Probe linear di encoder beku | garis dasar murah yang sering menang |
| Model publik zero-shot (bekko, GLiNER2.5-Decide) | menunjukkan nilai data domain |
| Model guru (kalau ada) | mengukur seberapa besar "meniru guru" |

## Metrik yang dilaporkan (jangan pilih sebagian)

- Akurasi per kategori + macro-F1
- ECE dan Brier (kalibrasi)
- Presisi @ cakupan (mis. "95% presisi pada 60% cakupan")
- Flip rate saat opsi diacak
- Latensi p50/p95 di CPU
- Biaya per 1.000 keputusan
- Hasil uji silang sumber (inilah angka yang paling jujur)

## Risiko

| Risiko | Mitigasi |
|---|---|
| Data tidak ada / terlalu kecil | rencana data minimal 2.500 contoh |
| Label dari guru salah | cek manual 200 contoh, ukur akurasi guru |
| Skor bagus tapi palsu | split per sumber + fresh holdout |
| Kelas judi vs scam tercampur | definisi kategori tegas (lihat `04`) |
| Data pribadi | sensor sebelum masuk repo |
| Kuota habis | fase 1–5 di bawah 5 jam |

## Keputusan yang menunggu

1. Dataset publik dipakai, atau kumpulkan sendiri? → tergantung hasil verifikasi.
2. Encoder (murah, cepat) atau Qwen3-0.6B (lebih tahan konteks)? → mulai dari encoder.
3. Perlu `bukti` (excerpt) atau cukup kategori? → tambah hanya kalau encoder sanggup.
