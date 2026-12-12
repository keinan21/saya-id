# 05 — Audit data (status 2026-12-11)

Tujuan: cari dataset Bahasa Indonesia untuk penipuan (scam) + judi online, dengan
label lebih kaya dari biner.

## Sudah diverifikasi langsung (Hugging Face API)

| Query | Hasil |
|---|---|
| `spam indonesia` | **0 hasil** |
| `scam indonesia` | **0 hasil** |
| `phishing indonesia` | **0 hasil** |
| `penipuan` | **0 hasil** |
| `judi online` | 1 hasil: `treamyracle/JudiOnline-Instruct-ID` |
| `smsa` | `SEACrowd/smsa`, `kornwtp/smsa-ind-classification`, beberapa mirror |
| `SEACrowd` (filter spam/scam/toxic/judi) | `SEACrowd/id_abusive`, `SEACrowd/id_abusive_news_comment`, `SEACrowd/local_id_abusive` |

### Detail kandidat

**`treamyracle/JudiOnline-Instruct-ID`**
- Ukuran: `size_categories: n<1K` (kurang dari 1.000 baris)
- Isi: satu file `dataset_finetune_judol_indo.jsonl`, penyimpanan ~120 kB
- Metadata: download 9, like 0, dibuat 2025-11-22
- Model card: **tidak ada** ("Entry not found")
- Lisensi: **tidak tercantum**
- Kesimpulan: terlalu kecil dan tanpa dokumentasi untuk dipakai sebagai data utama.
  Berguna hanya sebagai contoh gaya bahasa.

**`SEACrowd/id_abusive` (+ varian)**
- Ini dataset **ujaran kebencian/abusive**, bukan penipuan atau judi.
- Berguna sebagai data negatif tambahan (bahasa kasar ≠ scam) atau untuk menguji
  apakah model mencampur "kasar" dengan "menipu".
- Bukan solusi utama.

**`smsa` / `smsa-ind-classification`**
- SMSA (IndoNLU) = **analisis sentimen SMS berbahasa Indonesia**, bukan spam.
- Jangan dipakai sebagai label spam; akan salah arti.

## Belum dicek (jaringan 503 & lane riset kena limit)

- **Kaggle**: `datasets?search=sms+spam+indonesia`, `judi+online`, `penipuan`,
  `phishing+indonesia`. Kaggle API butuh autentikasi; belum bisa diverifikasi.
- **GitHub**: repo dataset (`dataset judi.csv`, `dataset penipuan`), kumpulan
  benchmark Indonesia (SEACrowd sudah, yang lain belum).
- **Paper/benchmark**: pencarian "Indonesian scam detection", "judi online
  classification", "IndoBERT spam" belum dijalankan penuh.

## Risiko yang harus diantisipasi

1. **Terjemahan mesin.** Banyak "dataset SMS spam Indonesia" sebenarnya adalah
   terjemahan otomatis dari SMS Spam Collection (Inggris). Terjemahan mesin merusak
   gaya bahasa dan menghapus penanda lokal (singkatan, campur kode). Cek: apakah ada
   "klik", "promo", "minimal depo", singkatan seperti "wd", "depo", "gacor".
2. **Data pribadi.** SMS/WhatsApp asli mengandung nomor, nama, rekening.
   Wajib disensor sebelum masuk repo; jangan publikasikan teks mentah.
3. **Konten sensitif.** Judi dan penipuan = konten ilegal. Simpan sebagai data riset,
   jangan didistribusikan ulang tanpa pertimbangan lisensi/hukum.
4. **Kebocoran.** Kalau memakai dataset publik yang beredar, tekstur templat bisa
   muncul identik di train dan test.

## Rencana data minimal (kalau tidak ada dataset layak)

Target: **2.500 contoh** dengan 7 kategori.

| Sumber | Perkiraan jumlah | Catatan |
|---|---|---|
| SMS/WA penipuan yang diterima sendiri (disensor) | 200–400 | paling autentik |
| Komentar publik di IG/TikTok/YouTube yang jelas judi | 800–1.200 | ambil hanya teks, tanpa identitas |
| Laporan/berita penipuan publik (template yang beredar) | 300–500 | variasi kategori |
| Promosi sah / obrolan normal (negatif) | 800 | penting: kelas negatif harus realistis |
| Data sintetis terkontrol (guru + aturan) | 500 | hanya untuk kelas langka |

Cara labeling:
1. Aturan kata kunci untuk pra-label (cepat, kasar).
2. Guru model besar memberi label awal.
3. **200 contoh dicek manual** untuk mengukur akurasi label guru. Kalau guru salah
   >10%, labelnya harus diperbaiki, bukan dipakai apa adanya.

Pembagian:
- Train: 1.800 (dari SMS + sebagian komentar)
- Dev: 400
- Test silang: 300 dari **sumber berbeda**
- Fresh holdout: 300 (disimpan, tidak dilihat sampai akhir)

Perkiraan waktu: 3–5 hari kerja manusia, GPU hampir nol.

---

## Hasil hunt lanjutan (2026-12-11)

Cakupan: Kaggle, GitHub, HF, paper. `A` = dicek langsung, `B` = dibaca dokumen resmi,
`C` = klaim pihak ketiga, `D` = belum dicek. Halaman Kaggle kena rate limit saat hunt.

### Layak latih utama

| Dataset | URL | Baris | Label | Lisensi | Catatan |
|---|---|---:|---|---|---|
| Kaggle `yaemico/judionline` | https://www.kaggle.com/datasets/yaemico/judionline | 10.230 (6.021 non / 4.209 judi) | biner judi | Apache-2.0 | ada kolom `author` → scrub; dipakai paper IJECSA |
| Kaggle `onydrive/id-youtube-online-gambling-comments-dataset` | https://www.kaggle.com/datasets/onydrive/id-youtube-online-gambling-comments-dataset | 37.216 | biner judi, manual | CC BY 4.0 | dari tesis; scrub `author` |
| Kaggle `kyyyyy8/dataset-komentar-judi-online-di-youtube` | https://www.kaggle.com/datasets/kyyyyy8/dataset-komentar-judi-online-di-youtube | ±45.592 (33.899 non / 11.693 judol) | biner judi, manual | Apache-2.0 | angka ± belum dicek |
| HF `SEACrowd/spamid_pair` | https://huggingface.co/datasets/SEACrowd/spamid_pair | 72.874 pasangan post–komentar | intent spam | CC BY 4.0 | **A**: IG, 13 figur publik; cek subset judi/pinjol |
| HF `0xRafie/indonesian-gambling-multimodal-dataset` | https://huggingface.co/datasets/0xRafie/indonesian-gambling-multimodal-dataset | 5.028 (2.195 judi / 2.833 non) | biner judi | CC BY-NC 4.0 | **A**: multimodal FB/TikTok/X; riset non-komersial |

### Pembanding / uji silang

| Dataset | URL | Baris | Label | Lisensi | Catatan |
|---|---|---:|---|---|---|
| SMS Wibisono | https://github.com/kmkurn/id-nlp-resource · https://www.kaggle.com/datasets/gevabriel/indonesian-sms-spam | 1.143 (569 normal / 335 fraud / 239 promo) | 3 kelas | CC0 (geva) | SMS asli → sensor; satu-satunya jalur SMS penipuan |
| GitHub `michaelchen27/scam-classifier` | https://github.com/michaelchen27/scam-classifier | 1.780 (591 scam / 1.189 non) | biner scam | tanpa lisensi | SMS asli; jangan redistribusi |
| GitHub `rakan416/ner-for-fraud-identification` | https://github.com/rakan416/ner-for-fraud-identification | 4.061 entri; 1.056 BIO | NER modus penipuan | tidak tercantum | pendukung `bukti` |
| Kaggle `ahmadigardi/dataset-judol-youtube-10000` | https://www.kaggle.com/datasets/ahmadigardi/dataset-judol-youtube-10000 | 10.000 | biner + kategori + adversarial | CC0 | tampak dikonstruksi 50/50 → augmentasi saja |
| HF `SEACrowd/id_abusive` | https://huggingface.co/datasets/SEACrowd/id_abusive | ? | abusive/toxik | CC BY 4.0 | negatif pembanding, bukan negatif utama |

### Tolak / contoh gaya saja

- Terjemahan mesin: Kaggle `raflyahmadzainur/spam-dataset-indonesia`,
  `gevabriel/indonesian-email-spam`, HF `dbarbedillo/...` → jangan latih.
- Inggris/India: `ucirvine/sms_spam`, `yatinaggarwal033/whatsapp-scam-dataset`.
- Label asal tidak jelas / ND: HF `KagChi/indonesian-gambling-words`.
- Bukan data deteksi: `treamyracle/*` (QA hukum judi).
- Lisensi Unknown: `alexandrokalindra/spam-judol-dataset`, `michaelchen27`, `roberika/dataset`.

### Risiko

1. **Kebocoran**: semua dataset judol YouTube berbagi video/channel/templat. Dedup +
   group split per channel/video; tanpa itu skor palsu.
2. **PII**: username, nomor WA, rekening, nama. Scrub sebelum masuk repo.
3. **Lisensi campur**: NC/ND/Unknown. Catat per sumber di manifest.
4. **Label dangkal**: mayoritas biner; kontrak 7 kategori butuh relabel manual.
5. **Domain shift**: komentar YouTube ≠ SMS/WA. Wajib split silang + holdout 300.
6. **Negatif realistis kurang**: tambah promo sah/obrolan normal.

### Rekomendasi

1. Tulang punggung `judi_online`: onydrive + yaemico + kyyyyy8 (dedup, group split).
2. Variasi bahasa: `SEACrowd/spamid_pair`, setelah cek subset judi/pinjol.
3. Jalur SMS: Wibisono + `michaelchen27` untuk uji silang SMS↔komentar.
