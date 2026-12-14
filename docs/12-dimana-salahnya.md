# 12 — Di mana salahnya kita: sintesis 3 lane penelitian (2026-12-14)

Metode: tiga subagent paralel.
- **Lane paper (kalibrasi/kolaps):** librarian atas 7 paper di `awesome-system-one`
  (confident-not-calibrated 2612.00235, beyond-ranking 2611.11480, confidence-audit
  2611.12521, order-sensitivity 2611.31174, swap-replicate 2611.00496, compare-candidates
  2611.20335, multiple-choices 2610.29217).
- **Lane paper (head/readout):** librarian atas small-heads 2611.15592, one-offset
  2611.39674, SanSi 2610.07730, LLM-as-Jev 2610.02076, Optio 2612.04027, what-can't-Jev
  2610.24929, AdaMenu 2611.19005.
- **Lane kode:** explorer mengaudit `notebooks/02`, `notebooks/06`, `docs/11` terhadap
  source `laya.train`/`common`/`calibrate`.

Label kepercayaan: **[ARTEFAK]** = dicek langsung dari kode/hasil kita; **[PAPER]** =
hipotesis yang didukung paper, belum diuji di Saya.

## Ringkasan satu paragraf

Kolaps judol bukan satu bug. Yang paling didukung bukti: evaluasi kita bergantung pada
argmax/ECE yang menyesatkan di prior 84/16; kalibrasi tidak pernah menyentuh judol;
gain warmup kemungkinan besar offset/prior label; head fixed-row dan besar; dan dua run
gagal berbeda dari v2 justru pada interpolasi posisi 1024 + mixture v3 + effective batch.
Paper juga menunjukkan bundling pertanyaan dan pergeseran bahasa pertanyaan mengubah
jawaban diam-diam.

## Temuan terurut (paling menjelaskan → paling tidak)

### 1. Argmax/ambang 0,5 dan ECE menyesatkan pada prior timpang [ARTEFAK] + [PAPER]

- Judol holdout 84,2% bukan-judi. Akurasi "selalu bukan_judi" = 0,842. Run varian
  mendapat 0,8416 dengan MCC 0, dan seluruh 34.916 baris dijawab "bukan_judi"
  ([ARTEFAK], `results-summary/v6-...`). Akurasi dan MCC di sini tidak mengukur apa pun.
- ECE menyesatkan: run kolaps ECE 0,116 (lebih baik dari run parallel 0,559) padahal
  AUC-nya paling buruk, 0,374. Urutan ECE vs AUC antar run kita memang tidak
  berkorelasi ([ARTEFAK] tabel docs/11 seksi 12–13).
- Paper: temperature scaling tidak mengubah prediksi dan tidak membalik ranking;
  ECE rendah bukan syarat cukup (contoh Khmer ECE 0,012, AUROC 0,60); refit suhu per
  task dan per bahasa, 647–3.000 item cukup; nilai dengan ranking + certified coverage,
  bukan ECE ([PAPER] 2612.00235, teks penuh).
- Tindakan: jadikan AUC + Brier + massa P(judi) per kelas sebagai metrik utama;
  ambang hanya dari dev; laporkan akurasi pada ambang itu dan akurasi argmax 0,5
  sebagai pembanding, bukan headline.

### 2. Kalibrasi tidak pernah bisa mengoreksi prior judol [ARTEFAK]

- `split_calibration` mengambil 400 item acak dari **mixture latih** (15 task);
  `fit_temperature_map` mengelompokkan per tipe/jumlah opsi (`choice:2`, `noul:2`,
  `score:3-5`, ...). Judol tidak pernah dilatih, jadi tidak ada bucket khusus judol.
  Suhu yang di-fit (T ≈ 1,1–1,35) berasal dari puluhan item `choice` campuran.
- Temperatur hanya menskala logit; ia tidak bisa menggeser ambang untuk prior yang
  berbeda. Itu menjelaskan mengapa dua run bisa bias ke arah berlawanan
  (P(judi) rata 0,06 vs 0,7–0,8) tanpa ada yang terkalibrasi ke judol.
- Paper: satu suhu global tidak cukup untuk multibahasa; koreksi yang dibutuhkan
  berbeda per bahasa dan per jumlah opsi ([PAPER] 2612.00235). Overconfidence donor
  (ECE 0,650) sebagian besar kesalahan skala dan hilang dengan kalibrasi dua parameter
  ([PAPER] 2611.11480, abstrak).
- Tindakan: audit logit mentah per kelas sebelum suhu; fit suhu per bahasa dan per
  bucket pada holdout dev yang sah (bukan test judol); jangan andalkan `TEMP_MIN=0.5`.

### 3. Interpolasi posisi 512→1024 mengubah semua state, bukan hanya yang panjang [ARTEFAK]

- `rakit()` memperpanjang embedding posisi ke 1024 untuk **seluruh** item; teks pendek
  (mayoritas judol, median 5–10 kata) kini memakai posisi 0–50 yang direntangkan 2×.
- v2 memakai 512 posisi asli; kedua run gagal memakai 1024 terinterpolasi. Ini faktor
  yang membedakan v2 dari keduanya dan belum diuji sendirian.
- Tidak ada sitasi paper yang menjamin interpolasi tanpa fine-tune lanjutan aman untuk
  representasi; literatur justru menyebut hasil langsung biasanya terdegradasi.
- Tindakan: satu run kontrol dengan mixture v3 tetapi `max_len=512` (tanpa interpolasi)
  untuk memisahkan efek posisi dari efek data.

### 4. Gain warmup kemungkinan besar offset/prior, bukan pemahaman [PAPER]

- Warmup head-only selalu menaikkan akurasi slice kalibrasi (mis. 0,30→0,61) tetapi
  tiga teks kendali judol nyaris seri di semua run ([ARTEFAK]).
- Paper: satu konstanta prompt-independen menjelaskan mayoritas gain di 20/22 rilis;
  shared offset memberi +8,8..+10,5 poin tanpa training, sedangkan bias di logits label
  hanya +1,2 ([PAPER] 2611.39674). Confidence adalah rescaling tetap dari top
  probability, bukan estimasi ketidakpastian ([PAPER] 2611.12521).
- Tindakan: warmup **bias-only** vs head penuh vs tanpa warmup, diukur di slice
  kalibrasi, kendali judol, dan held-out mixture. Kalau kurvanya sama, gain warmup
  adalah offset.

### 5. Head fixed-row dan kebesaran [PAPER]

- Head fixed-size dengan satu baris terlatih per posisi opsi gagal di luar jumlah opsi
  training: pada 50 opsi (46 tak pernah dilihat), head fixed 23% vs readout berbasis
  konten 84–91%; di >200 opsi 73–81% ([PAPER] 2612.04027).
- Head 0,5M cosine menyamai head 27M in-domain; backbone lebih penting daripada head
  ([PAPER] 2611.15592). Head kita ±9,5M.
- Tindakan: uji kurva jumlah opsi (2/8/16/32/64/128); pertimbangkan readout berbasis
  konten (proyeksi bersama, skor dot-product) khususnya untuk MASSIVE 60 opsi.

### 6. Bahasa pertanyaan judol tidak konsisten [ARTEFAK]

- `JUDOL_Q` (Inggris) dipakai untuk holdout utama; `JUDOL_Q_ID` hanya diagnostik subset
  6.000. Sensitivitasnya besar: varian 0,683 (ID) vs 0,374 (EN); v2 0,810 vs 0,771.
- Tindakan: pilih satu bahasa yang konsisten sebagai metrik utama (ID, karena modelnya
  untuk Indonesia), dan laporkan yang lain sebagai diagnostik. Jangan bandingkan AUC
  antar run yang bahasanya berbeda.

### 7. Bundling banyak pertanyaan dalam satu panggilan mengubah jawaban diam-diam [PAPER]

- Paper confidence-audit (teks penuh) menunjukkan membundel beberapa pertanyaan dalam
  satu request bisa mengubah jawaban ([PAPER] 2611.12521). Evaluasi dan training kita
  mengumpulkan banyak pertanyaan per batch/request.
- Tindakan: saat evaluasi judol, kirim satu pertanyaan per request (atau bandingkan
  dengan bundling sebagai ablasi).

### 8. Jalur DDP dan config tidak konsisten untuk hal yang mengubah hasil [ARTEFAK]

- `GRAD_ACCUM = 4` hard-coded di script DDP; `cfg_train.grad_accum` tidak dipakai jalur itu
  ([ARTEFAK] diverifikasi: hanya `GRAD_ACCUM = 4` yang ada).
- Tiga slice kalibrasi berbeda: DDP `calib_max=400, calib_frac=0.08, seed=20260922`;
  `cfg_train` seed 0; warmup `calib_frac=0.05, calib_max=200` ([ARTEFAK]).
- Effective batch berbeda antar run: v2 64, run parallel ±224, varian ±112.
- Tindakan: satu sumber konfigurasi untuk DDP dan single-GPU; catat effective batch dan
  slice kalibrasi di manifest. Klaim "satu variabel" hanya sah setelah ini.

### 9. Dokumentasi sempat tidak akurat [ARTEFAK]

- `docs/10` seksi 6b sebelumnya mengklaim cap HOASA/hate, instruksi Indonesia, dan
  IndoNLI noul "terimplementasi" (59.786 item), padahal builder di notebook sudah
  dikembalikan ke recipe v2 (79.527 item) saat memisahkan variabel parallel.
  Sudah dikoreksi di dokumen yang sama (lihat catatan koreksi).

### 10. Hipotesis arsitektur yang TIDAK didukung sebagai obat kolaps

- Interaksi kandidat/setwise: pointwise tetap kompetitif; menambah akses kandidat tidak
  menjamin perbandingan lebih baik ([PAPER] 2611.20335, abstrak).
- Layout parallel: eksperimen kita sendiri menunjukkan lebih buruk dari sequential
  ([ARTEFAK] AUC 0,643 vs 0,771), konsisten dengan peringatan bahwa urutan opsi dapat
  diatasi tanpa melatih ulang lewat tree attention dengan penurunan ≤1,1 poin
  ([PAPER] 2611.31174, abstrak) — bukan dengan mengisolasi opsi di encoder.
- Loop readout SanSi +13,5 poin rata-rata tetapi hanya +3,1 di klasifikasi, dan backbone
  SanSi memang pre-trained untuk loop ([PAPER] 2610.07730) → eksperimen murah, ekspektasi moderat.

## Rencana uji berikutnya (satu variabel per run)

1. **E0 audit murah (tanpa training):** swap opsi/label + pertanyaan dibalik pada model
   v2 dan varian; laporkan flip rate; laporkan P(judi) per kelas per bahasa.
2. **E1 posisi:** mixture v3, `max_len=512` (tanpa interpolasi), sequential,
   batch tetap, akumulasi 8. Pembanding langsung: run parallel-1024 (0,511).
3. **E2 warmup:** bias-only vs head penuh vs tanpa warmup.
4. **E3 bahasa:** evaluasi judol dengan pertanyaan ID sebagai metrik utama di v2 dan varian.
5. **E4 head:** readout berbasis konten kecil vs head sekarang; kurva jumlah opsi.

Kriteria berhenti menebak: kalau E1 memulihkan AUC ≥ 0,7, penyebab utamanya posisi/
konteks. Kalau E1 tetap ≤ 0,55 sedangkan E3 di v2 tetap 0,81, penyebabnya bukan
arsitektur head melainkan kombinasi data/bahasa/batch, dan fokus pindah ke sana.

## Sapuan lanjutan: decision model untuk bahasa tertentu (2026-12-14)

Pencarian khusus "System One / typed decision model untuk satu bahasa" menemukan
beberapa karya yang sangat relevan, termasuk yang berbahasa Indonesia:

| karya | inti | relevansi untuk Saya |
|---|---|---|
| **Does System One Transfer?** (arXiv:2610.14112, Fadli dkk. 2026) | Evaluasi Jev & Laya-multilingual pada bahasa daerah Indonesia (NusaX-senti 12 bahasa, NusaTranslation 7). Jev lebih sering benar bila kalimat dekat leksikal ke Indonesia; memberi terjemahan Indonesia menaikkan akurasi sampai 37,2 poin; ECE tidak memburuk di bahasa daerah tetapi **AURC memburuk** (confidence kurang memisahkan benar/salah); classifier yang dilatih butuh >500 label/bahasa untuk menyamai Jev zero-shot di 9/10 bahasa NusaX; cascade Jev→IndoBERT berbasis confidence menyamai atau melampaui sistem terbaik | Paper System One Indonesia yang menentukan klaim kita. Pesan pentingnya: probabilitas bisa "jujur secara rata-rata" tapi ranking errornya melemah di luar bahasa latih. Ini pola yang sama dengan kolaps judol kita: ECE bisa wajar, AUC yang rusak |
| **Naluri** (HF jerichosiahaya/Naluri-561M-encoder, 279M/308M/561M) | Keluarga decision model kecil multibahasa di XLM-R/mmBERT; "Naluri" = bahasa Indonesia untuk instinct. System One Bench: 561M indeks 64,9, ECE 0,024; MASSIVE intent (ar) 76,5; lemah di opsi banyak (Banking77 36,5) karena 192-token option budget | Bukti bahwa keluarga model keputusan kecil multibahasa memang tren yang hidup. Kelemahan "opsi banyak" persis yang kita alami di MASSIVE |
| **XDecideBench** (arXiv:2611.01370) | Benchmark typed decision 122 bahasa (9 suite). Ambang yang di-fit di Inggris untuk 5% error justru melebihi target error di XNLI bahasa lain, bahkan Jerman/Prancis. Model terbaik di satu suite bukan yang terbaik di suite lain | Dukungan kuat untuk temuan kita: ambang 0,5 global tidak sahih; kalibrasi harus per bahasa/suite |
| **Lost in Translation, Not in Confidence** (arXiv:2611.33307) | 25 decision model open, 17 task, 14 bahasa. Indonesia hanya kehilangan ±2,3 poin akurasi, tetapi confidence turun separuh lebih sedikit; fine-tune beberapa ribu item bahasa target mempersempit, tidak menutup, celah | Indonesia termasuk bahasa "mudah" untuk model multibahasa; jadi kolaps judol kita lebih mungkin soal data/head/posisi daripada bahasa |
| **Confidence Is Not a Promise** (arXiv:2610.36311) | Audit 190 evaluasi: ambang point-estimate gagal menjaga janji akurasi; Jev kehilangan sampai 9,4 poin per locale, terbanyak di Jawa | Metodologi evaluasi yang harus kita tiru (bukan ambang naif) |
| **Chinese-Jev** (arXiv:2609.36965) | Resep decision model khusus satu bahasa: pipeline data tunggal -> target probabilitas, backbone encoder ringan, pretrain umum 10 juta contoh lalu fine-tune domain (medis/hukum/keuangan), INT8 on-device, CJ-Bench | Template paling lengkap untuk "decision model bahasa tertentu". Selisihnya: mereka 10 juta contoh latih; kita 79 ribu. Jadi skala data adalah batas nyata kita, bukan arsitektur |
| **laya-idjvsuen** (GitHub muhfalihr/laya-idjvsuen; model faall7479/laya-idjvsuen-v1/v3/v4) | Fine-tune Laya untuk Indonesia/Jawa/Sunda/Inggris + code-switching. MASSIVE intent 60 kelas: id 86,2%, jv 80,5%, su 77,2%; NusaX sentimen 76–87%; ECE turun | Bukti terdekat bahwa jalur kita (head Laya di atas data Indonesia) memang bisa menghasilkan model yang berguna. Angka MASSIVE 60-kelas 86% adalah target realistis untuk mixture kita |
| **Are typed decision models invariant to the language of their options?** (OSF pre-registration) | 48 model, 6 bahasa, manipulasi hanya bahasa opsi/keys/deskripsi | Protokol yang bisa kita contek untuk menguji apakah kolaps judol sebagian artefak bahasa pertanyaan/opsi |

Implikasi untuk rencana uji di atas: prioritas E3 (bahasa pertanyaan) naik, dan kita
punya pembanding eksternal yang jelas (laya-idjvsuen untuk MASSIVE 60 kelas; Naluri
untuk opsi banyak). Tidak ada satu pun karya ini yang memakai encoder IndoBERT untuk
typed decision, jadi posisi Saya tetap unik: kepala keputusan Laya di atas IndoBERT.
