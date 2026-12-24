# 11 — Ringkasan hasil: Laya-ID v1 (lite) dan v2 (base + mixture 15 dataset)

Status: ringkasan tertulis 2026-12-12 dari dua artefak run Kaggle
(`results/laya-id-hasil.zip` untuk v1, dan zip 253MB hasil unduhan
`kaggle kernels output muhammadyusufsintara/notebooke09b4e1c75` untuk v2).
Dokumen ini adalah titik berhenti sebelum fase perbaikan arsitektur.

## 1. Pertanyaan riset

Apakah kepala keputusan Laya (marker `[MASK]` per opsi + head transformer kecil +
scorer) yang ditransplantasi ke encoder Indonesia bisa bekerja sebagai model
keputusan umum berbahasa Indonesia, dinilai pada task tahan yang tidak pernah
dilatih: bahasa_id (identifikasi bahasa), nli_wrete (entailment), dan judol_zero
(promosi judi online, 34.916 baris penuh, zero-shot)?

## 2. Dua run yang dibandingkan — dan jebakan atribusi di dalamnya

| | v1 | v2 |
|---|---|---|
| encoder | indobert-lite (ALBERT, ~21M total) | indobert-base (~134M total) |
| mixture latih | 7 task, 15.924 baris, 36.262 item | 15 task, 43.265 baris, 79.727 item |
| tambahan v2 | — | sms_spam, indonli, hate_multilabel, ewallet_keluhan, bank_digital, mafindo_hoax, skd_casn, soal_sd |
| training | 4 epoch, 1 GPU, `finetune` upstream | 3 epoch, DDP 2×T4 (script resmi Laya), jalan 70 menit |
| loss per epoch | 0,779 → 0,603 → 0,580 → 0,619 | 0,611 → 0,491 → 0,449 |

**Peringatan atribusi:** v1 → v2 mengubah encoder *dan* mixture *dan* jumlah epoch
sekaligus. Perbaikan judol di bawah tidak bisa diklaim disebabkan oleh salah
satunya saja tanpa ablasi satu-variabel. Ini utang eksperimen yang disengaja
dibayar di fase perbaikan (seksi 5).

## 3. Hasil pada task tahan (angka resmi dari csv hasil run)

| task | donor laya-ml | v1 lite | v2 base |
|---|---:|---:|---:|
| judol AUC (penuh 34.916) | 0,731 (subset 6.000) | **0,354 (terbalik)** | **0,771** |
| judol akurasi argmax | 0,214 | 0,637 | 0,575 |
| judol MCC | 0,057 | −0,093 | +0,268 |
| judol ECE / Brier | 0,650 / 0,612 | 0,113 / 0,243 | 0,052 / 0,231 |
| judol, pertanyaan Indonesia (subset 6.000) | — | — | **AUC 0,810** |
| bahasa_id akurasi | 0,224 | 0,331 | 0,326 |
| nli_wrete AUC | 0,900 | 0,481 | 0,540 |

Fakta turunan dari `judol-per-baris.csv` v2: recall judi 84,2%
(4.654/5.529), tetapi 13.967 dari 29.415 teks bukan-judi juga diprediksi judi.
Rata-rata P(judi): teks judi sungguhan 0,573 vs bukan-judi 0,476.

## 4. Diagnosis

1. **Judol v1 terbalik, v2 membaik sebagai ranking, bukan sebagai keputusan.**
   AUC adalah metrik yang jujur di sini (0,354 → 0,771). Akurasi argmax tetap di
   bawah classifier mayoritas (0,842) karena model memprediksi "judi" jauh lebih
   sering daripada prevalensinya (15,8%) — masalah prior kelas pada prior yang
   timpang, bukan masalah diskriminasi. Temperatur global per tipe tidak
   mengoreksi prior per task.
2. **Bahasa pertanyaan berpengaruh.** Pertanyaan judol berbahasa Indonesia memberi
   AUC subset 0,810 vs pertanyaan Inggris 0,771 (penuh). Semua instruksi/kriteria
   task latih kita juga berbahasa Inggris — untuk encoder Indonesia itu handicap
   yang konsisten dengan pola ini.
3. **NLI tetap gagal meski IndoNLI masuk latih.** IndoNLI dilatih sebagai `choice`
   3 kelas; wrete adalah `noul` biner entailment dengan gaya kalimat berbeda.
   Transfer antar-format (choice → noul) tidak terjadi. Ini kegagalan format
   task, bukan (hanya) kegagalan encoder.
4. **Bahasa_id datar** (0,331 lite vs 0,326 base): keuntungan kapasitas tidak
   muncul di task ini; ECE-nya bahkan memburuk (0,022 → 0,138).
5. **Komposisi mixture timpang.** Dua task multi-pertanyaan mendominasi item:
   HOASA 22.821 item dari 2.283 ulasan, hate_multilabel 19.905 item dari 3.981
   tweet. Item ≠ teks unik; gradien didominasi dua sumber ini.
6. **Layout sequential adalah tersangka arsitektur utama yang tersisa.**
   Di layout ini opsi saling menatap dan urutan opsi mengubah skor (terukur di
   upstream: logit opsi identik menyebar 3,59 hanya karena urutan). Ditambah
   anggaran kepala yang memotong opsi panjang (kasus MASSIVE) dan state panjang
   yang terpotong di 512 token (Mafindo, IndoNLI).

## 5. Bug rekayasa yang sudah ditemukan dan diperbaiki (jangan diulang)

- Tokenizer kepala Laya (256k) dipakai untuk encoder IndoBERT (~30k) →
  `device-side assert` di kernel gather. Tokenizer kini selalu ikut encoder,
  plus pemeriksaan batas vocab sebelum forward.
- `AutoTokenizer` memilih AlbertTokenizer kosong untuk `indobert-lite`
  (repo hanya punya `vocab.txt` WordPiece) → semua teks `[UNK]` tanpa error:
  opsi collapsed di semua task dan gerbang teks kendali tidak bermakna.
  Diperbaiki dengan probe tokenizer + fallback `BertTokenizer(vocab.txt)`.
- Tensor `qtype` 2-D dan rantai `items_from_rows` tanpa `encode_item` →
  ledakan bentuk di layer kepala. Kini satu jalur: items → encode → collate.
- Gold `choice` berupa bool (bukan nama opsi) dibuang diam-diam evaluator;
  kini divalidasi skema.
- MASSIVE K=60 mustahil di anggaran kepala 256 dengan label snake_case
  (331 token, 20 label bertabrakan) → dirender terbalik (`down audio volume`).
- `AlbertModel does not support gradient checkpointing` hanya muncul saat
  encoder di-unfreeze; warmup beku tidak menyentuhnya.
- `kumpulkan` membaca `predict_batch` salah bentuk dan men-batch lintas task;
  kini grup per signature pertanyaan + `h["answers"][qid]`, terverifikasi lokal.
- Variabel `m_base` tertimpa DataFrame baseline → transplant arm kedua gagal;
  diganti `m_baseline`.
- `finetune` upstream single-device; jalur 2 GPU yang sah adalah script DDP
  resmi Laya (`torchrun --nproc_per_node=2`, primitif kanonik yang sama),
  bukan DDP tulisan sendiri.

## 6. Rencana perbaikan arsitektur (urut prioritas, satu variabel per run)

1. **Layout parallel sebagai ablasi terkontrol.** Upstream saat ini mensyaratkan
   transformers ≥5 untuk layout parallel (masker lewat `attention_mask`
   generik), dan Kaggle kita 5.x — jadi layak diuji di IndoBERT, bukan hanya
   ModernBERT. Urutan aman: smoke test 1 batch (forward+backward parallel di
   IndoBERT-base) → bila lolos, satu run penuh dengan mixture/encoder yang
   sama persis, hanya `option_layout` yang berubah. Catatan: script DDP resmi
   di notebook Laya masih sequential; jalur parallel perlu `encode_item(...,
   parallel=True)` dan meneruskan `position_ids`/`option_ids` ke forward.
   **Status: terimplementasi di notebook** — sel smoke test baru setelah
   gerbang (forward+backward parallel pada teks kendali; gagal → fallback
   sequential tercatat di status), warmup + DDP + fallback `finetune` membaca
   `PARALLEL_OK` yang sama, script DDP meneruskan `position_ids`/`option_ids`
   dan menulis `option_layout` ke config checkpoint.
2. **Perbaikan data/format tanpa mengubah arsitektur:** instruksi+kriteria semua
   task latih dalam Bahasa Indonesia; IndoNLI juga diformat sebagai `noul`
   biner entailment di samping `choice`; batasi pertanyaan per baris untuk
   HOASA (mis. ≤3 aspek/baris) dan hate_multilabel (mis. ≤3 kolom/baris) supaya
   dua sumber itu tidak mendominasi gradien.
   **Status: terimplementasi dan terverifikasi lokal** — semua builder latih
   berbahasa Indonesia (label sentimen/emosi diterjemahkan: negatif/netral/
   positif, marah/takut/senang/dst; label internal lain dipertahankan),
   IndoNLI kini 2 pertanyaan/baris (choice + `noul_entail`), HOASA maks 3
   aspek/baris berputar, hate_ml maks 3 kolom/baris berputar. Holdout
   (wrete/bahasa/judol) sengaja **tidak** diubah supaya angka sebanding v2.
   Integrasi penuh lokal: 43.265 baris latih, **59.786 item** (turun dari
   79.727 karena cap — memang tujuannya), 36.816 tahan, semua skema lolos.
3. **Atribusi encoder yang bersih:** satu run `id-lite` dengan mixture v2 yang
   sama (atau `id-base` dengan mixture v1) supaya efek encoder vs mixture
   terpisah. Tanpa ini, klaim "base lebih baik" tidak sahih.
4. **Arm arsitektur alternatif:** Bekko (`listwise`/`shared_prefix`) di atas
   IndoBERT-base dengan mixture yang sama — pembanding head yang jujur
   terhadap jalur marker Laya. Julia-1 dan Jev hanya masuk akal sebagai
   pembanding zero-shot/guru, bukan model yang dilatih ulang.
5. **Kalibrasi prior yang sahih:** koreksi ambang/prior hanya boleh diturunkan
   dari split validasi task latih, tidak pernah dari holdout judol. AUC tetap
   metrik utama; akurasi argmax dilaporkan apa adanya.
6. **Baru setelah itu:** IndoBERT-large + proyeksi 1024→768 (hanya bila ablasi
   butir 3 menunjukkan kapasitas encoder memang bottleneck), dan distilasi
   dari guru (Karpo-0.8B/Meteor lokal lebih dulu, API mahal kemudian).

Pertanyaan untuk diputuskan sebelum run berikutnya: mulai dari butir 1
(layout parallel) atau paket perbaikan cepat butir 2 dulu?

## 7. Hasil run format+parallel (2026-12-12, zip `laya-id-hasil_2.zip`) — parallel TIDAK teruji

Keputusan yang diambil: kerjakan butir 1+2 sekaligus. Hasilnya: **smoke test
parallel gagal** (alasan persisnya hanya tercetak di output cell, tidak masuk
zip — catatan statusnya generik), sehingga warmup dan training penuh memakai
**sequential** (terkonfirmasi `option_layout: sequential` di config model).
Run ini dengan demikian hanya menguji paket format butir 2. Hasilnya lebih
buruk dari v2 pada hampir semua metrik kecuali ranking yang nyaris sama:

| task | v2 base | run format (sequential) |
|---|---:|---:|
| judol AUC (penuh) | 0,771 | 0,754 |
| judol akurasi / ECE / Brier | 0,575 / 0,052 / 0,231 | 0,317 / 0,448 / 0,431 |
| judol Indonesia subset AUC | 0,810 | 0,790 |
| bahasa_id akurasi | 0,326 | 0,216 (di bawah acak 0,25) |
| nli_wrete AUC | 0,540 | 0,553 |

Mekanismenya terlihat di `judol-per-baris.csv`: model kini memprediksi "judi"
untuk 28.771 dari 34.916 baris (82%). Rata-rata P(judi) naik di kedua kelas
(judi 0,826; bukan-judi 0,676 — v2: 0,573/0,476), jadi diskriminasi (AUC)
bertahan kasar tetapi kalibrasi runtuh. Karena paket format
berubah sekaligus (instruksi Indonesia + label diterjemahkan + cap HOASA/hate
+ IndoNLI noul), penyebab tunggalnya tidak bisa diatribusikan dari run ini.

Kesimpulan fase ini:
- **v2 tetap model terbaik** dan artefak yang harus dipertahankan.
- **Run perbaikan parallel (selanjutnya):** resep data dikembalikan persis ke
  v2 (paket format dibatalkan), satu-satunya variabel baru adalah layout.
  Dua akar kegagalan smoke sebelumnya diperbaiki: sel instalasi kini
  mengunci `transformers>=5`, dan `parallel_option_masks` upstream yang
  mengembalikan dict masker khusus ModernBERT di-patch menjadi masker aditif
  4D generik agar diterima encoder BERT (patch yang sama di kernel notebook
  dan di script DDP; checkpoint parallel-BERT karenanya bergantung pada
  patch ini saat inferensi). Smoke test kini juga mencatat alasan gagalnya
  ke `status-run.csv` dan menguji bentuk 2, 5, dan 60 opsi. **Smoke gagal =
  run berhenti** (`RuntimeError` eksplisit, tanpa fallback sequential diam-diam);
  sel warmup juga menolak jalan bila `PARALLEL_OK` tidak true.
- Parallel belum teruji sama sekali; langkah berikutnya adalah membaca baris
  `SMOKE PARALLEL:` dari output cell (memuat versi transformers + alasan),
  kemungkinan besar gerbang versi transformers≥5, lalu menguji ulang dengan
  transformers 5.x terpasang — tanpa mengubah variabel lain.
- Paket format tidak dilanjutkan sekaligus; bila ingin diisolasi, uji satu
  perubahan pada satu waktu (paling murah: cap saja, lalu instruksi saja).

## 8. Hasil ablasi parallel (2026-12-12, zip `laya-id-hasil_3.zip`) — negatif

Smoke test kali ini lolos (`transformers 5.20.2`, patch masker BERT aktif di
kernel dan kedua rank DDP; config model mencatat `option_layout: parallel`),
resep data dikembalikan persis ke v2, jadi run ini adalah ablasi satu variabel
yang bersih: sequential (v2) lawan parallel. Hasilnya parallel kalah di semua
metrik judol:

| task | v2 sequential | **parallel (run ini)** | format-only (seksi 7) |
|---|---:|---:|---:|
| judol AUC penuh | **0,771** | 0,643 | 0,754 |
| judol akurasi / ECE / Brier | 0,575 / 0,052 / 0,231 | 0,287 / 0,488 / 0,470 | 0,317 / 0,448 / 0,431 |
| judol Indonesia subset AUC / akurasi | 0,810 / 0,409 | 0,698 / 0,818 | 0,790 / 0,257 |
| bahasa_id akurasi | 0,326 | 0,284 | 0,216 |
| nli_wrete AUC | 0,540 | 0,582 | 0,553 |

Mekanisme: model parallel memprediksi "judi" untuk 85,6% baris (29.870/34.916);
rata-rata P(judi) 0,801 untuk teks judi dan 0,713 untuk bukan-judi — diskriminasi
menyempit dan probabilitas bergeser jauh ke atas. Dugaan penyebab (belum
dibuktikan): (a) opsi yang tidak saling menatap kehilangan sinyal komparatif
yang dibutuhkan task choice mayoritas; (b) posisi absolut BERT yang di-reset
per opsi adalah distribusi di luar pretraining IndoBERT (beda dengan RoPE
ModernBERT tempat layout ini dirancang). Ironisnya, pada pertanyaan Indonesia
model yang sama justru condong ke "bukan_judi" (akurasi subset 0,818) — biasnya
sangat peka bahasa pertanyaan.

Kesimpulan fase arsitektur:
- **Sequential (v2) tetap champion.** Parallel ditolak untuk encoder BERT ini.
- Sisa kandidat arsitektur yang belum teruji: Bekko `listwise`/`shared_prefix`
  sebagai arm pembanding, dan diedukasi ulang dari kegagalan ini: yang
  dibutuhkan model tampaknya justru perbandingan antar-opsi, bukan isolasinya.
- Checkpoint parallel tidak boleh dipakai tanpa patch masker yang sama
  (inferensi upstream akan mengirim dict masker ModernBERT ke BERT).


## 9. Nama model: Saya — dan rencana battle supervised untuk judol

Model ini sekarang bernama **Saya** — versi Indonesia dari Laya (kepala
keputusan Laya di atas encoder Indonesia). Penggantian nama 2026-12-12:

- GitHub: `keinan21/laya-id` → `keinan21/saya-id`
- Hugging Face: `keinan21/laya-id-base-v2` → `keinan21/saya-base-v2`
  (sha tidak berubah; rename hanya mengganti nama repo)
- Nama berkas zip hasil run berikutnya: `saya-hasil.zip`
- Nama paket/library `laya` tidak berubah (itu nama pustakanya, bukan modelnya).

Alasan pergantian murni identitas/versioning; tidak ada perubahan bobot,
metrik, atau klaim. Angka-angka run lama tetap merujuk artefak historisnya
masing-masing (`laya-id-hasil.zip` dst. adalah nama berkas saat itu).

### Rencana battle yang adil: Laya vs Saya, sama-sama di-fine-tune untuk judol

Zero-shot donor bukan lawan yang seimbang (model generik memang jelek sebelum
disesuaikan — itu berlaku untuk Laya donor maupun Saya). Battle yang sahih:

1. **Satu split judol yang sama untuk kedua model.** Dari 34.916 teks judol
   terduplikasi-bersih: split terstratifikasi per label dengan pengelompokan
   teks ternormalisasi (duplikat mirip tidak boleh menyeberang), seed tetap,
   rasio disepakati sebelum training (mis. train/dev/test = 70/15/15).
2. **Kedua model di-fine-tune dari titik awalnya masing-masing** pada train
   split yang sama: donor `laya-multilingual` (322M) vs Saya base v2 (134M).
   Epoch/LR mengikuti resep yang sama-sama wajar per model; jumlah update
   dicatat apa adanya (bukan disembunyikan di balik "epoch sama").
3. **Ambang (threshold) hanya dari dev**, tidak pernah dari test. Metrik utama
   test: AUC; pendamping: F1/MCC pada ambang dev, ECE, Brier.
4. **Klaim dipisah tegas:** hasil battle ini adalah *adaptasi terawasi*
   (supervised), bukan zero-shot. Tabel zero-shot seksi 3/7/8 tetap berdiri
   sebagai catatan terpisah dan tidak ditimpa oleh angka battle.
5. Battle dijalankan sebagai notebook terpisah agar histori run zero-shot
   tidak tercampur; bobot hasil battle (bila dibuat) di-upload sebagai repo
   HF baru dengan nama eksplisit (mis. `saya-base-v2-judol-ft`), tidak
   menimpa `saya-base-v2`.

**Status: notebook battle sudah dibuat dan diperluas** —
`notebooks/03-battle-saya-vs-laya.ipynb` (19 sel): fetch Saya dari HF
(`keinan21/saya-base-v2`) dan donor dari HF, split judol 70/15/15
mengelompok per teks ternormalisasi (teruji lokal dengan fixture sintetis:
duplikat dan kelompok bentrok label tertangani, assert anti-bocor lolos),
kedua arm typed di-fine-tune dengan konfigurasi yang sama (2 epoch,
sequential, satu trainer `finetune`), ditambah classifier terawasi RoBERTa
Indonesia dan IndoBERT-base (kepala Linear biasa, split yang sama) serta
referensi zero-shot Karpo-0.8B dan Bekko-68M (arm yang gagal instalasi/
muat dicatat dilewati, bukan crash), ambang dipilih dari dev, diagnostik
pertanyaan Indonesia di akhir. Belum dijalankan di Kaggle.
Notebook battle kemudian diperluas (23 sel): arm supervised tambahan
**Julia-1** (loop fine-tune memakai modul resmi snapshot HF-nya) dan
**Bekko-68M** (CLI training resmi Bekko dari checkpoint rilis, backend SDPA,
data judol terkonversi ke JSONL Bekko) — keduanya dibungkus pencatat
"dimaksud dilewati bila gagal" supaya kegagalan toolkit tidak membunuh
arm lain; OpenJev (27B, CC BY-NC) dicatat tidak feasible di T4 dan Jev
berbayar tertutup, keduanya bukan arm.

**Pemisahan notebook (sesudahnya):** arm fine-tune Julia dan Bekko dipindah ke
notebook tersendiri `notebooks/04-julia-bekko-finetune.ipynb` (10 sel, mandiri:
pipeline split yang sama persis sehingga partisi datanya identik dengan battle,
file probs `probs-julia-ft-*`/`probs-bekko-ft-*` kompatibel untuk digabung
manual ke tabel battle). Notebook battle utama dikembalikan ke versi 19 sel
tanpa kedua arm itu.

**Notebook battle penuh (2026-12-13):** `notebooks/05-battle-penuh-saya-laya-julia-bekko.ipynb`
— satu notebook untuk keempat model (Saya, Laya donor, Julia-1, Bekko-68M), masing-masing
zero-shot lalu fine-tune, dengan data latih hanya dari tiga dataset baru:
indo-law (`score` bucket lama hukuman, amar dibuang), Lazada (`score` bintang
berimbang, CC0), dan hoaks berita (`noul` valid vs TurnBackHoax, latih internal
saja karena lisensinya custom research-only dan ada confound portal). Judol
tidak dipakai untuk training sama sekali di notebook ini — split judol battle
dipakai hanya untuk dev (ambang) dan test (vonis), jadi yang diukur adalah
transfer dari tiga dataset itu ke judol, bukan hafalan template. Logika split
dan konversi Bekko teruji lokal; jalur training Julia/Bekko belum teruji di GPU.

**Paralel penuh (sesudahnya):** keempat arm fine-tune di nb05 kini berjalan
sebagai dua worker subprocess bersamaan — GPU0: Saya lalu Julia; GPU1: Laya
lalu Bekko — bukan DDP dalam satu proses. Zero-shot keempatnya diukur dulu
berurutan di kernel utama sebelum worker diluncurkan. Kegagalan satu arm di
dalam worker dicatat di log worker-nya; evaluasi FT di kernel utama hanya
menyentuh checkpoint yang benar-benar ada.

**Uji lokal jalur integrasi (2026-12-13, CPU, venv3 torch 2.15 + transformers 5.27):**
Julia-1 (pertanyaan Indonesia): spam 0,989 / rapat 0,730 / bahas-judi 0,084 — jalan,
diskriminatif tapi rapat false-positive. Bekko-68M standalone (`inference_v0.py`
dari snapshot, tanpa pip install toolkit): jalan, tetapi ketiga teks kendali
tinggi ke judi (0,98/0,98/0,93) — zero-shot Indonesia-nya lemah. Karpo-0.8B:
**tidak feasible di T4** — paketnya mensyaratkan torch>=2.14 (Kaggle 2.11 +
pip dari PyPI 404; install benar dari git), dan jalur Qwen packed-nya
mensyaratkan flash-linear-attention/Triton (kernel SM80+). Notebook battle
diperbarui: pertanyaan primer judol kini Bahasa Indonesia di nb03/nb04/nb05
(Inggris jadi diagnostik), Bekko zero-shot memakai jalur standalone teruji,
Karpo diberi preflight yang mencatat alasan dilewatinya secara eksplisit.

**Karpo dihapus + judol di-skip (2026-12-13):** arm Karpo dibuang dari notebook
battle (tidak feasible di T4: butuh torch>=2.14 + flash-linear-attention/Triton
SM80+), dan notebook battle penuh (nb05) tidak lagi memakai judol sama sekali —
arena penilaiannya dev dari tiga dataset bersih (indolaw/lazada/hoaks), dengan
keempat arm (Saya, Laya, Julia, Bekko) zero-shot lalu fine-tune paralel
antar-GPU. Battle supervised judol di nb03 tetap ada sebagai catatan terpisah.

**Classifier ikut bertarung (nb05):** RoBERTa Indonesia
(`flax-community/indonesian-roberta-base`) dan IndoBERT-base sebagai classifier
Linear biasa per dataset (3 epoch, split aux yang sama), dilatih paralel
RoBERTa di GPU0 dan IndoBERT-base di GPU1 sesudah worker typed selesai.
Keduanya masuk tabel final yang sama (tahap `ft`, makro atas tiga dev aux).

## 10. Hasil battle penuh nb05 (aux3 saja, judol di-skip) — Saya kalah di arena transfer+FT ini

Arena: dev dari tiga dataset bersih yang sama (indolaw 501 / lazada 762 /
hoaks 886 baris). Zero-shot makro: Saya 0,423 > Laya 0,396 > Bekko 0,321 >
Julia 0,310. Sesudah fine-tune pada aux-train yang sama:

| arm FT | lazada | hoaks* | indolaw | makro |
|---|---:|---:|---:|---:|
| Julia-1 | 0,484 | 0,999 | **0,794** | **0,759** |
| IndoBERT-base-cls | 0,500 | 1,000 | 0,755 | 0,752 |
| RoBERTa-id-cls | 0,491 | 0,998 | 0,701 | 0,730 |
| Laya donor | 0,408 | 0,997 | 0,765 | 0,723 |
| Saya | 0,340 | 0,994 | 0,391 | 0,575 |
| Bekko | — | — | — | tidak jalan (lihat bawah) |

*Hoaks semua ≈1,0 karena confound portal (valid = portal arus utama,
hoaks = TurnBackHoax) — abaikan dataset ini sebagai pembeda model.

Bekko fine-tune tidak menghasilkan angka: run memakai notebook sebelum
perbaikan config (`sampling: uniform` + `epoch_fraction: 2.0` ditolak Bekko),
lalu evaluasi fallback-nya juga gagal (`IndexError`) karena checkpoint tidak
ada. Perbaikan (weighted sampling + clone source) sudah ter-push tetapi
**belum dijalankan ulang** — tidak ada angka Bekko FT yang sah sampai rerun.

Diagnosis kekalahan Saya di arena ini:
1. **Domain baru yang jauh (hukum):** indolaw Saya 0,391 vs Julia 0,794 /
   Laya 0,765 / classifier 0,70–0,75. Encoder IndoBERT yang sudah terlatih
   mixture v1/v2 mengalami interferensi saat di-FT ulang ke domain hukum
   formal dengan LR kecil (2 epoch), sedangkan donor/Julia mulai dari
   representasi generik yang lebih plastis untuk domain baru.
2. **Spesialisasi mengalahkan generalisasi di arena ini:** classifier
   per-dataset (kepala terpisah, LR head 10×) dan head bersama yang belum
   terlatih ke mixture lain beradaptasi lebih agresif daripada Saya yang
   membawa head+encoder yang sudah terkunci ke 15 task sebelumnya.
3. **Lazada memang plafonnya rendah untuk semua orang** (prediksi bintang
   eksak dari teks ulasan pendek; terbaik hanya 0,50).
4. Zero-shot tetap cerita berbeda: Saya makro terbaik (0,423) sebelum
   fine-tune — kelebihannya adalah transfer, bukan adaptasi terakhir.
   Klaim yang sahih tetap seputar itu; arena ini tidak membatalkan hasil
   zero-shot judol v2, tetapi menunjukkan batasnya: untuk domain target
   yang spesifik, model yang dispesialisasikan (atau donor segar) menang.

## 11. Permak batching + checkpointing + interpolasi posisi (nb02, belum dijalankan)

Tiga teknik yang ditambahkan ke notebook utama (02), masing-masing terverifikasi
mekanis sebelum run penuh berikutnya:

1. **Token-budget batching** di script DDP: item di-encode sekali di awal,
   lalu batch dibentuk greedy berdasarkan token padded maksimum 8.192 per
   micro-batch (maks 32 item) — item pendek masuk lebih banyak per batch,
   item panjang lebih sedikit. Teruji lokal dengan panjang sintetis campur:
   anggaran tidak pernah terlampaui, semua item terdistribusi. Ini adaptasi
   engineering dari ide dynamic padding/packing (Krell 2021; Kundu 2024),
   bukan replica packing satu-sequence mereka.
2. **Gradient checkpointing parsial** (`every_n_layers=2`) di DDP dengan
   fallback penuh bila API menolaknya — mekanisme Chen et al. 2016 dengan
   interval yang bisa diatur.
3. **Interpolasi posisi 512→1.024** untuk IndoBERT di `rakit()`:
   embedding posisi diinterpolasi linear, buffer `position_ids`/
   `token_type_ids` transformers ikut diperpanjang, `max_len` menjadi 1.024
   (kepala tetap 256). Smoke lokal (CPU, transformers 5.27): forward+
   backward sekuens 1024 finite, gradien mengalir ke baris posisi baru.
   Tanpa fine-tune lanjutan hasil interpolasi biasanya terdegradasi;
   di sini adaptasinya terjadi selama training itu sendiri.

Belum dijalankan di Kaggle — efektivitasnya terhadap metrik holdout adalah
pertanyaan run berikutnya, dibanding champion v2 (512, batch tetap 8,
checkpointing penuh).

**Bug batching token-budget (DDP abort, 2026-12-14):** run pertama dengan
token-budget batching berakhir `ProcessGroupNCCL` abort / SIGABRT. Penyebab
(dibuktikan simulasi lokal): jumlah micro-batch per epoch berbeda antar-rank
karena panjang item di shard tiap rank berbeda (contoh 22 vs 23), sehingga di
akhir epoch satu rank melakukan all-reduce sendirian dan NCCL membatalkan.
Perbaikan: jumlah langkah disinkronkan dengan `all_reduce(MIN)` sebelum
training, tiap rank memotong batch-nya ke jumlah itu, jadi semua rank
melakukan jumlah backward/all-reduce yang sama.

**Varian terkontrol (nb06, 2026-12-14):** `notebooks/06-laya-id-varian-sequential-accum2.ipynb`
(nb02 tidak diubah). Run sebelumnya mengubah banyak variabel sekaligus dan judol
jatuh ke AUC 0,511 (bahasa_id justru naik ke 0,433, nli 0,589). Hipotesis yang bisa
dihitung: token-budget batching membuat micro-batch ±28 item, sehingga dengan
grad_accum 4 total optimizer update dalam 3 epoch turun dari ±2.486 ke ±1.050 pada
LR yang sama. Varian ini mengembalikan `grad_accum=2` (±2.100 update) dan memaksa
layout sequential (parallel off), sementara token-budget dan checkpointing parsial
tetap aktif. Kalau judol pulih -> penyebabnya dinamika update; kalau tetap ~0,5 ->
penyebabnya parallel layout atau mixture v3.

## 12. Hasil run batching + parallel + 1024 + mixture v3 (2026-12-14) — dicatat apa adanya

Artefak: `results-summary/v5-batching-parallel-1024/` (metrik, status, log latih;
zip lengkap `saya-hasil.zip` ada di output kernel `muhammadyusufsintara/notebook7cce57710e`).

Setelan run: `id-base`, DDP 2×T4, 3 epoch, token-budget batching (min lintas rank
1.414 micro-batch/epoch), gradient checkpointing parsial, layout **parallel**
(smoke OK), `max_len` 1.024, mixture v3 (15 dataset latih, 43.265 baris,
79.527 item). Durasi latih DDP 44 menit. Avg loss per epoch: 0,6517 → 0,5230 → 0,4940.

| task tahan | donor laya-ml | **run ini** | champion v2 |
|---|---:|---:|---:|
| bahasa_id akurasi (ECE) | 0,224 (0,352) | **0,433 (0,071)** | 0,326 |
| nli_wrete AUC (akurasi) | 0,900 (0,833) | 0,589 (0,397) | 0,540 |
| judol AUC (akurasi, ECE, Brier) | 0,731\* | **0,511** (0,159; 0,559; 0,447) | **0,771** (0,575; 0,052; 0,231) |
| judol, pertanyaan Indonesia subset AUC | — | 0,545 | 0,810 |

\*donor diukur pada subset 6.000, bukan penuh.

Bacaan apa adanya: hasil ini **tidak seragam memburuk**. bahasa_id adalah yang terbaik
sejauh ini, NLI sedikit di atas champion, tetapi transfer judol jatuh dari 0,771 ke
0,511 (praktis acak) dan kalibrasinya buruk (ECE 0,559). Run ini mengubah beberapa
variabel sekaligus dibanding v2 (layout parallel, max_len 1.024, mixture v3,
token-budget batching, checkpointing parsial), jadi penyebabnya tidak bisa
diatribusikan dari run ini saja. Varian nb06 dirancang untuk memisahkannya.

Catatan mekanis: token-budget batching membuat micro-batch ±28 item sehingga dengan
`grad_accum=4` total optimizer update dalam 3 epoch hanya ±1.050 (v2: ±2.486) pada LR
yang sama.

## 13. Hasil varian nb06 (sequential + token-budget + grad_accum 2, 2026-12-14)

Artefak: `results-summary/v6-varian-sequential-accum2/`. Kernel:
`muhammadyusufsintara/notebook7cce57710e`. Konfirmasi: `option_layout: sequential`
di config warmup tersimpan. DDP 49 menit, 1.414 micro-batch/epoch (min lintas
rank), avg loss epoch 0,6370 → 0,5379 → 0,4766.

| task tahan | champion v2 | batching+parallel (seksi 12) | **varian nb06** |
|---|---:|---:|---:|
| judol AUC | **0,771** | 0,511 | **0,374** |
| judol akurasi / MCC / ECE | 0,575 / 0,268 / 0,052 | 0,159 / 0,011 / 0,559 | 0,842 / 0,000 / 0,116 |
| judol pertanyaan ID subset AUC | 0,810 | 0,545 | 0,683 |
| bahasa_id akurasi | 0,326 | **0,433** | 0,296 |
| nli_wrete AUC | 0,540 | 0,589 | 0,514 |

Fakta apa adanya dari `judol-per-baris.csv`: model menjawab "bukan_judi" untuk
**seluruh 34.916 baris** (konstan), P(judi) rata-rata 0,058 untuk teks judi dan
0,075 untuk bukan-judi. Akurasi 0,842 sama persis dengan classifier mayoritas,
MCC 0. Ini kolaps ke satu jawaban, bukan sekadar ranking lemah.

Kesimpulan: hipotesis "jumlah update terlalu sedikit akibat token-budget" tidak
terbukti sebagai penyebab utama. Dua run terakhir yang sama-sama buruk (0,511
parallel+accum4 dan 0,374 sequential+accum2) berbagi faktor yang berbeda dari v2
justru pada **mixture v3 dan interpolasi posisi 1024** (dan token-budget batching),
bukan pada layout atau grad_accum yang berbeda di antara keduanya. Langkah
berikutnya yang bersih: jalankan mixture v2 dengan konfigurasi training v2 persis,
lalu ubah satu-satunya variabel (mixture v3 saja), untuk memisahkan efek data dari
efek max_len/batching.

## 14. Notebook 07: E0 audit + E1 posisi 512 (2026-12-14)

`notebooks/07-e0-audit-e1-posisi512.ipynb` dibuat untuk memisahkan tersangka utama
dari docs/12:
- **E0 (tanpa training, checkpoint v2 dari HF):** tiga kondisi pada subset judol
  6.000 yang sama -- pertanyaan Inggris asli, pertanyaan Indonesia, dan opsi
  ditukar urutannya. Yang dilaporkan: AUC/ECE tiap kondisi plus **flip rate**
  (fraksi jawaban yang berubah saat opsi ditukar); flip rate tinggi berarti
  jawaban ditentukan posisi, bukan konten (arXiv:2611.00496). Hasil ditulis ke
  `out/e0-audit.json`.
- **E1 (training):** mixture v3 tetap, tetapi `max_len=512` tanpa interpolasi,
  sequential, batch tetap 8, akumulasi 4 (DDP 2 GPU, effective 64) -- satu
  variabel yang membedakan run parallel-1024 (AUC 0,511) dari champion v2
  (AUC 0,771). Varian nb06 sebelumnya juga menunjukkan kolaps (0,374) sehingga
  posisi/konteks dan dinamika batch harus dipisahkan.
Belum dijalankan di Kaggle.

## 15. Hasil notebook 07: E0 audit + E1 posisi 512 (2026-12-14)

Artefak: `results-summary/v7-e0-e1-posisi512/`.

### E0 audit pada checkpoint v2 (tanpa training, subset judol 6.000)

| kondisi | AUC | akurasi | ECE | Brier | MCC |
|---|---:|---:|---:|---:|---:|
| pertanyaan Inggris | 0,784 | 0,575 | 0,058 | 0,230 | 0,271 |
| pertanyaan Indonesia | **0,810** | 0,409 | 0,246 | 0,309 | 0,208 |
| Inggris, opsi ditukar | **0,394** | 0,158 | 0,630 | 0,541 | −0,059 |

**Flip rate en vs en_swap = 46,6%** dari 6.000 baris. Hampir separuh jawaban berubah hanya karena urutan dua opsi ditukar, dan setelah ditukar AUC jatuh di bawah acak. Ini bukti langsung bahwa keputusan model sangat bergantung posisi, bukan konten (bandingkan paper 2611.00496 dan 2611.31174). Ini juga menjelaskan mengapa AUC kita rapuh terhadap perubahan kecil: yang diukur sebagian adalah bias posisi.

### E1 training (mixture v3, max_len 512 tanpa interpolasi, sequential, batch tetap)

| | champion v2 | parallel+1024 | varian accum2 | **E1 (512, batch tetap)** |
|---|---:|---:|---:|---:|
| judol AUC penuh | 0,771 | 0,511 | 0,374 | **0,739** |
| judol akurasi / MCC / ECE | 0,575 / 0,268 / **0,052** | 0,159 / 0,011 / 0,559 | 0,842 / 0,000 / 0,116 | 0,337 / 0,134 / 0,255 |
| judol Indonesia subset AUC | 0,810 | 0,545 | 0,683 | **0,803** |
| bahasa_id akurasi | 0,326 | 0,433 | 0,296 | 0,328 |
| nli_wrete AUC | 0,540 | 0,589 | 0,514 | 0,539 |

Bacaan apa adanya:
- Mengembalikan 512 + sequential + batch tetap **memulihkan ranking judol** (0,511 → 0,739), hampir setara champion v2 (0,771). Artinya interpolasi posisi 1024 + dinamika token-budget adalah penyebab utama kejatuhan ranking, bukan head-nya.
- Kalibrasi tetap buruk (ECE 0,255 vs 0,052 v2). Menggabungkan dengan E0: kalibrasinya rapuh karena keputusan memang bergantung posisi opsi; suhu global tidak bisa menutup itu.
- Tidak ada kemunduran di bahasa_id/NLI dibanding v2 (0,328 vs 0,326; 0,539 vs 0,540).

Kesimpulan: E0 mengangkat "sensitivitas urutan" dari sumbu pinggiran menjadi masalah inti. Langkah berikutnya paling masuk akal: rata-ratakan probabilitas atas beberapa urutan opsi saat inferensi (permutation TTA) atau tree attention (2611.31174, order-invariance dengan ≤1,1 poin akurasi tanpa retraining), lalu ukur ulang AUC/ECE.

**Permutation TTA (ditambahkan ke nb07, 2026-12-14):** sel baru setelah E0
merata-ratakan probabilitas opsi atas beberapa urutan (semua permutasi bila
≤4, selain itu sampel deterministik), lalu membandingkan AUC/ECE/Brier/akurasi
satu urutan vs rata-rata, plus flip rate dan |ΔP| antar urutan; hasil ke
`out/tta-audit.json`. Logika agregasinya diuji lokal dengan agent palsu yang
sepenuhnya bias posisi: P(judi) 0,18 vs 0,82 antar urutan (flip 100%) menjadi
0,50 setelah TTA. Belum dijalankan dengan model asli.

## 16. Hasil permutation TTA (2026-12-14) — ditolak

Sumber angka: output sel TTA di kernel (tabel tercetak; `out/tta-audit.json` ada di
output kernel). Subset judol 6.000, checkpoint v2.

| kondisi | AUC | ECE | Brier | akurasi |
|---|---:|---:|---:|---:|
| Inggris, satu urutan | 0,784 | 0,058 | 0,230 | 0,575 |
| Inggris, TTA 2 urutan | **0,681** | **0,470** | 0,359 | 0,170 |
| Indonesia, satu urutan | 0,810 | 0,246 | 0,309 | 0,409 |
| Indonesia, TTA 2 urutan | 0,797 | **0,545** | 0,416 | 0,159 |

Kesimpulan: rata-rata naif atas urutan opsi **memperburuk** semua metrik yang penting
(AUC turun, ECE meledak, akurasi jatuh). Penyebabnya masuk akal bersama E0: dua urutan
memberi probabilitas yang sangat berbeda (flip rate 46,6%, AUC urutan-tukar 0,394), jadi
rata-ratanya mendorong hampir semua baris ke sekitar 0,5 -> argmax konstan dan ECE besar,
sementara informasi ranking yang tajam dari satu urutan ikut hilang. Ini konsisten dengan
literatur yang menangani order-sensitivity secara struktural (tree attention, 2611.31174),
bukan dengan merata-ratakan keluaran.

Konsekuensi untuk rencana:
- TTA naif ditutup. Order-sensitivity tetap masalah terbuka dan dilaporkan sebagai limitasi.
- Layout parallel (struktural) juga sudah diuji dan lebih buruk (seksi 8). Jadi dua obat
  murah sudah gagal; yang tersisa adalah augmentation urutan saat training (shuffle semua
  tipe, termasuk noul) yang harus diuji sebagai satu run, atau menerima limitasinya.
- Prioritas pindah ke uji klaim (notebook 08): label tak terlihat, tipe pertanyaan baru,
  domain baru, dan metrik probabilitas yang jujur.

## 17. Notebook 08: uji klaim "menerima pertanyaan/opsi baru dengan probabilitas yang bisa dipakai"

`notebooks/08-uji-klaim.ipynb` (18 sel) memecah klaim menjadi sumbu terukur, tanpa
training (checkpoint dibekukan; satu-satunya adaptasi adalah fitting suhu di dev):
- F2a opsi baru: MASSIVE scenario 18 opsi (model dilatih intent) + flip rate swap.
- F1 tipe baru: `noul` "apakah intent X?" untuk label benar vs acak, AUC pasangan.
- F2b/F3c jumlah opsi: K = 4/8/16/32/60, plus uji janji akurasi (ambang dari separuh
  pertama, batas bawah Wilson 95% di separuh kedua).
- F2c domain baru: diskursus lingkungan X (3 kelas sentimen).
- F3 kalibrasi/selektif: ECE, Brier, akurasi pada cakupan 25/50/75%.
Pembanding tiap kondisi: donor `laya-multilingual` dan mayoritas. Divalidasi lokal:
kolom MASSIVE scenario (`text`/`label_text`), parsing eco (separator `;`, BOM),
helper metrik dengan data sintetis, dan satu bug `read_csv(errors=...)` yang
diperbaiki menjadi `encoding_errors`. Belum dijalankan di Kaggle.

## 18. Uji klaim notebook 08 (2026-12-15) — mayoritas negatif untuk Saya

Artefak: `results-summary/v8-uji-klaim/uji-klaim.csv`. Checkpoint v2 dibekukan, tanpa training.

| uji | Saya | donor laya-ml | bacaan |
|---|---:|---:|---|
| A opsi baru (MASSIVE scenario 18 kelas, akurasi) | **0,028** (top3 0,15) | 0,392 (top3 0,69) | Saya di bawah acak (1/18 = 0,056); donor jauh di atas. Flip swap: 0,214 vs 0,294 |
| B tipe baru (`noul` intent X, AUC pasangan) | **0,332** | 0,757 | Saya terbalik (di bawah 0,5); donor jelas. Selisih rata P(true): −0,057 vs +0,224 |
| C P(gold) pada K=4/8/16/32/60 | 0,27 / 0,12 / 0,06 / 0,03 / 0,02 | 0,73 / 0,64 / 0,53 / 0,37 / 0,30 | probabilitas Saya turun ke 1/K (acak); donor tetap di atas acak |
| C janji akurasi (ambang dari separuh dev) | cakupan 0,27 lalu 0 (K32/K60 tidak ada baris lolos); akurasi tercapai 0,17/0,34/0,83 | cakupan 0,37–0,86; akurasi tercapai 0,75–0,98 | janji akurasi Saya gagal di semua K |
| D domain baru (eco X, akurasi 3 kelas) | 0,428 | 0,486 | keduanya lemah (acak 0,33); donor unggul tipis |

Catatan metrik (kejujuran internal): pada baris K, kolom `akurasi` adalah kesepakatan antara ambang p_gold dan jawaban benar multi-kelas, **bukan** akurasi multi-kelas; yang bisa dibaca langsung dari tabel adalah P(gold) dan AUC ranking. Tetap sama kesimpulannya: P(gold) Saya ≈ 1/K berarti opsi benar tidak dibedakan.

Kesimpulan: klaim "menerima pertanyaan dan opsi baru dengan probabilitas yang bisa dipakai" **tidak berdiri** untuk Saya dalam baterai ini; donor Laya justru menunjukkan format decision model-nya mampu. Artinya kelemahan spesifik ada di Saya (data/encoder/head-nya), bukan pada ide decision model. Ini konsisten dengan hasil battle aux3 (Saya kalah dari donor/Julia/classifier) dan memperkuat diagnosis docs/12: masalah Saya adalah transfer di luar mixture latihnya, bukan format pertanyaannya.

## 19. Notebook 09: Sailor readout (gaya Karpo/OpenJev)

`notebooks/09-sailor-readout.ipynb` (19 sel) dibangun atas usul pengguna: decision model
dengan **readout kode opsi** di decoder, bukan kepala marker Laya.
- Backbone: `sail/Sailor2-1B-Pre` (Qwen2 988M, hidden 896, 48 layer, Apache-2.0,
  15 bahasa termasuk id/jv/su), dilatih dengan **LoRA** (r=16, q/k/v/o + MLP).
- Kode opsi: `A–Z, a–z, 0–9` terverifikasi sebagai satu token di tokenizer Sailor
  (diuji lokal dengan `tokenizers`); dengan awalan spasi hanya 52 huruf, jadi batas
  aman 52 opsi per pertanyaan (aux3 dan judol semuanya ≤5).
- Skor opsi = softmax terbatas pada logits token kode opsi di posisi jawab;
  loss = cross-entropy atas kode opsi yang diberikan.
- Baseline zero-shot readout (model mentah) diukur sebelum LoRA, lalu sesudahnya,
  pada subset judol 2.000 dan dev aux3 (300 baris per dataset).
- Data latih: **mixture lengkap 15 task** (builder yang sama dengan notebook 02),
  dikonversi per pertanyaan ke item readout (state, satu pertanyaan, opsi, target),
  dibatasi `MAX_ITEM_LATIH = 15.000` agar LoRA 1B di T4 tractable. Judol hanya untuk uji.
  Konverter diuji lokal: baris multi-pertanyaan pecah jadi beberapa item, gold yang
  tidak ada di daftar opsi dibuang.
Belum dijalankan di Kaggle.

**Perbaikan nb09 sebelum run kedua:** sel mixture pertama membawa dependensi yang
tidak lengkap (`GH`, `q_choice`, `pilih`) dan sel judol yang diambil dari nb07
ternyata satu sel dengan kode rakit mixture (12KB) sehingga menanam referensi
`MIX` yang tidak ada di nb09. Kedua sel diganti: helper nb02 + builder + loop
konversi, dan loader/split judol mandiri. Diuji lokal: split judol
43.566 mentah -> 34.707 unik (4 kelompok bentrok dibuang) -> train 24.295 /
dev 5.206 / test 5.206, dengan assert anti-bocor.

**Perbaikan nb09 (run ketiga):** `get_peft_model` gagal karena `torchao` bawaan
Kaggle 0.10.0 ditolak PEFT (butuh >0.16). Solusi: sel instalasi melepas
`torchao` sehingga PEFT melewati dispatcher itu (lebih aman daripada memaksa
versi baru yang bisa bentrok dengan torch 2.11). `torch_dtype` juga diganti
`dtype` (deprecated di transformers 5). Saat run itu mixture sudah berhasil
dibangun: 78.063 item readout -> disubsample 15.000 (14 tag), split judol
test 5.206, dan 52 kode opsi terverifikasi satu token.

**Perbaikan nb09 (run keempat, OOM):** `lm_head` dihitung untuk seluruh vocab di semua
posisi (>6 GiB) sehingga CUDA OOM di T4 saat step pertama. Sekarang hidden state
diambil dulu, lalu `lm_head` hanya diterapkan pada posisi jawab tiap baris; state
dipotong 4.000 karakter agar panjang sekuens terbatas. Zero-shot sebelum OOM:
subset judol berimbang 826/826, AUC 0,8646, akurasi 0,5018 (ambang 0,5 meleset,
P(judi) rata 0,618), ECE 0,1616; aux dev makro 0,1789.

**Augmentasi urutan opsi (nb09, menerapkan docs/13):** tiap item latih disajikan dua
kali dengan permutasi opsi acak dan target dipetakan ke indeks baru (resep OpenJev:
flip rate 18,5% -> 2,3%; Karpo juga mengacak urutan opsi saat training). Head readout
huruf secara konstruksi sudah memakai baris LM-head (logits token kode), jadi butir
"inisialisasi head dari LM-head" di docs/13 otomatis terpenuhi. Koreksi prior EM
belum dipasang: butuh ambang dev judol yang sah, sementara evaluasi saat ini hanya
melaporkan AUC (tanpa ambang).

**Hasil nb09 lengkap (2026-12-15):** LoRA di Sailor2-1B-Pre selama 151 menit
(470 update, 15.000 item mixture, 52 kode opsi) memperlihatkan trade-off yang bersih:

| arm | judol AUC | judol ECE | aux dev makro |
|---|---:|---:|---:|
| sailor zero-shot | **0,8646** | **0,1616** | 0,1800 |
| sailor + LoRA mixture | 0,4650 | 0,3456 | **0,4722** |

LoRA belajar task latih dengan jelas (aux dev 2,6×) tetapi menghancurkan transfer
judol: rata-rata P(judi) jatuh 0,618 -> 0,160, mengikuti distribusi label mixture.
Ini konsisten dengan arXiv:2610.26325 (decision training task-dependent, bisa
merusak kalibrasi di luar task latih) dan dengan pola Saya: semakin banyak latihan
mixture, semakin jauh dari judol. AUC zero-shot 0,8646 adalah ranking judol terbaik
yang pernah dicatat proyek ini (subset berimbang 826/826 -- belum sebanding langsung
dengan AUC Saya 0,771 di 34.916 baris tak berimbang). Adapter ada di out/lora untuk
task yang dilatih; untuk judol, model zero-shot lebih baik.

**Klarifikasi zip nb09 + rincian aux dev:** zip hasil hanya 808 byte karena kode zip
memakai `OUT.glob("*")` satu level, sehingga folder `out/lora/` dan
`out/lora-tokenizer/` masuk sebagai entri direktori kosong (adapter 17,6M ada di
Kaggle, tidak ikut zip). Sudah diperbaiki menjadi `rglob` khusus file. Rincian aux dev
sesudah LoRA: lazada 0,0767 -> 0,5000, hoaks 0,11 -> 0,6833, **indolaw 0,3533 ->
0,2333 (turun)**, makro 0,18 -> 0,4722 -- jadi LoRA menolong dua task dan merusak yang
ketiga, sementara judol (0,8646 -> 0,4650) ikut rusak. Adapter bisa diunduh dari output
kernel dengan pola `out/lora`.

## 20. Notebook 10: uji umum dataset tak terlihat, sebelum vs sesudah fine-tune

`notebooks/10-uji-umum-unseen-sebelum-sesudah.ipynb` (17 sel) menjawab klaim "model umum"
secara langsung: checkpoint `keinan21/saya-base-v2` diukur zero-shot pada
MASSIVE scenario (18 kelas, label berbeda dari intent yang dilatih) dan
Eco-discourse X (sentimen 3 kelas berimbang) -- keduanya tidak ada di mixture latih --
lalu di-fine-tune pada mixture 15 task yang sama (sequential, 512, 2 epoch, satu GPU),
lalu diukur ulang dengan baterai identik. Tabel akhir = akurasi/ECE per arena
sebelum vs sesudah. Semua angka dilaporkan. Belum dijalankan di Kaggle.

**nb10 + arm v3-beta (2026-12-17):** notebook 10 diperluas agar tidak hanya
membandingkan Saya v2 sebelum/sesudah FT, tetapi juga memuat
`keinan21/saya-v3-beta` (Sailor2-1B-Pre + adapter LoRA, diunggah 2026-12-15)
dan mengevaluasinya di baterai arena yang sama (MASSIVE scenario 18 opsi,
Eco-discourse 3 kelas). Pembungkus `SailorReadout` meniru antarmuka
`predict_batch` Laya sehingga fungsi `baterai()` yang sama dipakai untuk ketiga
arm. Statis adapter sudah diverifikasi (config r16/alpha32/base Sailor, 672
tensor, 70,4MB, tokenizer fungsional identik); uji runtime tetap butuh GPU.
Eksekusi notebook belum dijalankan.

**Kebijakan fail-loud untuk arm model (2026-12-17):** arm v3-beta di nb10 kini
dibungkus try/except yang **melempar ulang** `RuntimeError("ARM v3-beta GAGAL: ...")`
(beserta traceback asal lewat `from e`) bila model tidak jalan. Kegagalan model
tidak boleh tercatat "dilewati" lalu tabel tetap dibaca seolah arm itu ada.

## 21. Uji umum dataset tak terlihat (nb10, 2026-12-17) — semuanya lemah

Artefak: `results-summary/v9-umum-unseen/umum-sebelum-sesudah.csv`.
Arena: MASSIVE scenario 18 kelas (chance 0,056) dan Eco-discourse 3 kelas
(chance 0,333). Semua model dibekukan kecuali "sesudah-FT" (fine-tune mixture 2 epoch).

| arm | scenario | eco | makro |
|---|---:|---:|---:|
| sebelum-FT (Saya v2) | 0,028 | 0,410 | 0,219 |
| v3-beta (Sailor+adapter) | 0,076 | 0,381 | 0,229 |
| sesudah-FT (mixture) | 0,076 | 0,398 | 0,237 |

Bacaan apa adanya: pada scenario 18 opsi, ketiga model praktis di level acak
(P(gold) rata 0,0556 = 1/18 untuk sebelum-FT; v3-beta 0,0689; sesudah 0,0556).
Eco hanya sedikit di atas acak (0,38-0,41). Fine-tune mixture menaikkan makro
hanya 0,018 dan tidak mengubah gambaran: klaim "menerima pertanyaan dan opsi baru"
belum terbukti pada skala ini. v3-beta (1B) tidak lebih baik dari Saya di arena ini.

Keterbatasan yang harus diakui: arena scenario memberi label tanpa deskripsi dan
belum ada kontrol pada label yang PERNAH dilihat. Tanpa kontrol itu, tidak bisa
dipastikan apakah modelnya lemah atau arena/prompt-nya yang terlalu sulit.
Langkah diagnostik berikutnya: evaluasi baterai yang sama pada MASSIVE intent
(label yang pernah dilatih) -- kalau di sana tinggi sedangkan scenario acak,
masalahnya generalisasi; kalau dua-duanya acak, ada bug di prompt/encoding.

## 22. Notebook 11: IndoBERT-large + DAPT + transplant berproyeksi

`notebooks/11-large-dapt-transplant.ipynb` (16 sel), keputusan 2026-12-17
("DAPT + pindah ke indobert-large"):
- DAPT di `indobert-large-p1` (24 layer, hidden 1024, 335M, vocab 30.522) pada
  Wikipedia-id + Cendol v2, sasaran 30 juta token, 1 epoch, masking 15%,
  LR 5e-5 OneCycle warmup 5%, gradient checkpointing; MLM loss 200 blok uji
  diukur sebelum vs sesudah. Korpus: Cendol v2 ternyata pasangan
  instruksi-respons (`input`/`output`), digabung sebelum di-MLM.
- Transplant: `ProyeksiEncoder` (Linear 1024->768, config dilaporkan 768)
  membungkus large, kepala Laya disalin `strict=True` dari donor, lalu tiga teks
  kendali dengan pertanyaan Indonesia dijalankan.
- Baterai klaim yang sama (scenario 18 opsi 300 baris, eco 3 kelas 300 baris)
  dibandingkan dengan angka yang sudah ada: Saya v2 0,028/0,410; v3-beta
  0,076/0,381; sesudah FT 0,076/0,398.
Estimasi: DAPT ±4 jam di T4 + battery ±20 menit. Belum dijalankan.
Catatan metodologis: proyeksi adalah variabel tambahan di atas large (harus
ditulis di laporan), dan battery memakai jawab() satu baris per forward.

**nb11 DAPT diparalelkan (2026-12-17):** DAPT dijalankan sebagai DDP dua GPU
(`torchrun --nproc_per_node=min(2,N_GPU)`), pola yang sama dengan notebook 02:
blok data disimpan ke disk, tiap rank membaca file yang sama lalu mengambil shard
`mine = blok[rank::world]` setelah dipotong ke kelipatan world size (jumlah
backward sama di kedua rank), window akumulasi dihitung identik, evaluasi MLM dan
penyimpanan encoder hanya di rank 0 dengan barrier. Battery tetap sequential
(±20 menit). Estimasi DAPT turun dari ±4 jam menjadi ±2 jam.

**Perbaikan nb11 DDP (2026-12-17):** run DDP gagal di evaluasi MLM pertama dengan
`KeyError: 'attention_mask'` -- `DataCollatorForLanguageModeling` di transformers 5
tidak mengembalikan mask. Sekarang mask dibangun eksplisit dari token bukan-padding
(`ids != pad_token_id`) di jalur eval maupun training.

## 23. Hasil nb11: DAPT large berhasil, baterai belum sah (tanpa warmup)

Artefak: `results/saya-large-hasil.zip` (out/dapt.json, korpus.json, dapt.log,
large-dapt-baterai.csv).

- DAPT (DDP 2 GPU, 57 menit, 30 juta token dari 1,3 juta teks Wikipedia+Cendol):
  MLM loss 11,17 -> 7,80 (delta -3,36) pada 200 blok uji. Kepala MLM baru dibuat
  (repo IndoBERT hanya encoder), jadi sebagian penurunan adalah fitting kepala --
  MLM loss turun bukan bukti pemahaman (lihat docs/13).
- Baterai: scenario akurasi 0,080 (p_gold 0,0557 = 1/18), eco 0,3333
  (p_gold 0,3334 = 1/3). Tepat di angka acak.
- SEBAB: baterai dijalankan tanpa warmup. Jembatan proyeksi 1024->768 dan kepala
  belum dilatih sama sekali; kepala membaca proyeksi acak. Jadi angka ini BUKAN
  vonis tentang indobert-large maupun DAPT.
- Perbaikan terpasang di nb11: sel data aux3 + warmup kepala & proyeksi
  (encoder dibekukan, 2 epoch, AdamW proj 1e-3 / kepala 1e-4) sebelum baterai.
  Rerun akan memberi angka yang bisa dibandingkan dengan Saya v2 (0,028/0,410).

**nb11 transplant lolos (2026-12-17):** `disalin strict=True: [type_emb, head,
scorer, act_head]`, 350,9M param. `pooler.* MISSING` = peringatan biasa (pooler
tidak dipakai DecisionModel). Warmup diperkeras sebelum jalan: gradient
checkpointing + `enable_input_require_grads` pada encoder beku (cegah OOM
aktivasi batch panjang), micro-batch 16->8, print shape step pertama. Format
target diverifikasi dari source laya 0.6.0: `collate_items` -> target one-hot
(N,K) float, jadi CE argmax sah untuk score/noul remedies aux3.

**nb11 OOM sesi kernel (2026-12-17):** rerun sel transplant tanpa restart kernel
gagal di `model_large.to(DEVICE)` — GPU 14,56 GiB penuh (14,34 GiB allocated),
donor Laya sendiri sudah gagal pindah ke CUDA. Penyebab: variabel kernel sesi
sebelumnya (model_large lama, optimizer warmup, graf `_loss`) masih dirujuk,
memori PyTorch tidak bebas. Bobot transplant sempat benar (350,9M, strict=True);
yang gagal hanya `.to(cuda)`. Perbaikan: restart kernel (file `dapt/` dan cache
`raw/` di /kaggle/working tetap ada, DAPT tidak diulang) + penjaga pembersih
referensi lama di awal sel transplant.

**nb11 OOM masih sesudah penjaga v1 (2026-12-17):** rerun sel transplant tetap
OOM di `.to(DEVICE)` (14,29 GiB allocated). Penjaga v1 hanya pop nama variabel;
model lama ternyata dirujuk dict `Out` IPython, frame traceback sesi, dan graf
autograd `_loss` yang menahan aktivasi. Penjaga v2 membuang semua
Module/Optimizer/tensor-CUDA dari globals, mengosongkan `Out`, dan mencetak
`GPU allocated` sesudah bersih sebagai bukti. Tetap dianjurkan restart kernel
Kaggle yang sesungguhnya dan verifikasi `memory_allocated` ~0 sebelum sel 10.

**nb11 warmup crash posisi (2026-12-17):** kontrol JUDOL sebelum warmup tampil
acau (P~0,504 semua) karena proyeksi belum dilatih -- wajar. Crash asli di forward
warmup pertama: sekuens 1024 token vs buffer posisi BERT-large 512,
`expanded size (1024) must match existing (512)` di `token_type_ids`. Fungsi
`perpanjang_posisi_bert` dari nb02 sudah ada di sel 11 tapi tidak pernah
dipanggil untuk enc_large. Dipasang tepat sebelum blok warmup.

**nb11 posisi: bukti lokal (2026-12-17):** fungsi `perpanjang_posisi_bert`
(device-aware) diuji dengan BertModel kecil transformers 5.27 + torch CPU:
512->1024, forward+backward seq 1024 finite, gradien mengalir. Jadi crash
`expanded (1024) vs (512)` = fungsi belum dipanggil di kernel Kaggle (error
identik, hash sel sama) -- bukan bug fungsi. Urutan wajib: sel 11 atas
(definisi+rakit) jalan dulu, baru snippet perpanjang, baru rerun sel 11 penuh.

**nb11 warmup jalan (2026-12-17):** `step pertama: input_ids (8,1024) |
logits (8,5) | target (8,5) | gold [1,0,1,2,0,4,0,1]` -- bentuk benar
(score 5 level indolaw). `warmup step 100 | loss 1.5145 | 609s` = 6,1 dtk/step
(batch 8 x 1024, encoder beku + checkpointing, 1 GPU). Kontrol JUDOL pra-warmup
P~0,498-0,499 acak wajar. Total warmup 2 epoch x 19.741 aux / 8 = ~4.900 step
~= 8 jam -- terlalu lama untuk Kaggle free; opsi: potong ke ~1.500 step
(1/3 epoch acak) sudah cukup untuk menyelaraskan proyeksi+kepala.

**nb11 warmup dibatasi 600 step (2026-12-17):** step 200 loss 1,1477 (dari
1,5145 step 100) -- proyeksi+kepala sudah menyelaraskan. 2 epoch penuh
(~4.936 step, ~8 jam) dipotong menjadi maks 600 step (~12.000 item acak,
~61 menit); cap dipasang di kode sebagai `WARMUP_MAKS_STEP`.

**nb11 device-mismatch posisi (2026-12-22):** kontrol JUDOL pra-warmup crash
`index is on cpu, other on cuda` di gather `token_type_ids`. Penyebab: snippet
perpanjang versi lama (arange tanpa device) meninggalkan `position_ids` CPU vs
`token_type_ids` CUDA di encoder yang sudah pernah diperpanjang sebagian.
`perpanjang_posisi_bert` diperbaiki: buffer selalu direbuild device-aware
(bukan early-return saat embedding sudah 1024), penjaga dipindah SEBELUM
kontrol JUDOL. Diuji lokal: forward+backward 1024 finite, panggilan ke-2
idempoten (False, tidak crash).

**nb11 warmup diparalelkan DDP 2 GPU (2026-12-22):** loop inline single-GPU
(batch 8, ~6 dtk/step, 600 step ~= 61 mnt) diganti script `warmup_ddp.py`
(pola sama DAPT sel 7): item warmup (4.800 baris aux acak) disimpan ke
`item_warmup.pt` di kernel, di-shard per rank, `torchrun --nproc_per_node=2`.
Tiap rank me-rebuild transplant (encoder dapt + proyeksi + kepala donor
strict), encoder BUKU di kedua rank, hanya proj+kepala dilatih dan
disimpan rank 0 ke `warmup.pt` (+ `out/warmup.json`); launcher kernel memuatnya
ke `model_large` sebelum baterai. Estimasi ~30 mnt. Loop inline lama
diarsipkan di git history; sel 11 sekarang berakhir di kontrol JUDOL.

**Aturan keputusan nb11 (2026-12-22):** kalau baterai sesudah warmup DDP jelek
(di bawah Saya v2 scenario 0,028 / eco 0,410), warmup dikembalikan ke cara lama
(loop inline single-GPU, sebelum commit 2074106) sebagai kontrol: inline bagus
= vonis DDP warmup; inline ikut jelek = vonis encoder large+DAPT, balik ke
champion v2. DAPT DDP sel 7 tidak disentuh (sudah terbukti).

## 24. Hasil final nb11: large+DAPT sesudah warmup DDP = sampah acak

Artefak: `results/saya-large-hasil.zip` (out/dapt.json, warmup.json,
large-dapt-baterai.csv, dapt.log, warmup.log; korpus sama seperti run pertama:
1,30 juta teks, 30 juta token).

- DAPT (56,8 mnt DDP 2 GPU): MLM loss 11,17 -> 7,80 (delta -3,36).
- Warmup DDP (31,6 mnt, 300 step/rank, batch efektif 16 = 4.800 item, encoder
  beku): loss 1,2760 (step 50) -> 1,0511 (100) -> 1,2951 (150) -> 1,2381 (200)
  -> 1,1639 (250) -> 1,3784 (300, micro-batch terakhir). Loss berisik antar
  micro-batch tapi jelas di bawah acak -- proyeksi+kepala menyelaraskan.
- Baterai: scenario akurasi 0,0333, p_gold 0,0555 (=1/18); eco 0,3533,
  p_gold 0,3334 (=1/3). Tepat acak di kedua arena.
- Pembanding: Saya v2 scenario 0,028 / eco 0,410; v3-beta 0,076 / 0,381.
  Large+DAPT tidak lebih baik di arena mana pun; eco lebih rendah dari v2.

**Vonis:** jalur large+DAPT gagal di arena ini (setelah kontrol warmup
inline lama bila dijalankan). Jangan ulangi DAPT large. Champion tetap
`keinan21/saya-base-v2`. Pilihan sesudahnya per docs/13: mmBERT-base +
DAPT kecil, atau fine-tune mixture joint (bukan transplant).

**nb12 v2+augmentasi urutan dibangun ulang (2026-12-24):** lanjut dari
`keinan21/saya-base-v2`, satu variabel = `draw_option_order` semua tipe
(choice/score/noul) di jalur DDP nb02@a234d0c + `TrainConfig.shuffle_options`
fallback. Script DDP persis resep v2 (micro-batch 8, grad_accum 4, 3 epoch,
LR 2.5e-5/1e-4, sequential, kalibrasi 8%/400/20260922, gradient checkpointing
penuh; tanpa token-budget batching / checkpoint parsial `every_n_layers=2`).
DDP membangun `train_items.pt` sekali di kernel, tetapi meng-encode ulang tiap
batch tiap epoch sehingga `draw_option_order` mengundi ulang urutan tiap item
tiap epoch secara deterministik dari rank+epoch; fallback single-GPU juga
mengundi ulang tiap epoch. Protokol evaluasi: judol utama pertanyaan Indonesia
`JUDOL_Q_ID` penuh 34.916 baris, diagnostik Inggris `JUDOL_Q` subset berimbang
6.000 terkunci (seed=13), holdout `nli_wrete`+`bahasa_id`, audit E0 choice-based
`id`/`id_swap` (utama) dan `en`/`en_swap` (diagnostik) sebelum/sesudah, plus
baterai tak terlihat scenario/eco. Ukuran sukses: flip swap turun dari 46,6% v2,
scenario/eco tidak memburuk, judol AUC holdout tidak runtuh. Sudah dijalankan; hasil dan vonis di §25.

## 25. Hasil nb12: v2 + augmentasi urutan opsi (satu variabel) — ditolak

Artefak: `results-summary/v11-v2-augmentasi-urutan/` (metrik before/finetune/
gabungan, ID/EN, E0 audit, baterai, manifest, status, log latih, script DDP);
zip lengkap `results/saya-v2aug-hasil.zip` (253 MB; berisi bobot
`model/model.safetensors` + encoder/tokenizer + mixture + per-baris; tidak
di-commit ke git). Kernel: `muhammadyusufsintara/saya-v2-augmentasi-urutan-opsi`
(fresh run T4×2, internet ON), status COMPLETE ±67 menit total. Latih DDP
2 GPU 3 epoch = 3.735,5 dtk (±62 menit), 79.326 item latih, 400 kalibrasi,
39.663/rank; 15 task latih + 2 task tahan + judol termuat, tidak ada item gugur,
tidak ada arm gagal, tidak ada dataset gagal. Suhu terkalibrasi
`[4,995, 4,752, 4,127]`. Satu-satunya perubahan dari resep v2:
`draw_option_order` semua tipe (`choice`/`score`/`noul`) tiap item tiap epoch,
deterministik per rank+epoch.

### Arena utama: judol pertanyaan Bahasa Indonesia (protokol konsisten)

`JUDOL_Q_ID` penuh 34.916 baris (bukan dibandingkan dengan angka EN historis
0,7713 — berbeda bahasa pertanyaan; pembanding sah adalah v2-before di run ini):

| metrik (n=34.916) | v2-before | **v2aug** | delta |
|---|---:|---:|---:|
| AUC | **0,8014** | 0,7176 | −0,0838 |
| akurasi | **0,4090** | 0,2861 | −0,1229 |
| ECE | **0,2473** | 0,4261 | +0,1788 |
| Brier | **0,3099** | 0,4026 | +0,0927 |
| MCC | **0,2117** | 0,1397 | −0,0720 |
| F1 makro | **0,4020** | 0,2857 | −0,1163 |
| p_gold | 0,4743 | 0,4061 | −0,0682 |

Diagnostik Inggris `JUDOL_Q`, subset berimbang terkunci 6.000 baris (seed=13):

| metrik (n=6.000) | v2-before | **v2aug** | delta |
|---|---:|---:|---:|
| AUC | **0,7840** | 0,6521 | −0,1319 |
| akurasi | **0,5753** | 0,1847 | −0,3906 |
| ECE | **0,0577** | 0,6705 | +0,6128 |
| Brier | **0,2297** | 0,6117 | +0,3820 |
| MCC | **0,2713** | 0,0620 | −0,2093 |
| p_gold | 0,5322 | 0,2759 | −0,2563 |

Sanity check protokol: v2-before E0 kondisi `id` pada subset 6.000 menghasilkan
AUC 0,8098, sama persis dengan `results-summary/v2/metrik-judol-pertanyaan-id.csv`
(0,8098); v2-before E0 `en` = 0,7840 dan flip EN 0,4662 sama dengan audit v7
(`0,784`, flip `0,4662`).

### Holdout non-judol dan baterai tak terlihat

| task | metrik | v2-before | **v2aug** |
|---|---|---:|---:|
| bahasa_id (n=1.600) | akurasi | **0,3256** | 0,2400 |
| | ECE / MCC | **0,1379** / **0,1091** | 0,2126 / −0,0175 |
| | top3 | 0,7406 | **0,7525** |
| nli_wrete (n=300) | akurasi | **0,4200** | 0,3900 |
| | AUC | 0,5403 | **0,5591** |
| | ECE / Brier | **0,3774** / **0,4086** | 0,4663 / 0,4631 |
| | MCC | **0,0433** | −0,0373 |
| unseen_scenario (n=500, acak 1/18) | akurasi | **0,0280** | 0,0240 |
| | ECE / p_gold | **0,0283** / 0,0556 | 0,0328 / 0,0557 |
| | MCC | −0,0035 | −0,0172 |
| unseen_eco (n=887, acak 1/3) | akurasi | **0,4104** | 0,4014 |
| | ECE / MCC | **0,0886** / **0,1448** | 0,1268 / 0,1096 |
| | F1 makro | 0,3592 | **0,3913** |

Tidak ada arena yang membaik secara berarti; kenaikan kecil hanya bahasa_id
top3 (+0,012), NLI AUC (+0,019, masih dekat acak), dan F1 eco (+0,032) sementara
akurasi/ECE/MCC ketiganya turun.

### Audit E0 (swap urutan opsi, subset yang sama)

| kondisi | v2-before AUC / akurasi | v2aug AUC / akurasi |
|---|---:|---:|
| ID normal | **0,8098** / **0,4092** | 0,7237 / 0,2820 |
| ID swap | 0,5726 / 0,1583 | **0,6528** / **0,3795** |
| EN normal | **0,7840** / **0,5753** | 0,6521 / 0,1847 |
| EN swap | 0,3935 / 0,1577 | **0,5537** / **0,2460** |

- Flip ID vs ID_swap: 26,80% → **21,22%** (mean |ΔP| 0,2154 → 0,1461).
- Flip EN vs EN_swap: 46,62% → **7,25%** (mean |ΔP| 0,2986 → 0,1375).

### Bacaan apa adanya

Flip swap memang turun, terutama EN, tetapi **bukan perbaikan keputusan**:
- Di ID, urutan normal justru memburuk dan urutan swap menjadi lebih baik
  (AUC swap 0,5726 → 0,6528; akurasi swap 0,1583 → 0,3795). Di EN, urutan
  normal jatuh (AUC 0,7840 → 0,6521; akurasi 0,5753 → 0,1847) dan swap naik
  (0,3935 → 0,5537) tetapi tetap di bawah normal. Jadi bias urutan tidak
  hilang; preferensinya bergeser, dan kualitas normal-order malah rusak.
- `judol-per-baris.csv` v2aug (ID penuh) menjawab "judi" untuk **30.174/34.916
  (86,4%)** padahal gold "bukan_judi" 29.387 (84,2%); rata-rata P(judi) 0,683,
  p_gold 0,406. Model condong ke kelas minoritas; AUC masih 0,7176 (ranking
  tersisa) tetapi ambang/kalibrasi rusak (ECE 0,4261).
- Flip rendah hanya mengukur perubahan kelas pada ambang 0,5; model yang
  condong ke satu sisi ambang bisa rendah flip tanpa keputusan lebih benar.
  Karena itu kriteria "flip turun" tidak boleh berdiri sendiri tanpa AUC,
  akurasi, dan ECE.

**Vonis:** nb12 **ditolak**. Satu variabel augmentasi urutan opsi semua tipe
pada resep v2 tidak memperbaiki model dan merugikan hampir semua arena
(judol ID AUC −0,084, akurasi −0,123; bahasa_id −0,086; NLI akurasi −0,030;
scenario/eco sedikit turun). Champion tetap `keinan21/saya-base-v2`. Ini
menolak resep konkret ini, bukan membuktikan augmentasi urutan tidak berguna
pada kondisi lain; penyebab kegagalan belum dipisahkan dan tidak diklaim.
Bobot v2aug tidak diunggah ke HF karena bukan champion; tersimpan di zip lokal.

## 26. Hasil nb13: koreksi prior EM tanpa label pada v2 beku (post-hoc) — ditolak

Artefak: `results-summary/v12-koreksi-prior-em/` (`metrik-prior.csv`,
`sensitivitas-pi-sumber.csv`, `estimasi-prior.json`, `manifest.json`,
`status-run.csv`, README); zip lengkap `results/saya-prior-em-hasil.zip`
(1,33 MB; berisi `per-baris-id.csv` + output lain; tidak di-commit).
Kernel: `muhammadyusufsintara/saya-koreksi-prior-em` (T4×2, tanpa training),
status COMPLETE ±7 menit. Checkpoint beku `keinan21/saya-base-v2`; satu
variabel = koreksi prior Saerens et al. + estimasi prior target dengan EM
tanpa label. Tidak ada training, data latih baru, atau bobot baru.

Protokol dikunci sebelum hasil: arena utama judol pertanyaan Bahasa Indonesia
`JUDOL_Q_ID` penuh 34.916 baris (ambang 0,5); diagnostik Inggris `JUDOL_Q`
subset terkunci 6.000 baris (seed=13); prior sumber utama `pi_s = 0,5` (netral
biner) + sensitivitas {0,2; 0,5; 0,8}; dua mode evaluasi: transduktif pada
himpunan evaluasi tanpa label dan split dev 6.000 → test 28.916 acak murni
tanpa label (seed=20261224); oracle prior label asli hanya diagnostik, bukan
deployabel. Sanity check mentah ID: AUC 0,8014, ECE 0,2473, Brier 0,3099,
p_gold 0,4743 identik dengan nb12; akurasi 0,4087 vs 0,4090 dan F1/MCC beda
0,0002–0,0003 karena 14 baris ber-p_judi tepat 0,5 (ambang ≥0,5 memilih
`judi`, Laya memilih `bukan_judi`). EN mentah juga cocok dalam pembulatan
(AUC 0,7840, ECE 0,0577, Brier 0,2297).

### Arena utama: judol ID penuh 34.916 baris

| metrik (n=34.916) | mentah | EM transduktif | oracle prior asli (diagnostik) |
|---|---:|---:|---:|
| AUC | 0,8014 | 0,8014 | 0,8014 |
| akurasi@0,5 | 0,4087 | 0,1584 | **0,8579** |
| ECE | 0,2473 | 0,8416 | **0,1009** |
| Brier | 0,3099 | 0,8416 | **0,1176** |
| MCC | 0,2115 | 0,0000 | **0,3110** |
| F1 makro | 0,4017 | 0,1367 | **0,6115** |
| p_gold | 0,4743 | 0,1584 | 0,7108 |
| rata-rata P(judi) | 0,6000 | 1,0000 | 0,2496 |
| prediksi judi | 25.613 | 34.916 | 1.577 |
| pi_hat | — | 0,999999999 (99 iter) | 0,158351 (oracle) |

Split dev→test out-of-sample (dev 6.000, test 28.916; prior judi asli dev
0,1610, test 0,1578): test mentah akurasi 0,4079, AUC 0,8040, Brier 0,3099,
MCC 0,2129; EM di-fit di dev tanpa label memberi `pi_hat = 0,999999999`
(97 iter) dan pada test akurasi 0,1578, AUC 0,8040, Brier 0,8422, MCC 0,
P(judi) rata-rata 1,0000 — seluruh 28.916 test dijawab `judi`.

Sensitivitas `pi_s` (transduktif): di ID semua nilai kolaps — `pi_s=0,2` →
`pi_hat=1,0` (14 iter), `pi_s=0,5` → `1,0` (99 iter), `pi_s=0,8` → `0,0`
(31 iter, semua `bukan_judi`, akurasi 0,8416, ECE 0,1584, Brier 0,1584,
MCC 0).

### Diagnostik: judol EN subset 6.000 baris

| metrik (n=6.000) | mentah | EM transduktif | oracle prior asli (diagnostik) |
|---|---:|---:|---:|
| AUC | 0,7840 | 0,7840 | 0,7840 |
| akurasi@0,5 | 0,5748 | **0,8468** | 0,8417 |
| ECE | **0,0577** | 0,1600 | 0,0794 |
| Brier | 0,2297 | 0,1424 | **0,1213** |
| MCC | **0,2709** | 0,1696 | 0,0000 |
| F1 makro | **0,5306** | 0,5107 | 0,4570 |
| p_gold | 0,5322 | 0,6503 | 0,7461 |
| rata-rata P(judi) | 0,4916 | 0,3142 | 0,1620 |
| prediksi judi | 3.209 | 77 | 0 |
| pi_hat | — | 0,314175 (464 iter) | 0,158333 (oracle) |

Di EN, `pi_s=0,5` tidak kolaps (estimasi 0,314 vs prior asli 0,158);
`pi_s=0,2` tetap kolaps ke `pi_hat=1,0` dan `pi_s=0,8` ke `0,0`. Meski
akurasi dan Brier EN membaik, ECE justru memburuk (0,0577 → 0,1600), MCC
turun (0,2709 → 0,1696), dan F1 makro turun (0,5306 → 0,5107); bukan
perbaikan menyeluruh, apalagi arena utama ID kolaps.

### Bacaan apa adanya

- AUC identik persis di semua metode (0,8014 ID; 0,7840 EN), sesuai teori:
  koreksi prior hanya transformasi monoton posterior, mengubah ambang dan
  skala probabilitas, bukan ranking. Semua perubahan akurasi/Brier/ECE/MCC
  murni efek ambang/kalibrasi.
- **Arena utama gagal total.** EM tanpa label pada ID berkonvergensi ke batas
  `pi_hat≈1` baik transduktif maupun dev→test, menjawab `judi` untuk semua
  34.916 baris; akurasi 0,1584 = baseline minoritas, Brier/ECE 0,8416, MCC 0.
  Semua `pi_s` yang diuji kolaps ke satu kelas. Metode tidak bisa dipakai.
- Oracle dengan prior asli menunjukkan masalah kalibrasi/prior memang nyata:
  akurasi 0,8579 vs 0,4087, MCC 0,3110 vs 0,2115, Brier 0,1176 vs 0,3099,
  ECE 0,1009 vs 0,2473 — tetapi memakai label target, tidak deployabel.
  Dengan `pi_s=0,5` yang jauh dari distribusi keluaran v2 (rata-rata P(judi)
  mentah 0,600 padahal prior asli 0,158), titik tetap EM terdorong ke batas.
  Ini menolak resep EM tanpa label ini pada v2, bukan membuktikan semua
  koreksi prior tidak berguna; koreksi dengan prior target berlabel/dev sah
  adalah eksperimen terpisah.
- **Vonis:** nb13 **ditolak** sebagai metode deployabel; champion tetap
  `keinan21/saya-base-v2`. Tidak ada bobot baru yang dibuat/diunggah. Butir 2
  docs/13 ditandai teruji dan ditolak pada protokol ini.

## 27. Hasil nb14: pivot Inggris DecisionBank + NexteraBERTv2-base (arm 1, 2026-12-24)

Artefak: `results-summary/v14-english-decisionbank/` (`metrik.csv`,
`metrik-ringkas.csv`, `kalibrasi.json`, `manifest.json`, `data-siap.csv`,
`training-history.json`, `eval-before.log`, `eval-after.log`,
`train-ddp.log`, `status-run.csv`, README); zip lengkap lokal
`results/saya-en-decisionbank-hasil.zip` (255 MB; berisi juga
`test-per-baris.csv` dan bobot final; tidak di-commit). Kernel:
`muhammadyusufsintara/saya-english-decisionbank-nextera` (T4×2, status
COMPLETE, ±36 menit termasuk unduh data + training ±24,8 menit). Pivot
diagnostik Inggris arm pertama; **judol zero-shot tidak dievaluasi di run ini
dan champion judol tetap `keinan21/saya-base-v2`**.

Protokol dikunci sebelum hasil: `jgeuter/DecisionBank` @ `fbeee677` subset
`DecisionBank-260k`, filter Inggris `language == "en"` atau (`language is None`
dan `family != "j11_multilingual"`) = 250.797 baris; split level family unseen:
test 7 family (21.399), dev 7 family (15.621), train 83 family; sampel latih
24.000 (choice 15.453 / noul 5.819 / score 2.728), seed 20261224; 0 skip.
Encoder `RikkaBotan/NexteraBERTv2-base` @ `4c7e93df` (768 hidden, 20 layer,
128,75M) + head Laya 2 layer (total 143,72M), full fine-tune soft CE 2 epoch,
LR encoder 2,5e-5 / head 1e-4, cosine, min LR 1e-6, AdamW wd 0,01, grad clip
1,0, fp16 autocast, gradient checkpointing encoder dalam + head, `MAX_LEN=512`,
`HEAD_MAX_LEN=256`, tanpa augmentasi urutan/LoRA/encoder beku. Training dan
evaluasi before/after memakai **DDP 2 GPU sekaligus** (`torchrun
--nproc_per_node=2`); effective batch 64 = micro 8/GPU × 2 GPU × accum 4;
`find_unused_parameters=True`, `no_sync` pada microstep non-update. Eval 2
GPU sharding urut panjang `order[rank::2]` lalu merge per indeks asli.

Bug yang muncul dan diperbaiki: attempt pertama kernel ERROR sebelum training
di eval-before karena layer `swa` remote encoder memanggil FlexAttention
terkompilasi Triton; di T4 gagal `No valid triton configs ... OutOfMemoryError:
out of resource: triton_tem_fused_flex_attention_0 Required: 65536 Hardware
limit:65536`. Perbaikan (commit `883f2ab`): `paksa_sdpa(model)` menyetel
`HAS_FLEX_ATTENTION=False` pada modul remote encoder sehingga layer `swa`
memakai fallback SDPA (numerik setara); dipasang di gate, loader checkpoint,
script training, dan script eval. Attempt kedua COMPLETE; gate save/reload
`max_diff=9,49e-6`, smoke fwd+bwd DDP lolos (`loss=1,1166`,
`encoder_grad_norm=0,4260`, 253 grad encoder / 31 grad head).

### Metrik overall (dev & test, family unseen)

| split | tahap | n | loss | akurasi | mean conf | ECE | Brier | Brier top1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| dev | before (head acak) | 15.621 | 1,1040 | 0,3625 | 0,3701 | 0,0261 | 0,5145 | 0,2072 |
| dev | after raw | 15.621 | 0,9152 | 0,5638 | 0,6344 | 0,0708 | 0,3960 | 0,1950 |
| dev | after calibrated | 15.621 | 0,8863 | 0,5638 | 0,5764 | **0,0386** | **0,3852** | **0,1892** |
| test | before (head acak) | 21.399 | 1,1589 | 0,3399 | 0,3544 | 0,0254 | 0,5585 | 0,2049 |
| test | after raw | 21.399 | **0,7322** | **0,6662** | 0,6929 | **0,0450** | **0,3235** | **0,1666** |
| test | after calibrated | 21.399 | 0,7405 | 0,6662 | 0,6231 | 0,0579 | 0,3252 | 0,1695 |

### Test per qtype (raw before → after)

| qtype | n | akurasi before → after | loss after | ECE after | Brier after |
|---|---:|---:|---:|---:|---:|
| choice | 9.198 | 0,3752 → **0,7158** | 0,5777 | 0,0338 | 0,3056 |
| score | 5.860 | 0,1642 → **0,5852** | 1,1402 | 0,1050 | 0,3466 |
| noul | 6.341 | 0,4510 → **0,6690** | 0,5792 | 0,0359 | 0,3282 |

### Test per family unseen (raw before → after)

| family | n | akurasi before → after | loss after | ECE after |
|---|---:|---:|---:|---:|
| boolq | 2.094 | 0,6151 → **0,5086** (turun) | 0,7027 | 0,0259 |
| helpsteer3_pref | 2.094 | 0,1543 → 0,4537 | 1,4310 | 0,1515 |
| imdb | 2.094 | 0,5010 → 0,9021 | 0,2434 | 0,0354 |
| j11_llm_router | 8.835 | 0,2958 → 0,8423 | 0,4545 | 0,0239 |
| mnli | 2.094 | 0,3157 → 0,4475 | 1,0234 | 0,0812 |
| prosocial_safety | 2.094 | 0,1609 → 0,4327 | 1,4603 | 0,1532 |
| rules_boolean | 2.094 | 0,4785 → 0,5091 | 0,7035 | 0,0590 |

Truncation (`MAX_LEN=512`, `HEAD_MAX_LEN=256`): train 2.376/24.000
(9,90%; choice 7,65%, score 30,54%, noul 6,20%); dev 3.013/15.621 (19,29%;
score 30,98%); test 7.107/21.399 (**33,21%**; choice 25,29%, score **51,96%**,
noul 27,38%). Test lebih terpotong daripada train/dev; semua angka test adalah
hasil di bawah protokol terpotong ini.

### Bacaan apa adanya

- **Belajar terjadi arah benar, tetapi tidak merata.** Test soft CE turun
  1,1589 → 0,7322, akurasi 0,3399 → 0,6662, Brier 0,5585 → 0,3235; dev
  0,3625 → 0,5638. Angka before adalah encoder pretrained + head acak (bukan
  baseline terlatih; ECE rendah karena distribusi dekat uniform), jadi bukan
  pembanding kapasitas model.
- **Tidak semua family unseen ikut naik.** 6/7 family test naik dibanding head
  acak, tetapi `boolq` turun 0,6151 → 0,5086; `mnli` (0,4475),
  `helpsteer3_pref` (0,4537), `prosocial_safety` (0,4327), dan
  `rules_boolean` (0,5091) masih rendah. Kenaikan terbesar dari `imdb`
  (0,9021) dan `j11_llm_router` (0,8423); dua family ini dominan menentukan
  overall. `score` tetap tipe paling lemah (akurasi 0,5852, loss 1,1402,
  ECE 0,1050) dan paling banyak terpotong (51,96% test).
- **Kalibrasi temperature per qtype tidak generalisasi.** Di dev temperatur
  [1,381; 1,609; 1,291] memperbaiki ECE 0,0708 → 0,0386 dan Brier 0,3960 →
  0,3852; di test family unseen justru memperburuk ECE 0,0450 → 0,0579 dan
  Brier 0,3235 → 0,3252. Jangan pakai kalibrasi dev ini sebagai klaim test.
- **Vonis:** arm Inggris pertama **menunjukkan sinyal transfer unseen-family
  dan layak dilanjutkan sebagai pivot diagnostik**, bukan champion baru dan
  bukan bukti menggantikan arena judol. Champion tetap `keinan21/saya-base-v2`;
  tidak ada bobot diunggah ke HF karena lisensi DecisionBank campuran
  (unknown/non-komersial) belum diaudit. Zips/bobot hanya di lokal.
