# 10 — Daftar task mixture (dikunci)

Status: dikunci 2026-12-12, lalu **dijalankan**. Angka di bawah adalah hasil nyata dari
`notebooks/02-laya-id.ipynb` sel 8–10, bukan perkiraan. Klaim dibatasi **umum dalam
Bahasa Indonesia**, bukan multibahasa (lihat `docs/09`).

Teks rencana awal tetap disimpan di riwayat git; dokumen ini mencatat apa yang benar-benar
dimuat beserta sebab setiap kandidat yang gugur.

## 0. Aturan masuk

Sebuah task hanya boleh masuk mixture kalau keempat ini terpenuhi:

1. **Bisa diunduh tanpa script loader.** `datasets` sudah menolak dataset yang memakai
   skrip (`indolem/indonli`, `indonlp/indonlu`, `squad-id` semuanya gagal). Sumber sah
   hanya parquet di `datasets-server` atau berkas mentah di GitHub.
2. **Lisensi tercatat.** Kalau tidak jelas, task boleh dipakai untuk latih internal
   tetapi **tidak** boleh ikut dirilis di benchmark.
3. **Punya label yang bisa dipetakan ke salah satu dari tiga tipe jawaban.**
   Laya hanya punya `choice`, `noul`, `score`. **Tidak ada tipe `extraction`.**
   Task token-level (NER, POS, term extraction) tidak bisa dipakai apa adanya.
4. **≥ 500 baris latih.** Di bawah itu, model belajar prior, bukan keputusan.

## 1. Tipe jawaban

| tipe | bentuk pertanyaan | bentuk jawaban | loss |
|---|---|---|---|
| `choice` | daftar opsi bebas (2..60) | satu label dari daftar | softmax atas skor opsi |
| `noul` | pernyataan ya/tidak | probabilitas `true` | sigmoid/Brier |
| `score` | daftar level berurutan | satu level | ordinal (RPS) |

`choice` bukan softmax kelas tetap: jumlah dan isi opsi ditentukan per baris. Ini yang
membuat model bisa menjawab pertanyaan yang tidak ada saat latih.

## 2. Task latih — realisasi, bukan rencana

Tabel ini **sudah dijalankan**, bukan diperkirakan. Angka berasal dari
`notebooks/02-laya-id.ipynb` sel 8–10 yang dijalankan pada 2026-12-12 dan mencetak
`out/mixture-latih.csv`, `out/label-latih.csv`, dan `mixture/train.jsonl`.

| # | id task | sumber | tipe | baris | opsi | lisensi |
|---|---|---|---:|---:|---:|---|
| 1 | `senti_smsa` | IndoNLU `smsa_doc-sentiment-prosa`, TSV mentah | choice | 2.993 | 3 | Apache-2.0 |
| 2 | `senti_nusax` | `mteb/NusaX-senti` config `ind` | choice | 500 | 3 | CC BY-SA 4.0 |
| 3 | `emosi_emot` | IndoNLU `emot_emotion-twitter` | choice | 2.995 | 5 | Apache-2.0 |
| 4 | `intent_massive` | `SetFit/amazon_massive_intent_id-ID` | choice | 2.719 | **60** | CC BY 4.0 |
| 5 | `kebencian_twitter` | `haipradana/indonesian-twitter-hate-speech-cleaned` | choice | 2.934 | 2 | belum jelas |
| 6 | `klik_clickbait` | `mteb/indonesian_id_clickbait` | noul | 1.500 | 2 | belum jelas |
| 7 | `absa_hoasa` | IndoNLU `hoasa_absa-airy` | score | 2.283 | 3 | Apache-2.0 |
| | **total** | | | **15.924** | | |

`senti_nusax` tidak bisa lebih dari 500: split latihnya memang 500 baris.

**Tujuh task, bukan sembilan.** Dua kandidat gugur saat dijalankan, bukan saat
direncanakan:

| kandidat | kenapa gugur |
|---|---|
| `hoax_berita` | `kornwtp/hoaxnews-ind-classfication` hanya **250 baris** setelah dimuat (klaim awal ~2.000 salah — itu jumlah baris mentah, bukan baris berlabel). Di bawah ambang 500. Mirror lain (`pauwdanny/indonesian_hoax_news_dataset`, 822 baris) berisi **terjemahan bahasa Inggris** — contoh pertama: `"JAKARTA, Spokesperson for the Ministry of Foreign Affairs ..."`. Melatih itu mengajari model bahasa yang salah. |
| `absa_casa` | 811 baris, domain restoran. Dipindah ke task **tahan**: kalau hotel (HOASA) dilatih dan restoran (CASA) tidak, itu uji transfer domain yang lebih tajam daripada menambah 811 baris latih. |

### Kenapa 2.719, bukan 3.000, untuk MASSIVE

`head(3000)` pada urutan asli hanya menyisakan **39 dari 60 label** — uji stres K=60
jadi tidak sah. Sekarang diambil berimbang ±45 baris per label, menghasilkan **60 dari
60 label**. Ini satu-satunya task dengan >10 opsi, jadi kehadiran seluruh label wajib.

Label MASSIVE dirender dengan komponennya dibalik dan spasi, bukan snake_case asli:
`audio_volume_down` → `down audio volume`. Ini kebutuhan anggaran kepala, terukur:
label snake_case = 331 token WordPiece (tokenizer IndoBERT); di `head_max_len=256` tiap
opsi hanya dapat 4 token dan 20 label bertabrakan pada 4 token pertama
(`audio_volume_*` semua mulai `audio _ volume`). Bentuk terbalik = 260 token, kata
pembeda di depan, 60/60 berbeda pada 4 token pertama. Kunci jawaban ikut bentuk render
ini; MASSIVE hanya task latih internal.

### Distribusi label (dari `out/label-latih.csv`)

| task | label | mayoritas | catatan |
|---|---:|---:|---|
| `absa_hoasa` | 3 | **80,6%** neutral | polaritas per aspek; neutral mendominasi di Airy |
| `kebencian_twitter` | 2 | 50,6% | seimbang |
| `klik_clickbait` | 2 | 58,1% | seimbang |
| `senti_smsa` | 3 | 58,9% positive | wajar untuk ulasan |
| `senti_nusax` | 3 | 38,4% | seimbang |
| `emosi_emot` | 5 | 25,4% | seimbang |
| `intent_massive` | 60 | 1,8% | seimbang setelah stratifikasi |

`absa_hoasa` 80,6% neutral adalah kelemahan nyata: model bisa mendapat akurasi tinggi
dengan selalu menjawab "neutral". Karena itu `rps` dan `mae_level` dilaporkan untuk task
ini, bukan hanya akurasi.

### Deduplikasi

`train.jsonl` dibersihkan per `(task, state)`: **16.283 → 15.924** baris (−359). Tanpa ini,
model menghafal teks yang muncul dua kali, bukan belajar keputusan.

## 3. Task tahan (tidak pernah dilatih)

Dibekukan **sebelum** training pertama. Ukuran di bawah adalah hasil nyata.

| id task | sumber | tipe | baris | kenapa |
|---|---|---|---:|---|
| `judol_zero` | 34.944 komentar judol, dua sumber Kaggle | choice 2 | 34.944 | beda domain total; klaim zero-shot paling kuat |
| `bahasa_id` | NusaX `ind`/`jav`/`sun`/`eng`, split test | choice 4 | 1.600 | jumlah opsi + kosakata baru |
| `nli_wrete` | IndoNLU WRETE | noul | 300 | jenis penalaran, bukan jenis topik |
| `absa_casa` | IndoNLU `casa_absa-prosa` | score | 811 | transfer domain hotel → restoran |

Tiga koreksi terhadap rencana awal, semuanya karena data, bukan selera:

1. **WRETE jadi `noul`, bukan `choice 3`.** Kolom labelnya biner
   (`Entail_or_Paraphrase` 183 / `NotEntail` 117), bukan tiga kelas. Kolom `category` yang
   terlihat seperti kelas ketiga sebenarnya 151 topik bebas, bukan label.
2. **`judol_zero` 34.944, bukan 32.106.** Gabungan `onydrive` (37.216) + `yaemico` (6.350)
   setelah dedup state (−8.618) dan pembuangan teks yang muncul juga di latih (−4).
   Komentar yang sama diposting berkali-kali di YouTube; 8.618 duplikat itu nyata.
3. **`bahasa_id` 1.600 baris** (400 per bahasa), bukan angka bulat lain, karena split
   `test` NusaX memang 400 per bahasa.

Komposisi label judol sesudah dedup: **29.415 bukan-judi (84,2%), 5.529 judi (15,8%)**.
Sebelum dedup rasio masih 73/27 — artinya **8.618 baris yang dibuang itu mayoritas
komentar judi yang diposting berulang**. Tanpa dedup, model bisa mendapat skor bagus
hanya dengan menghafal satu template spam.

Karena timpang, yang dilaporkan `auc` dan `brier`, bukan hanya akurasi: model yang selalu
menjawab "bukan-judi" mendapat akurasi 0,84 tanpa belajar apa pun.

Kontaminasi latih → tahan diukur dan hasilnya **0** setelah pembersihan (sebelum
pembersihan: 4 baris judol yang teksnya kebetulan sama dengan baris latih).

## 4. Yang ditolak, dengan alasan

| sumber | alasan |
|---|---|
| `indolem/indonli`, `indonlp/indonlu`, `squad-id`, `SEACrowd/*` | script loader; `datasets` versi sekarang menolak. IndoNLU dipakai lewat berkas mentah GitHub |
| `ibrahimqasimi/IHC`, `manueltonneau/indonesian-hate-speech-superset` | 401 / gated, tidak terverifikasi |
| IndoNLU `nerp`, `posp`, `keps` | token-level; tidak ada tipe jawaban `extraction` di Laya |
| IndoNLU `facqa` | bentuk input butuh konteks + pertanyaan; ditunda, bukan ditolak permanen |
| `ahmadigardi/dataset-judol-youtube-10000` | 10.000 teks unik, panjang seragam 145–223 karakter, id `HAM_`/`SPAM_` → sintetis |
| `aginanjar/dataset-judol-tiktok-komentar` | 389 berkas, tanpa label |
| `KagChi/indonesian-gambling-words` | CC BY-NC-ND (NoDerivatives); dan `label` = indeks batch scrape, bukan kelas |
| `indirapravianti/online_gambling_yt_comments` | tanpa lisensi, tidak boleh diredistribusi |
| `Rifky/indonesian-hoax-news` | hanya `url`, `title`, `embeddings`; tanpa label |
| `kyyyyy8/dataset-komentar-judi-online-platform-youtube` | anonim ditolak Kaggle (`403 Permission 'datasets.get' was denied`) |

## 5. Yang belum ada, dan itu harus ditulis di laporan

- **Task `score` yang benar-benar berjenjang belum ada.** Satu-satunya sumber ordinal
  adalah polaritas ABSA (3 level). Tidak ada dataset keterbacaan/formalitas berlabel
  angka di Bahasa Indonesia yang bisa diunduh. Model akan lemah di `score`; itu
  dilaporkan, bukan disembunyikan.
- **Hanya satu task `noul` yang berhasil dimuat** (`klik_clickbait` 1.500 baris). Hoax
  gugur karena jumlah baris dan bahasa. `noul` adalah tipe yang paling tipis di mixture,
  padahal judol — klaim utama — bertipe `noul`-sejenis. Kalau hasil judol buruk, penyebab
  pertama yang harus dicurigai adalah ini, bukan encodernya.
- **Ekstraksi tidak ada di v1.** Kalau nanti ditambah, `keps` dan `facqa` bisa diubah
  jadi `choice` antar-kandidat tanpa mengubah arsitektur.

## 6. Pemeriksaan sebelum training

Semua ini otomatis di `notebooks/02-laya-id.ipynb` dan hasilnya masuk zip. Yang tidak
otomatis ditandai.

| # | pemeriksaan | di mana | status |
|---|---|---|---|
| 1 | jumlah baris per task sesudah dedup | sel 10, `out/mixture-latih.csv` | otomatis |
| 2 | distribusi label per task | sel 10, `out/label-latih.csv`; peringatan kalau mayoritas >90% | otomatis |
| 3 | distribusi jumlah opsi `choice` (2..60) | sel 10, kolom `opsi` | otomatis |
| 4 | posisi label benar per slot | — | **belum**; hanya bisa diuji setelah training (akurasi per posisi) |
| 5 | persen state terpotong di `max_len=512` | `stats["truncated"]` di sel 2 untuk teks kendali | sebagian; panjang per task belum dicetak |
| 6 | tumpang tindih latih ↔ tahan | sel 10, membuang dan mencetak jumlahnya | otomatis |
| 7 | skema baris (state/tipe/expected) | sel 10, sebelum menulis jsonl | otomatis |

Pemeriksaan 4 dan 5 adalah utang yang diketahui, bukan yang terlupa. Keduanya sengaja
dilaporkan sebagai belum ada daripada ditulis sebagai sudah.

## 6b. Mixture v2 (terverifikasi 2026-12-12, angka dari file aslinya; sudah masuk notebook)

Status (dikoreksi 2026-12-14): builder tambahan (`task_sms_spam`, `task_indonli`,
`task_hate_ml`, `task_ewallet`, `task_bank_digital`, `task_mafindo`, `task_skd`,
`task_soal_sd`) **ada di notebook**, tetapi paket perubahan format (cap HOASA/hate,
instruksi Indonesia untuk builder v1, IndoNLI noul) **dikembalikan ke recipe v2** saat
pemisahan variabel parallel. Run yang dilaporkan benar-benar memakai 15 dataset latih /
79.527 item dengan skema valid. Detail run terverifikasi sebelumnya:
sms_spam 1.142 baris, indonli 3.997 (berimbang per label), hate_multilabel 4.000 tweet ×
5 pertanyaan `noul`, ewallet_keluhan 2.976, bank_digital 2.840. Task v1 parquet gagal
diuji lokal hanya karena `pyarrow` tidak ada di mesin lokal — di Kaggle jalur yang sama
sudah terbukti jalan di run v1. Epoch fine-tune v2 = 3 (loss v1 mendatar di epoch 3).
Holdout tidak berubah (bahasa_id, nli_wrete, judol_zero) agar angka v2 sebanding dengan
v1; konsekuensinya nli_wrete sekarang skill-nya terlatih (lewat IndoNLI) tetapi datanya
tetap tak terlihat — bedakan itu di laporan.

Sumber Zenodo ditemukan lewat sapuan API (`zenodo.org/api/records`), bukan halaman
pencarian. Semua CC-BY-4.0 kecuali disebut lain. Konvensi dari v1 tetap: label bintang
1–5 dipetakan jadi `score` 5 level bila tidak timpang parah, atau `choice` 3 kelas
(1–2 negatif, 3 netral, 4–5 positif) bila perlu sejajar task sentimen v1.

| kandidat | isi terukur | bentuk task | catatan |
|---|---|---|---|
| Zenodo `20323824` ulasan keluhan e-wallet Play Store | 5.797 baris mentah; bintang hanya 1–3 (1.985/1.955/1.857), 5 aplikasi | `score` 3 level = intensitas keluhan (bintang−1) | dataset keluhan murni, bukan sentimen umum; domain baru (fintech ritel) |
| Zenodo `22753564` ulasan Google Maps cabang bank Surabaya | 6.636 ulasan, 5 bank, kolom `review_text`+`review_rating` 1–5, file xlsx per bank | `score` 5 level dari bintang | unduhan per bank; mudah diparsing (inline strings) |
| Zenodo `18509181` ulasan Play Store bank digital | Blu BCA saja 24.000 baris, bintang 1–5 (5★ 13.534 … 2★ 1.372); ada kolom `sentiment_label` turunan model | `score` dari bintang asli; **jangan** pakai `sentiment_label` (pseudo-label model lain) | file besar (23–109 MB per bank: Blu, Jago, SeaBank); ambil sampel berimbang per bintang |
| Zenodo `24968398` ulasan aplikasi PTN | 1.960 ulasan, 25 aplikasi, 63 PTN | `score`/`choice` sentimen | kecil; nilai keragaman domain (pendidikan), bukan volume |
| **Mafindo** `umn-cyber/mafindo-2024` (HF, MIT) — **sudah masuk v2** | train 23.641 berita; `is_hoax` seimbang ±50/50 terukur di 4 offset sampel; konten rata-rata ±170 kata | `noul` "apakah berita ini hoaks menurut Mafindo" per berita (judul+isi) | sumber hoaks v1 yang ditolak (karnwtp 250 baris, pauwdanny terjemahan EN) digantikan ini; BRIN `fakenews-mafindo` gated sehingga tidak dipakai. Cap 6.000 berimbang per label |

Alternatif yang ditemukan tapi **tidak** layak langsung:

- `24140191` InSet-Eco adalah leksikon sentimen (12.717 entri, skor −5..+5), bukan data
  berlabel per teks. Berguna untuk analisis/pseudo-label, bukan task latih.
- Roboflow tidak bisa disapu dari sini (403 Cloudflare) dan isinya didominasi vision;
  dataset teksnya ada tapi aksesnya butuh jalur lain.
- Pencarian Google Drive acak lewat mesin pencari tidak menghasilkan kandidat yang bisa
  diverifikasi (hasilnya noise). Yang terverifikasi lewat Zenodo jauh lebih produktif:
  metadata API-nya terbuka, file-nya bisa diunduh langsung per berkas.

Prioritas v2 yang masuk akal: `18509181` (sampel berimbang, domain bank digital) +
`20323824` (keluhan e-wallet, `score` 3 level sejajar ABSA) dulu — keduanya menambah
jenjang ordinal yang v1 akui lemah di §5. `22753564` menyusul bila `score` 5 level
terbukti sehat.

### 6c. Hidden gem lain hasil sapuan 2026-12-12 (per topik)

Hasil sapuan HF/Zenodo/GitHub per topik (kenegaraan, hukum, konten AI, edukasi, niche
lain). **Terverifikasi** = file/metadatanya diunduh/dicek langsung; **lead** = baru judul/repo,
isi dan lisensi belum diverifikasi — jangan masuk mixture sebelum diverifikasi.

| topik | kandidat | status | bentuk task yang masuk akal |
|---|---|---|---|
| edukasi | **HF `erzanugroho/soal-ujian-sd-kurikulum-merdeka`** (CC-BY-4.0, tidak gated): 15.000 soal MCQ SD Kurikulum Merdeka + 3.000 worksheet; per soal ada `text`, `option_a..d`, `correct_answer`, subject, grade, difficulty, cognitive_level | **terverifikasi** (skema + 2 baris sampel dibaca dari datasets-server) | `choice`: pilih jawaban benar dari 4 opsi — keputusan asli, bukan label sentimen. Auxiliary: subject (choice), difficulty (score) |
| edukasi (lanjutan, dump GitHub) | **`kenxfear/soaltkadump.github.io`** — dump soal TKA Pusmendik Kemdikbud: `soal_clean.json` 3MB, **1.226 soal** (SMA 1.086, SMP 62, SD 60), bidang lengkap: `pertanyaan`, `opsi_a..e` (HTML, perlu strip tag), `kunci_opsi` (sebagian multi-jawaban format `A|2;B|1` — saring yang satu huruf), `id_mapel` (banyak kode, nama mapel kosong di data). **`DHEWAYY/bank_soal`**: 36 berkas JSON per topik (SD/SMP; IPA, MTK, B.Indo, B.Inggris per bab), skema `{meta{mapel,jenjang,kelas}, soal_pg[{tanya, opsi_a..d, jawaban, pembahasan}]}` | **terverifikasi** (kedua JSON diunduh dan diparsing: TKA 1.226 baris, DHEWAYY sampel IPA Kelas 9) | `choice` pilih jawaban benar. Catatan: TKA = cermin GitHub dari sumber resmi Kemdikbud (lisensi tidak tertulis di repo — perlakukan sebagai latih internal, jangan rilis); DHEWAYY provenans latihannya tidak jelas (kemungkinan generate guru) — verifikasi sebelum dipakai. Arsip ujian yang dipaketkan sebagai dataset nyaris hanya ada di HF untuk SD; sisanya hidup sebagai dump JSON/HTML situs bank soal, bukan katalog dataset |
| hukum | **indo-law** UI (22.630 putusan pidana XML, AGPL-3.0, tarball repo ±526MB): atribut `lama_hukuman`, `amar`, `klasifikasi`, `sub_klasifikasi`; 11 bagian teks teranotasi | **terverifikasi** (12 XML sampel diparsing; distribusi atribut dicek) | `score`: bucket lama hukuman dari `riwayat_tuntutan`+`pertimbangan_hukum` (**amar dibuang**); `choice`: sub_klasifikasi. Lisensi AGPL: latih internal aman, rilis mixture perlu catatan |
| kenegaraan | tidak ada dataset berlabel keputusan kenegaraan khusus. Terdekat: subject PPKn di dalam soal SD di atas; `xmriz/ojk-qna-regulations-90-10` (QA regulasi OJK, parquet); BRIN `QA_hukum_samples` (<1K, CC BY-NC, gated auto) | lead (ojk belum dibuka isinya) | — |
| **SKD/CASN (TWK/TIU/TKP)** | Di HF/Zenodo tidak ada paketnya; di GitHub ada bank soal tryout terstruktur. **`RokiFauziErenJaegar/jalurasn`** (MIT): 10 paket × 110 soal = **1.100 soal** (TWK 300, TIU 350, TKP 450), JSON per paket `{id,kat,sub,q,o{A..E},k\|s,p}` — TWK/TIU punya kunci huruf, **TKP punya skor 1–5 per opsi** + pembahasan. `siput-bersenjata/belajar-skd-cpns` (tanpa lisensi): bank TKP 450 prompt tersebar di 6 berkas TS dengan skor per opsi juga, plus TWK/TIU termasuk setara BKN | **terverifikasi + terimplementasi** (`task_skd` dari jalurasn; uji lokal: tepat 1.100 soal, gold TKP = opsi skor tertinggi; sesudah dedup global 1.070 baris) | TKP adalah decision task paling literal: situational judgment 5 opsi berskor. Bentuk alami: `choice` dengan gold = opsi skor tertinggi, atau target lunak ternormalisasi dari skor (5,4,3,2,1) — format `gold.probabilities` Laya mendukung. TWK/TIU = `choice` jawaban benar seperti soal ujian lain. Provenans: tryout komunitas (**bukan** soal resmi BKN); jalurasn MIT untuk kode, siput tanpa lisensi = latih internal saja, jangan rilis. Catatan: distribusi kunci mentah sangat timpang ke B (74–76%) — `shuffle_options` pada training yang meniadakan bias posisi huruf itu |
| konten AI | repo `Grimarks/deteksi-teks-ai-indonesia`: proyek deteksi teks AI (IndoBERT+stilometri), di dalamnya ada CSV anotasi tahap awal (±290KB) dan artefak eksperimen | lead (repo mahasiswa, kualitas label belum diaudit) | `noul` manusia-vs-teks-AI — **tidak ada** dataset AI-detection Indonesia yang bersih di HF/Zenodo; ini gap asli |
| psikotes | Sapuan HF/Zenodo/GitHub untuk psikotes, SJT, Big Five/IPIP, DISC, TPA: **HF dan Zenodo kosong untuk semua kata kunci itu**. Yang ada hanya bank item di repo aplikasi GitHub: (1) baterai SKD jalurasn/siput (TKP = SJT, TIU = verbal/numerik/figural) — sudah terverifikasi di baris SKD; (2) `smpn1smg/teskepribadianmbtiandroid`: 60 pasangan pernyataan A/B MBTI hardcoded di `Soal.java` lengkap dengan kunci dimensi per item; (3) `rutevisi/rutevisi`: soal tes kepribadian ada di MongoDB (`mbtiModel`), **tidak ada di repo** — jalan buntu; (4) repo `pujihartono1` hanya stub. Tidak ditemukan dataset respons kepribadian Indonesia berlabel (Big Five/IPIP dengan jawaban responden) di katalog yang disapu | terverifikasi negatif untuk HF/Zenodo; item bank MBTI terverifikasi isinya | Insight: item kepribadian adalah self-report tanpa jawaban benar — tanpa data responden, bank item saja tidak bisa melatih head keputusan (paling jauh jadi task buatan "item ini dimensi apa", nilai risetnya rendah). Yang benar-benar decision-grade di keluarga psikotes hanya **SJT/TKP + aptitudo (TIU/TPA)**, dan keduanya sudah tercakup SKD |
| pemilu | Zenodo `8392888` sentimen Twitter Pemilu 2024 — lisensi `other-open`, harus dibaca dulu; Zenodo `11314994` sentimen X soal "MK Hasil Pemilu" (CC-BY, xlsx 52KB) | lead (isi belum dibuka) | `choice` sentimen 3 kelas |
| pariwisata | Zenodo `15518026` ABSA ulasan wisata Jawa Tengah (CC-BY-4.0) — label dibuat **Gemini 2 LLM** lalu diverifikasi manual; campuran Indonesia+Inggris | terverifikasi metadata | `score` per aspek (3A tourism); catatan provenans guru wajib ditulis |
| e-commerce | repo GitHub ulasan Tokopedia/Shopee Play Store (kevdivair, Bian-FDH, maharaniputri22021992) | lead (lisensi repo mahasiswa sering tidak tertulis — cek sebelum pakai) | `score`/`choice` sentimen, pola sama dengan bank digital v2 |
| kesehatan | Zenodo `7412660` Twitter mental health classification; repo `a3x-crypt/indo-covid19-news` (judul berita hoaks COVID) | lead | `choice`/`noul` sesuai skema masing-masing |
| lingkungan (baru) | **Zenodo `23407423` Public Eco-Discourse on X Indonesia** (CC-BY-4.0): 3.513 posting X Jan 2024–Jan 2025, terverifikasi dari CSV aslinya: `manual_sentiment` (Negative 2.867 / Neutral 359 / Positive 287 — timpang), `category_final` (urban 2.635 / waste 853 / awareness 25), skor manual + alasan label | **terverifikasi** (CSV diunduh, separator titik-koma, distribusi dihitung) | `choice` sentimen (ambil seimbang per kelas) dan/atau `choice` kategori urban-vs-waste; awareness terlalu kecil (25) untuk kelas tersendiri |
| kenegaraan/politik (korpus) | Zenodo `18168059` komentar X tentang Program Makan Bergizi Gratis: 1.220 tweet (berkas kedua 146KB) **tanpa kolom label** — teks mentah untuk analisis sentimen di paper sumbernya. Zenodo `8392888` Pemilu 2024: zip berisi workbook harian Pos/Neg/Neu + sheet per-tweet (belum diparsing), lisensi `other-open` (belum jelas — jangan dipakai sebelum dibaca) | terverifikasi mentah (MBG), lead (Pemilu) | MBG hanya berguna sebagai korpus distilasi domain kebijakan; Pemilu perlu parsing sheet per-tweet + pemeriksaan lisensi dulu |
| e-commerce (Kaggle) | **`grikomsn/lazada-indonesian-reviews`** (CC0): 203.787 ulasan Lazada, rating 1–5 sangat timpang ke 5 (166.016) — terverifikasi dari CSV aslinya; ada juga berkas items 10.942 produk, 5 kategori | **terverifikasi** (zip diunduh, skema + distribusi rating dihitung) | `score` dari bintang dengan sampling berimbang per kelas (jangan head mentah — kelas 5 akan mendominasi); lisensi CC0 bersih untuk rilis |
| hoaks berita (Kaggle) | **`mochamadabdulazis/deteksi-berita-hoaks-indo-dataset`** (custom research/education only): TurnBackHoax 11.816 entri `hoax=1` + berita valid Antara 4.066 / Kompas 4.499 / Detik 3.576 berlabel 0; narasi TBH rata-rata ±60 kata | **terverifikasi** (keempat CSV diunduh dan dihitung) | `noul`/`choice` hoaks vs valid dari judul+narasi. **Risiko confound portal**: label persis berkorelasi sumber (valid = portal arus utama, hoaks = situs TBH) sehingga model bisa belajar gaya portal, bukan hoaks — wajib ditulis di laporan dan diuji silang-portal bila dipakai. Lisensi melarang redistribusi: latih internal saja |
| perbankan (korpus) | Kaggle `bashirhanafi/bank-bsi-tweets-sentiment-24k-tweets` (MIT): 24.401 tweet tentang BSI **tanpa kolom label** | terverifikasi mentah | hanya korpus distilasi domain bank; tidak ada label untuk dilatih langsung |
| lain-lain (ditolak sebagai task latih) | Zenodo `10423918` berita Indonesia: 620 baris **tanpa kolom kategori** (link/judul/deskripsi saja). Zenodo `1302341` cerpen: hanya 121 cerita. Zenodo `14264960` komentar deepfake: 312 tweet mentah tanpa label. Zenodo `17816410` kebijakan privasi 10 super-apps pemerintah: satu PDF kompilasi 10 dokumen — bahan chunk untuk task kepatuhan buatan, bukan dataset berlabel; Zenodo `7412660` mental-health: tweet lagu berbahasa Inggris, bukan Indonesia | terverifikasi ukurannya / bahasanya | semua di bawah ambang berguna untuk v3 kecuali PDF privasi sebagai lead korpus dokumen hukum bila skema pelabelannya dirancang khusus |

| kenegaraan (gagal) | Zenodo Pancasila Villages — data kualitatif ilmu sosial (manuskrip), bukan klasifikasi | ditolak | — |

Pola yang terlihat dari sapuan ini: **Zenodo adalah tambang hidden gem terbaik** untuk
dataset Indonesia kecil dari riset mahasiswa/dosen (metadata API terbuka, file per berkas,
CC-BY), disusul GitHub riset (indo-law). HF bagus untuk yang terkurasi (BRIN, NusaX,
soal SD di atas) tapi banyak yang gated manual. Roboflow tidak bisa disapu (403
Cloudflare) dan didominasi vision.

## 7. Lisensi rilis

Mixture internal boleh memakai semua 7 task latih. Yang **dirilis** sebagai benchmark hanya
task dengan lisensi jelas: NusaX (BY-SA), SmSA/EmoT/CASA/HOASA/WRETE (Apache-2.0),
MASSIVE (CC BY 4.0). Dua task tanpa lisensi jelas (`klik_clickbait`, `kebencian_twitter`)
hanya dipakai untuk latih dan dilaporkan sebagai "tidak dirilis". `absa_casa` (Apache-2.0)
boleh dirilis, tetapi hanya sebagai task tahan.
