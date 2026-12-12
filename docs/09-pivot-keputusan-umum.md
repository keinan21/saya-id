# 09 — Pivot: model keputusan umum Bahasa Indonesia

Status: keputusan diambil 2026-12-12. Menggantikan arah "benchmark judol" sebagai
judul utama.

## 1. Keputusan

| hal | lama | baru |
|---|---|---|
| objek | detektor judol/penipuan (klasifikasi) | model keputusan bertipe, umum, Bahasa Indonesia |
| kepala | 4 head tetap (`is_penipuan`, `kategori`, `bahaya`, `bukti`) | kepala Laya: `choice`, `noul`, `score` |
| keluaran | label kelas | jawaban atas pertanyaan yang diberikan pemanggil |
| judol | produk utama | benchmark uji terpisah (zero-shot) |

Alasan: klasifikasi judol sudah padat; encoder khusus (DeBERTa/IndoBERT) akan menang
di satu task dan itu memang definisi model khusus. Yang belum ada: encoder kecil yang
bisa menjawab pertanyaan bertipe apa pun dalam Bahasa Indonesia dalam satu forward pass.

## 2. Fakta teknis yang sudah diverifikasi

Dibaca langsung dari source `laya` (`github.com/NandhaKishorM/laya`, Apache-2.0) dan
config checkpoint di HuggingFace.

- `convaiinnovations/laya-multilingual` = encoder `jhu-clsp/mmBERT-base`,
  `hidden_size=768`, 22 layer, 12 head, `max_len=1024`, `head_max_len=256`,
  `head_layers=2`, total 321.908.998 parameter, lisensi Apache-2.0.
- Arsitektur `DecisionModel`:

  ```
  [CLS] <tipe> instruksi [SEP] [MASK] opsi0 [MASK] opsi1 ... [SEP] state [SEP]
        └──────────── prefix (pertanyaan) ─────────────┘   └─ teks ─┘
  ```

  Hidden state diambil di posisi `[MASK]` tiap opsi, ditambah embedding tipe
  (`choice`/`score`/`noul`), lewat 2 layer transformer kecil, lalu `scorer`
  (`LayerNorm → Linear(d,d) → GELU → Linear(d,1)`) memberi satu skor per opsi.
  Softmax atas skor opsi = distribusi jawaban. **Bukan softmax kelas tetap** —
  jumlah dan isi opsi bebas per pertanyaan.
- `act_head` menambah fitur (top1, top1−top2, entropi, jumlah opsi) untuk keputusan
  abstain/eskalasi.
- Parameter kepala saja: 2 layer × 768 ≈ 8,3M + `scorer` ≈ 1,2M ≈ **9,5M**.

### Konsekuensi: `hidden_size=768` cocok dengan IndoBERT

| encoder | dim | param | cocok kepala Laya? |
|---|---:|---:|---|
| `indobenchmark/indobert-lite-base-p1` (ALBERT) | 768 | ~11M | **ya**, tanpa ubah bentuk |
| `indobenchmark/indobert-base-p1` | 768 | ~124M | **ya** |
| `indole m/indobertweet-base-uncased` | 768 | ~124M | ya (cek ulang) |
| `indobenchmark/indobert-large-p1` | 1024 | ~335M | tidak (kepala beda bentuk) |
| `jhu-clsp/mmBERT-base` | 768 | 321M total | ya (checkpoint acuan) |

Bobot kepala dari `laya-multilingual` bisa **di-transplant** ke atas IndoBERT karena
dimensinya sama. Encoder tidak bisa ikut (`modernbert` vs `bert`/`albert`, dan tokenizer
berbeda 256k vs 30k/50k), jadi yang dipindah hanya `type_emb`, `head` (2 layer),
`scorer`, `act_head` — lalu di-fine-tune.

Ini justru pertanyaan riset yang lebih tajam daripada "fine-tune Laya":

> Apakah kepala keputusan yang dilatih di bahasa Inggris/multibahasa tetap bekerja
> kalau encodernya diganti encoder Indonesia?

## 3. Kerangka eksperimen

Yang **tetap**: kepala Laya (arsitektur + bobot awal dari `laya-multilingual`),
kontrak pertanyaan, format jawaban, protokol evaluasi.

Yang **divariasikan**: encoder.

| arm | encoder | param total | peran |
|---|---|---:|---|
| `id-lite` | `indobert-lite-base-p1` | ~21M | kandidat System One termurah |
| `id-base` | `indobert-base-p1` | ~134M | kandidat utama |
| `id-tweet` | `indobertweet-base-uncased` | ~134M | domain media sosial |
| `mm-base` | `mmBERT-base` + kepala Laya | 321M | acuan incumbent (zero-shot & fine-tune) |
| `laya-ml` | `laya-multilingual` zero-shot | 321M | baseline tanpa latih |

Sumbu cerita: **parameter vs akurasi** pada pertanyaan yang tidak pernah dilihat saat
latih. Kalau `id-lite` 21M mendekati `mm-base` 321M, itu hasil yang layak dilaporkan.

## 4. Judol sebagai benchmark terpisah

Sesuai keputusan: data 32.106 komentar judol yang sudah bersih **tidak** masuk mixture
latih. Dipakai sebagai uji zero-shot:

> model dilatih pada task umum Indonesia, tanpa pernah melihat satu pun contoh judol,
> lalu diminta menjawab "apakah ini promosi judi online?"

Kalau bisa, klaimnya jauh lebih kuat daripada "kami latih detektor judol". Kalau gagal,
itu juga hasil: batas generalisasi model keputusan umum.

Split tetap **per kelompok** (`author`), bukan acak, dan near-duplicate dihitung dengan
SimHash 32-bit (sudah diukur: kontaminasi 5,7% pada split author, 0% pada split
SimHash). Untuk klaim zero-shot, seluruh 32k dipakai sebagai uji — tidak ada latih.

## 5. Yang dibuang dari rencana lama

- Head tetap `is_penipuan`/`kategori`/`bahaya` sebagai arsitektur utama. Tetap berguna
  sebagai *rumusan pertanyaan* di mixture, bukan sebagai layer.
- Benchmark biner judol sebagai judul. Turun jadi bab lampiran.
- Klaim "System One pertama untuk Indonesia" — sudah diambil arXiv 2610.14112.
  Klaim baru: **encoder Indonesia + kepala keputusan bertipe yang ditransplantasi**,
  plus benchmark pertanyaan tak terlihat.

## 6. Risiko

| risiko | tanda awal | tindakan |
|---|---|---|
| kepala Laya tidak transfer ke encoder lain | akurasi dev ≤ majority di semua task | hentikan transplant, latih kepala dari nol |
| mixture sempit → balik jadi classifier | menang di task latih, jatuh di task tahan | pisahkan task tahan sebelum latih |
| lupa bahasa Inggris | tidak berlaku: encoder Indonesia sejak awal, tidak ada kemampuan Inggris untuk hilang | probe `bahasa_id` tetap dijalankan sebagai kontrol |
| tokenizer kepala dipakai untuk encoder | `device-side assert` di `vectorized_gather`, tanpa nama tokenizer | tokenizer selalu ikut encoder; `jawab()` memeriksa `max(ids) < vocab` sebelum forward |
| `AutoTokenizer` memilih AlbertTokenizer kosong untuk `indobert-lite` (repo hanya punya `vocab.txt` WordPiece) | semua teks jadi `[UNK]` tanpa error: opsi bertabrakan di semua task, teks kendali hanya berbeda panjang (spam gagal di gerbang 1) | `muat_tokenizer()` mem-probe kalimat tes; fallback `BertTokenizer(vocab.txt)` bila semua `[UNK]`/vocab kosong |
| MASSIVE K=60 tidak muat `head_max_len=256` (label snake_case = 331 token WordPiece, 20 label bertabrakan di 4 token pertama) | `options_collapsed` 100% di task itu | label MASSIVE dirender terbalik+spasi (`audio_volume_down` → `down audio volume`): 260 token, 60/60 distinct pada per=4 |
| `qtype` dikirim 2-D | `permute(sparse_coo): input.dim() = 5` di layer kepala | `jawab()` memakai `items_from_rows` + `collate_items`, bukan tensor rakit tangan |
| gold `choice` berupa bool, bukan nama opsi | evaluator membuang baris diam-diam, task terlihat 0 pertanyaan | validasi skema menolak gold yang bukan nama opsi |
| `items_from_rows` langsung ke `collate_items` | `KeyError: 'ids'` | sisipkan `encode_item` di antaranya — rantai `items → encode → collate` |
| `kumpulkan` membaca hasil `predict_batch` sebagai `{qid: ...}` (padahal `{"answers": {qid: ...}}`) dan men-batch urut tanpa grup pertanyaan | semua record hilang diam-diam; jendela di batas task melempar "jendela campur task" | grupkan per signature pertanyaan; baca `h["answers"][qid]` — diverifikasi lokal dengan agent palsu (400 baris lintas batas → 400 record) |
| filter manifest membaca kolom `catatan` untuk kata "GAGAL" | `arm_gagal` selalu kosong padahal ada arm gagal | filter kolom `tahap` |
| `gradient_checkpointing=True` untuk encoder ALBERT | `ValueError: AlbertModel does not support gradient checkpointing` — hanya saat encoder di-unfreeze; warmup beku tidak menyentuhnya | `gradient_checkpointing=False` di fine-tune penuh (encoder lite 11M, muat di T4 tanpa checkpointing) |
| gerbang tanpa pembanding donor | "1/3 salah" tidak membedakan kepala rusak dari teks kendali buruk | donor `laya-multilingual` diuji pada teks yang sama; gerbang 1 hanya mewajibkan 2 kasus tidak ambigu |
| skala hidden mmBERT ≠ IndoBERT | kepala asal salah padahal arsitektur benar | sel 3d: warmup kepala dengan `freeze_encoder=True` (gerbang 3), klaim ditulis sebagai "kepala disesuaikan", bukan "kepala apa adanya" |
| `[MASK]`/posisi tidak cocok di BERT | error bentuk atau skor konstan | uji satu batch sebelum run penuh |
| IndoBERT max 512 pos vs Laya 1024 | state terpotong | laporkan `usage["truncated"]` per arm |

## 7. Langkah — dan mana yang sudah jadi kode

Semuanya ada di `notebooks/02-laya-id.ipynb` (23 sel), bukan lagi rencana.

| # | langkah | sel | status |
|---|---|---|---|
| 0 | lingkungan + pasang `laya`; `catat()`/`status` didefinisikan di sini supaya sel gerbang pun bisa mencatat | 2–4 | ditulis |
| 1 | **gerbang 1 transplant**: donor diuji dulu pada 3 teks kendali yang sama, lalu `laya-multilingual` → `DecisionModel` di atas IndoBERT (salin `type_emb`/`head`/`scorer`/`act_head`, tokenizer ikut encoder). Wajib benar hanya 2 kasus tidak ambigu; kasus negasi dibandingkan terhadap donor. **Tidak melempar error** — kegagalan dicatat dan notebook lanjut ke warmup, karena warmup ada persis untuk kasus ini | 6 | transplant mentah **gagal pada spam jelas** di Kaggle (rapat benar); output donor pada run itu tidak terekam di traceback |
| 1b | **gerbang 2**: checkpoint transplant ditulis ke disk, dimuat ulang, harus **mereproduksi jawaban transplant mentah** (benar atau salah) — menguji penulisan bobot, bukan kebenaran kepala | 6 (bawah) | ditulis |
| 2 | mixture 7 task latih + dedup + skema + kelayakan item | 8–10 | **dijalankan lokal**: 15.924 latih, 36.844 tahan |
| 2b | **gerbang 3 warmup kepala**: `freeze_encoder=True`, 1 epoch, hanya kepala bergerak; encoder tidak berubah satu bobot pun. Berakhir: **mencatat lalu lanjut** (tidak melempar) — run pertama membuktikan kepala belajar task latih (akurasi slice kalibrasi 0,565→0,665, ECE 0,254→0,098) sementara teks kendali judol nyaris seri (P(judi) spam 0,481 / rapat 0,479 / bahas 0,470; urutan benar, margin 0,002). Verdict judol dibaca dari holdout penuh | 11–12 | **dijalankan di Kaggle**: warmup 3,8 menit; gerbang 3 gagal pada spam, dicatat, lanjut |
| 3 | baseline zero-shot `laya-multilingual` | 16 | **dijalankan di Kaggle**: judol akurasi 0,212 (mayoritas 0,842; MCC 0,049, ECE 0,652), bahasa_id 0,224 (≈acak), nli_wrete 0,833/AUC 0,900. Donor nyaris tidak bisa judol Bahasa Indonesia — itulah celahnya |
| 4 | fine-tune penuh **DDP 2 GPU untuk satu task**: adaptasi `train_ddp.py` dari notebook resmi Laya (`laya_finetune_typed_decisions_2xT4_kaggle`) — `torchrun --nproc_per_node=2`, tetap memakai primitif kanonik (`encode_item`, `rlcd_loss`, `split_calibration`, `calibration_records`, `fit_temperature_map`, `save_checkpoint`), batch efektif 64 (8×4×2), checkpoint bergulir per epoch. `finetune()` upstream sendiri memang single-device, tapi jalur DDP resminya ada dan teruji di repo mereka (`tests/test_kaggle_ddp_convergence.py`). Fallback single-GPU otomatis bila GPU < 2. Penyesuaian kita: max_len dari checkpoint (512), epoch 3, kalibrasi 8%, gradient checkpointing gagal-aman | 18 | ditulis; script tertanam terkompilasi. Bug run pertama yang sudah diperbaiki: variabel `m_base` tertimpa DataFrame baseline (`m_baseline` sekarang) |
| 5 | evaluasi: task tahan, judol 34.944 baris penuh, kalibrasi, selective prediction | 20 | ditulis |
| 6 | zip hasil + `status-run.csv` + manifest | 22 | ditulis |

Yang melempar `RuntimeError` adalah gerbang 2 (penulisan bobot rusak) dan warmup yang
crash teknis. Gerbang 1 dan 3 hanya mencatat: menghentikan notebook di gerbang 1 berarti
warmup tidak pernah tercapai, dan hipotesis "skala hidden-nya saja yang beda" tidak pernah
diuji. Gerbang 3 sempat keras, lalu dilunakkan setelah run pertama membuktikan kepala
belajar task latih sementara kegagalannya hanya pada pertanyaan judol zero-shot yang
memang tidak pernah dilatih — verdict soal itu milik holdout 34.944 baris (AUC/Brier),
bukan 3 teks kendali. Urutan sesungguhnya: transplant mentah gagal → warmup (kepala
belajar) → fine-tune penuh → verdict judol dari holdout.

Kenapa warmup dipisah dari fine-tune penuh: kepala Laya dilatih membaca hidden state mmBERT.
Kalau transplant mentah gagal gerbang 1, kegagalan itu belum membuktikan arsitekturnya salah
— bisa jadi skalanya saja yang beda. Warmup beku memisahkan dua hipotesis itu dengan biaya
satu epoch, dan **tidak** mengutak-atik jumlah layer (menambah layer berarti kepala donor
tidak bisa disalin lagi; yang dilatih jadinya kepala acak, bukan kepala Laya).

Dua arm yang direncanakan di §5 (`id-base`, `id-tweet`) belum ditulis ke notebook: satu
notebook satu arm supaya kegagalan satu encoder tidak menghapus hasil encoder lain. Ganti
`ENCODER_UTAMA` lalu jalankan ulang seluruh sel.
