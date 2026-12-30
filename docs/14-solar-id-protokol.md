# Saya — Protokol Solar-ID (dokumen terkunci sebelum run)

Proyek **Saya**: model keputusan kecil Bahasa Indonesia untuk deteksi penipuan
& judi online. Dokumen ini mengunci eksperimen penggantian data setelah
hasil `docs/11` (champion v2 dan semua varian berikut ditolak kecuali v2):
hipotesis pengguna adalah **data training sekarang kurang representatif** —
bukan arsitektur. Keputusan-keputusan di bawah diambil lewat sesi grilling
29-12-2026 **sebelum** hasil apa pun dilihat.

## Hipotesis yang diuji (satu variabel: data)

Champion v2 (IndoBERT-base + head Laya sequential, mixture 15 task, 79.727 item)
**diganti total** datanya dengan Solar-decisions terjemahan Indonesia.
Encoder, head, resep, dan arena evaluasi **tetap persis** seperti v2.
Atribusi akan bersih: satu-satunya variabel berubah adalah data
bandingkan pelajaran v1→v2 di docs/11 yang mengubah tiga hal sekaligus.

## Corpus sumber (terpin)

- `SargeDev/solar-decisions-corpus-v4` @ `2b91072c6948e8354e5ec96e24bc9073b76462f4`,
  **Apache-2.0**, publik. File SHA-256 terverifikasi terhadap README repo:
  train `c8efd6a1…`, validation `2b3adc78…`, calibration `c0f35ec0…`,
  ood `8987dc21…`, test `850d9e3c…` (16 hex pertama; penuh di file audit).
- Skema per baris: `id, domain, family, kind(choice|score|noul), question,
  options(list[str]), state, target(list[float] soft), teacher_confidence,
  source_split, v3_split, has_v3_jev_label, split`. Bahasa sumber: English.
- Label adalah distribusi soft teacher (bukan gold manusia) — keterbatasan
  yang dicatat apa adanya; README corpus mencatat antar-teacher: noul MAE
  0,304, choice same-argmax 58%.

## Pool yang dipakai (deterministik, `scripts/sample_solar.py`)

| file | isi | baris | kinds (noul/choice/score) |
|---|---|---:|---|
| `solar_en_250k.jsonl` | 250.000 baris **pertama** `train.jsonl` file-order | 250.000 | 124.057 / 65.250 / 60.693 |
| `solar_en_val.jsonl` | seluruh `validation.jsonl` | 18.813 | 8.827 / 5.153 / 4.833 |
| `solar_en_cal.jsonl` | seluruh `calibration.jsonl` | 13.589 | 7.088 / 3.372 / 3.129 |
| `solar_en_ood.jsonl` | seluruh `ood.jsonl` | 17.720 | 11.275 / 4.753 / 1.692 |
| `solar_en_test.jsonl` | seluruh `test.jsonl` | 10.000 | 4.973 / 2.619 / 2.408 |

Karakter yang akan diterjemahkan pada pool 250k: **101.537.648 char**
(mean 406/baris, median 285, p90 730, p99 1.770, max 2.114) — dihitung oleh
sampler dengan carve-out di bawah. Semua domain dipakai apa adanya (Q9).

## Terjemahan (`scripts/translate_solar.py`, notebook 14)

- Mesin utama: **`Helsinki-NLP/opus-mt-en-id`** (Apache-2.0) di GPU Kaggle,
  greedy, **batching pooled v2** (semua field pendek lintas baris digabung,
  dedupe, urut panjang token, `--batch 512`, window 4.000 baris/GPU),
  2 worker (cuda:0 + cuda:1). Batching per-baris lama (batch 64 per field)
  diukur ±800 char/s/GPU (peak 350 MB — GPU underutilized) dan **ditolak**;
  v2 mengukur ulang di smoke sebelum full run. Fallback hanya bila audit
  gagal: LLM murah via API yang mendukung Indonesia (keputusan terpisah,
  cap keras $100).
- Diterjemahkan: `state`, `question`, teks opsi choice/score.
- **Tidak** diterjemahkan: token kategorikal (`false`/`true` noul, level
  score numerik murni), kunci/`id`, dan `target` (distribusi tidak disentuh).
- Teks >480 token dipotong per kalimat lalu digabung; potongan yang masih
  kepanjangan ter-truncate tokenizer dan **dihitung** (`n_truncated_pieces`)
  di progress JSON — dilaporkan, bukan disembunyikan.
- Ditulis inkremental per baris; resume aman (id yang sudah ada dilewati).
  Corpus hasil adalah dataset turunan Apache-2.0: boleh dirilis dengan
  lisensi + pernyataan perubahan + atribusi ke
  `SargeDev/jev-distill-corpus-v3` dan `SargeDev/solar-decisions-corpus-v4`.
  Scrape Google Translate tidak resmi **ditolak**: melanggar ToS, tak
  reproduksibel, dan berisiko jurnal.

## Audit sebelum training (`scripts/audit_translation.py`)

Sampel 200 baris seed 20261229 dari pool 250k. Gate (semua harus lolos):
`kind_changed=0`, `target_changed=0`, `options_len_changed=0`,
`categorical_changed=0`, `empty_translation=0`, dan pasangan EN/ID
diperiksa mata. Share "looks Indonesian" dan median rasio panjang dicatat
deskriptif. Bila gate gagal: perbaiki pipeline atau fallback LLM —
**tidak** lanjut training dengan data yang terbukti rusak struktur.

## Training (resep champion v2 persis, satu variabel)

- Encoder IndoBERT-base + head Laya donor, layout sequential.
- 3 epoch, DDP 2×T4 (script resmi Laya), micro-batch 8, accum 4,
  LR 2,5e-5/1e-4, wd 0,01, grad clip 1,0, `max_len=512`, calibration
  8%/400/seed 20260922, full gradient checkpointing — identik docs/11 §24-25.
- Data: Solar-ID 250k pool (semua kind). Tanpa penambahan mixture lama (Q8).
- Checkpoint epoch terakhir yang dipakai; tidak ada seleksi berbasis arena.
- Perkiraan skala: 250k baris ≈ 250–500k item (bandingkan 79.727 item v2);
  epoch 3× lebih lama dari v2 (±70 menit → ±3–4 jam) — muat sesi Kaggle.

## Arena evaluasi beku (dikunci sebelum training)

| arena | peran | metrik utama | referensi champion v2 |
|---|---|---|---|
| judol_zero pertanyaan-ID full (34.916) | **utama** | AUC | 0,8014 (v11 protocol) |
| bahasa_id (NusaX test id/jav/sun/eng, 1.600) | guardrail bahasa | accuracy | dibanding donor & v2 di docs/11 |
| nli_wrete (300) | guardrail generalisasi | AUC | donor 0,8997 vs v2 0,5403 |
| MASSIVE scenario/intent | guardrail umum | accuracy | docs/11 baterai |
| Eco-discourse 3-kelas | guardrail umum | accuracy | docs/11 baterai |

Catatan jujur NusaX: split **train** `senti_nusax` sudah masuk mixture v2,
tetapi **test** NusaX tidak pernah masuk training siapa pun — arena bahasa
yang sah adalah test-nya (memang yang dipakai `bahasa_id`).

Kriteria baca: model baru dinyatakan lebih baik hanya bila AUC judol-ID
mengungguli champion **dan** guardrail tidak kolaps. Kekalahan dilaporkan
apa adanya (pelajaran docs/11: semua varian pasca-v2 kalah dan ditolak).

## Kegagalan kernel sebelum run pertama (tercatat, bukan hasil)

- v1/v2 ERROR di cell input: dataset ter-mount di
  `/kaggle/input/datasets/<owner>/<slug>/` (dua level); glob satu level
  tidak menemukannya. v3 memakai glob rekursif.
- v3 ERROR di smoke: file `translate_solar.py` hasil tulis notebook punya
  baris `"""` yatim (bug generator membungkus source). v4 memakai
  `repr()` untuk embedding; embedded source diverifikasi compile lokal
  sebelum push. Tidak ada translation/training pada v1–v3; tidak ada angka
  yang bisa dipakai dari versi-versi itu.
- v4 ERROR **setelah smoke berhasil** (100 baris terjemahan, kedua GPU
  summary lengkap) — cell berikutnya membuka `solar_id_smoke50.jsonl` yang
  di mode `--limit` memang tidak ditulis (shard terpisah). v5 me-merge juga
  mode limit (prefix input dalam urutan); terverifikasi lokal. Smoke v4
  membuktikan pipeline inti + 2 GPU jalan (644/766 char/s saat startup,
  belum steady-state) — angka throughput resmi menunggu run full.
- v6 (batching pooled v2, 512 sekuens): throughput naik ke ±6,5 ribu char/s
  per GPU (±8× batching per-field), **lalu GPU1 OOM** pada window panjang
  (512 × sekuens ±480 token; KV cache decoder). Diperbaiki dengan
  **token-budget chunking** (budget 65.536 token per chunk terpad) + OOM
  retry-halving; terverifikasi lokal. v7 = yang jalan.

## Urutan eksekusi

1. Unggah dataset privat `muhammadyusufsintara/saya-solar250k-en` (pool EN).
2. Kernel `14-solar-terjemahan-opus`: smoke 50 → full 250k → split pendukung
   → audit. **Kedua T4 dipakai penuh**: baris di-shard round-robin
   `idx % 2` ke cuda:0/cuda:1 (satu proses + replika OPUS-MT per GPU),
   dimerge urutan input; `device_name` + `peak_allocated_mb` per rank + baris
   per shard masuk `*.summary.json` sebagai bukti. Kernel v1 (1 GPU) dibatalkan
   sebelum mulai dieksekusi; v2 adalah yang jalan.
3. Training resep v2 pada Solar-ID (notebook 15, dibuat setelah audit lolos).
4. Eval arena beku; tulis `docs/15-hasil-solar-id.md` dengan semua angka,
   termasuk kegagalan.

## Yang ditolak dan alasannya (tercatat)

- DecisionBank-260k sebagai corpus utama: label nyata, tetapi lisensi
  `other` campuran (termasuk non-komersial) — corpus terjemahannya tidak
  boleh dirilis. Tetap opsi eksperimen terpisah nanti.
- Solar full 816k: ±325M+ char dan ±13–15 jam training melebihi sesi Kaggle.
- Google Translate (resmi gratis 500k char/bulan tidak cukup; scrape tidak
  resmi melanggar ToS). Azure ($10/1M char) ±$1.000 untuk 100M char;
  Google NMT (±$990/50M); DeepL (±$1.380/50M) — semua melewati cap $100.
- "$100 di Kaggle" terverifikasi **bukan** kredit terjemahan: itu allowance
  Benchmarks/Model Proxy khusus evaluasi. Kaggle = compute gratis 2×T4.
