# 07 — Rencana model: IndoBERT + kepala

Status: draf, 2026-12-11. Arah disepakati: **model keputusan + katalog/benchmark Indonesia**.
Kontrak label tetap `docs/04-kontrak-keputusan.md`. Prinsip: model menjawab, kode memutuskan.

## 1. Backbone

| Opsi | Param | Kapan dipakai |
|---|---:|---|
| `indobert-lite` | 17M | siklus cepat, CPU, eksperimen harga murah |
| `indobert-base-p1` | 124M | **default** |
| `indobert-large-p1` | 335M | hanya kalau base terbukti kurang di dev |
| `mmBERT-small` | 144M | pembanding multibahasa (kesempatan katalog) |

Catatan: konteks 512 token cukup untuk SMS/WA/komentar. Tidak perlu long-context.

## 2. Arsitektur

```
teks ──► IndoBERT ──► [CLS] ──┬─► head is_penipuan   (1 logit → sigmoid)
metadata ──► fitur numerik ──┘ ├─► head kategori      (7 logit → softmax)
                               ├─► head bahaya        (ordinal 0–3)
                               └─► head bukti         (start/end span, fase 2)
```

- `is_penipuan`: 1 logit, probabilitas dikalibrasi (temperatur) sebelum dipakai aturan.
- `kategori`: 7 kelas sesuai `docs/04`.
- `bahaya`: ordinal 0–3. Pakai CORAL (3 logit kumulatif) atau regresi + bucket.
  Jangan softmax biasa — urutan 0<1<2<3 hilang.
- `bukti`: token classification start/end di hidden states. Fase 2, hanya kalau
  encoder sanggup (`docs/06` keputusan #3).
- Metadata (`pengirim`, `ada_link`, `sumber`): concat fitur numerik ke `[CLS]`
  sebelum kepala. `ada_link` dihitung di kode (`docs/04:15-16`).

## 3. Loss

```
L = 1.0·BCE(is_penipuan) + 1.0·CE(kategori) + 0.5·ordinal(bahaya) [+ 0.5·span]
```

- Bobot di-tune di dev, bukan dikarang final.
- Class weighting / focal loss untuk kelas langka (judi, pinjol).
- 3 seed minimum, laporkan mean ± sd.

## 4. Tahapan latihan

| Tahap | Isi | Biaya |
|---|---|---|
| 0 | Baseline TF-IDF + logistic regression | menit, CPU |
| 1 | Probe linear di encoder beku (CLS + max-pool) | menit GPU |
| 2 | Kepala penuh: LR encoder 2e-5, LR head 1e-3, fp16, early stop dev macro-F1 | jam GPU |
| 3 | Kalibrasi temperatur + pilih ambang presisi target (mis. 95%) | menit |
| 4 | Ekspor ONNX + ukur p50/p95 latensi CPU | menit |

Catatan T4: `fp16` + gradient scaling (tanpa bf16), SDPA bukan Flash Attention.

## 5. Format data

Satu baris satu pesan, JSONL:

```json
{"id":"sms-0001","teks":"...","pengirim":"tidak dikenal","ada_link":true,"sumber":"sms",
 "label":{"is_penipuan":true,"kategori":"judi_online","bahaya":2,"bukti":null},
 "meta":{"split":"train","asal":"..."}}
```

- Sensor nomor/nama/rekening sebelum masuk repo (`docs/05` risiko #2).
- Split per sumber, bukan acak: train/dev dari satu sumber, test silang dari sumber lain,
  fresh holdout 300 tidak dilihat sampai akhir (`docs/04:54-58`).

## 6. Evaluasi (jangan pilih sebagian)

- Akurasi per kategori + macro-F1
- ECE, Brier
- Presisi @ cakupan
- Flip rate saat opsi diacak 5×
- Latensi p50/p95 CPU, biaya per 1.000 keputusan
- Uji silang sumber (angka paling jujur)

## 7. Keputusan menunggu

1. Backbone final: lite → base → large? (mulai lite untuk pipeline, base untuk hasil)
2. `bukti` perlu atau tidak?
3. Dataset: menunggu hasil hunt publik.
4. Kerangka katalog: menunggu riset benchmark Indonesia.
