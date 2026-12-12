# Katalog System One Indonesia

> Daftar model keputusan kecil, benchmark, dataset, dan alat untuk Bahasa Indonesia.
> Terinspirasi [awesome-system-one](https://github.com/andyrewlee/awesome-system-one) (CC0).
> Snapshot: 2026-12-11. Prinsip: satu entri = satu URL yang bisa dicek.

Skala verifikasi: **A** = dicek langsung (API/file/run), **B** = dibaca dari
paper/kartu resmi, **C** = klaim pihak ketiga, **D** = belum diverifikasi.

## Model

### Open weights

#### Encoder kecil (<1B)

- [IndoBERT](https://huggingface.co/indobenchmark) - encoder BERT Indonesia:
  base 124,5M, large 335,2M, lite 11,7M/17,7M. MIT. Dievaluasi di IndoNLU. `B`
- [IndoBERTweet](https://huggingface.co/indolem/indobertweet-base-uncased) -
  BERT domain Twitter Indonesia dengan vocabulary domain-spesifik, base ~124M.
  Apache-2.0. `B`
- [mmBERT](https://huggingface.co/jhu-clsp/mmBERT-small) - encoder ModernBERT
  multilingual (1.800+ bahasa, termasuk Indonesia), varian small. MIT. `B`

#### LLM Indonesia (≥1B, konteks katalog)

- [Sahabat-AI](https://huggingface.co/Sahabat-AI) - LLM Indonesia-Jawa-Sunda:
  8B (Llama3), 9B (Gemma2), 70B. Lisensi `llama3` / `gemma`. `B`
- [Merak-7B](https://huggingface.co/Ichsan2895/Merak-7B-v4-GGUF) -
  Mistral-7B-OpenOrca + QLoRA Wikipedia Indonesia. CC BY-NC-SA 4.0. `B`
- [Komodo-7B](https://arxiv.org/abs/2403.09362) - LLM Indonesia + 11 bahasa
  daerah, basis Llama-2. `B`

### Hosted

- Belum ada entri terverifikasi.

### Extraction models

- Belum ada entri terverifikasi.

## Benchmark & leaderboard

- [IndoNLU](https://github.com/IndoNLP/IndoNLU) - 12 tugas NLU + Indo4B.
  Papan skor: <https://indobenchmark.com/leaderboard.html> (tua, belum dicek ulang). `B`
- [IndoMMLU](https://huggingface.co/datasets/indolem/IndoMMLU) - 14.906 soal,
  63 tugas, SD–ujian masuk PT. Lisensi **konflik**: tag HF MIT vs README
  CC BY-NC-SA → perlakukan non-komersial sampai jelas. Tanpa papan skor hidup. `A`
- [SEACrowd](https://seacrowd.org) - data hub + benchmark Asia Tenggara,
  36 bahasa / 13 tugas, 434 dataset HF. Kode Apache-2.0. Tanpa papan skor. `B`
- [IndoSafety](https://github.com/falensiazmi/IndoSafety) - safety eval LLM
  Indonesia, 2.514 prompt, 5 bahasa (ID, kolokial, Jawa, Sunda, Minang).
  Apache-2.0. Tanpa papan skor. `B`
- [IndoBias](https://arxiv.org/html/2606.01260) - bias eval LLM Indonesia,
  4 bahasa daerah (IND/JAV/SUN/MAK). `C`
- [LORAXBENCH](https://aclanthology.org/2025.emnlp-main.881.pdf) - benchmark
  multitask 20 bahasa Indonesia. `C`
- [IndoLEM](https://github.com/indolem/indolem) - 7 tugas NLU Indonesia
  (morfosintaks, semantik, wacana). `B`

Tidak ditemukan URL resmi: IndoGLUE, KomodoBench, HaluEval-ID. Jangan masuk
katalog sebelum ada URL.

## Dataset

- [indonlp/indonlu](https://huggingface.co/datasets/indonlp/indonlu) - IndoNLU,
  MIT. `A`
- [indolem/IndoMMLU](https://huggingface.co/datasets/indolem/IndoMMLU) - tag HF
  MIT, README CC BY-NC-SA. `A`
- [SEACrowd](https://huggingface.co/SEACrowd) - 434 dataset Asia Tenggara. `B`
- [SEACrowd/id_abusive](https://huggingface.co/datasets/SEACrowd/id_abusive) -
  ujaran kebencian/abusive, CC BY 4.0. `B`
- [SEACrowd/spamid_pair](https://huggingface.co/datasets/SEACrowd/spamid_pair) -
  72.874 pasangan post–komentar Instagram, intent spam, CC BY 4.0. `A`
- [0xRafie/indonesian-gambling-multimodal-dataset](https://huggingface.co/datasets/0xRafie/indonesian-gambling-multimodal-dataset) -
  5.028 (2.195 judi / 2.833 non), multimodal, CC BY-NC 4.0. `A`
- [SMS Wibisono](https://www.kaggle.com/datasets/gevabriel/indonesian-sms-spam) -
  1.143 SMS (569 normal / 335 fraud / 239 promo), CC0. PII tinggi → sensor. `B`
- [rakan416/ner-for-fraud-identification](https://github.com/rakan416/ner-for-fraud-identification) -
  4.061 entri, 1.056 berlabel BIO, NER modus penipuan. Lisensi tidak tercantum. `B`
- [Kaggle yaemico/judionline](https://www.kaggle.com/datasets/yaemico/judionline) -
  10.230 komentar YouTube (6.021 non / 4.209 judi), Apache-2.0. `C`
- [Kaggle onydrive/id-youtube-online-gambling-comments-dataset](https://www.kaggle.com/datasets/onydrive/id-youtube-online-gambling-comments-dataset) -
  37.216 komentar, anotasi manual, CC BY 4.0. `C`
- [Kaggle kyyyyy8/dataset-komentar-judi-online-di-youtube](https://www.kaggle.com/datasets/kyyyyy8/dataset-komentar-judi-online-di-youtube) -
  ±45.592 komentar (33.899 non / 11.693 judol), Apache-2.0. `C`

Detail audit dan kandidat tolak: `docs/05-audit-data.md`.

## Baseline klasik

- TF-IDF + logistic regression (scikit-learn) - baseline wajib; kalau model
  kalah dari ini, belum layak.
- [fastText](https://fasttext.cc) - classifier teks cepat, baseline murah.
- Probe linear di encoder beku - lihat `docs/07-rencana-model.md`.

## Runtime & serving

- Belum ada entri.

## SDK & adapter

- Belum ada entri.

## Aplikasi domain Indonesia

- Scam/judi: model kami (lihat seksi Model Kami).

## Evaluasi

- Tidak ada papan skor Indonesia yang fokus model <1B (snapshot 2026-12-11).
- Probe/studi: kalibrasi, order bias, injeksi, negasi - versi Indonesia belum ada.

## Bacaan

- [IndoNLU paper](https://aclanthology.org/2020.aacl-main.85)
- [IndoMMLU paper](https://aclanthology.org/2023.emnlp-main.760)
- [SEACrowd paper](https://arxiv.org/abs/2406.10118)
- [SPAMID-PAIR paper](https://doi.org/10.14569/IJACSA.2022.0131110)
- [mmBERT paper](https://arxiv.org/abs/2509.06888)

## Model kami

- `own/indodecide/0.1` - internal, belum rilis. Backbone IndoBERT + kepala
  keputusan (`docs/07-rencana-model.md`). Status `D` sampai ada checkpoint,
  hash, dan angka.
