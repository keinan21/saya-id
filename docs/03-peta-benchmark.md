# 03 — Peta benchmark & siapa mengukur apa

Ringkasan dari bagian Evaluation pada katalog (209 link diperiksa: 195 status 200,
2 bot-block 403, 2 bot-mitigation 203, 1 timeout lalu 200 saat diulang).

## Benchmark yang punya model <1B di papan skor

| Benchmark | Isi | Kalibrasi | Model <1B yang ikut |
|---|---|---|---|
| **S1MB** (System One Mosaic) | 137 benchmark / 14.009 kasus / 26.269 judgment | tidak (akurasi + Borda) | bekko 17M/68M/400M, kev 0.8B, Tev1 0.8B, laya, von, decider-0.8b |
| **JevBench** (Benchmark Heaven) | 1.500 keputusan per sistem, 269 sistem | ya | Largha 150M, Open Jev 150M, verdict-small 118M, kev 0.6B, jeff 400M, Laya 322M |
| **LocalLLaMA/typed-decisions** | 400 kasus / 2.000 keputusan | ya (Brier, ECE, KL) | baris 17M–0.8B |
| **Jev Decision Index** (HF Space) | panel publik 37 benchmark + tes privat | sebagian | banyak entri 17M–800M |
| **Image JevBench** | 2.441 item gambar | ya | JPT-0.8B |
| **fast-decisions** (Fastino) | 17 domain × 300 | tidak | GLiNER2.5-Decide 340M |
| **System One Bench** (alilibx) | EN/FR/AR, hash-checked | ya | Laya, kev 0.8B, NanoJev |

## Benchmark yang TIDAK punya model <1B

| Benchmark | Ukuran | Catatan |
|---|---|---|
| Artificial Analysis Decision Index | 28 model | terkecil ~9B |
| AudioJevBench | 112 publik + 876 sealed | terkecil 1B |
| AgentDecisionBench | agen + DecisionGym | terkecil 4B |
| MMDM | 2–1.024 opsi, sampai 64.817 token | 28 model, tak ada <1B |
| DecisionPivot, JEVal, XDecideBench, DecisionRobust, SO-Arena | — | didominasi ≥4B |

## Matriks gap (sudut pandang sub-1B)

| Sumbu | Penuh | Sebagian | Hanya ≥4B | Kosong |
|---|---|---|---|---|
| Akurasi satu langkah | S1MB, JevBench, typed-decisions, fast-decisions | — | — | — |
| Multi-langkah / compound | — | System1-Arena, AgentDecisionBench, JEVal | ya | **kurva kedalaman untuk <1B** |
| Konteks panjang | — | kurva Bobcat (4B), MMDM | ya | **8k–64k untuk <1B** |
| Banyak opsi | — | MMDM, Clone-Invariant, Confident-Not-Calibrated | — | **kurva 32–1.024 opsi** |
| Multimodal | — | Image JevBench, S1Arena-MM | ya | **audio <1B** |
| Streaming | — | — | — | **nol** |
| Kalibrasi / abstain | typed-decisions | TypedBench, DecisionBench-HF, conformal (self-report) | ya | **abstain di bawah shift** |
| Pergeseran OOD | — | XDecideBench, System One Bench | ya | **suite + signifikansi** |
| Injeksi adversarial | — | DecisionRobust, JevAdvBench, VisualJevBench | ya | **sub-1B** |
| Order / rewording | — | Swap-Replicate, Clone-Invariant, SO-Arena, JevBench-coherence | ya | **protokol baku** |
| Biaya–latensi | JevBench, AIM, typed-decisions | — | — | — |
| Energi / on-device | — | catatan latensi CPU | — | **Joule/keputusan, thermal, baterai** |
| Label churn | — | fast-decisions (statis) | — | **churn temporal** |
| Multibahasa | — | XDecideBench (122 bahasa), System One Bench | ya | **kalibrasi bahasa rendah** |
| Supervisi trajektori agen | — | AgentDecisionBench, System1-Arena | ya | **resep data untuk <1B** |
| Reproducibility / signifikansi | — | ReJev (sealed + hash + CI) | sebagian | **protokol bersama** |

## Bukti kegagalan yang sudah terdokumentasi (untuk sitasi)

| Temuan | Angka | Sumber |
|---|---|---|
| Order/swap mengubah keputusan | 0–72,6% dari 1,64M keputusan (Laya 22–33%) | 2611.00496 |
| Clone opsi salah menurunkan akurasi | 96% → 57% (5 klon) | 2611.39947 |
| Nama opsi > definisi | flip sampai 70,4 pp | 2609.26758 |
| 16 state update | 53–80% | 2610.24929 |
| Aritmatika | 0.560 | 2609.23886 |
| Ambang titik gagal janji presisi | 147/190 evaluasi | 2610.36311 |
| Keyakinan tidak turun saat bukti dihapus | — | 2612.07552 |
| Injeksi membalik keputusan | 46,3% (Jev), 34,0–51,7% (8 terbuka) | 2609.31142 |
| Aplikasi publik rentan manipulasi opsi | 81,5% dari 228 app | 2610.18612 |
| Robustness ≠ tahan injeksi | 1.058 serangan | 2610.19118 |
| Negasi meruntuhkan AUC | 0.92 → 0.17 (Liquid d1) | Arize |
| Additivity gagal; model acak menang | 12.000 tes | 2611.31533 |
| Typed readout tak lebih akurat dari readout label | 28 paper | 2609.32160 |
| Satu offset menjelaskan sebagian besar gain | 31 rilis | 2611.39674 |
| Kepala hampir tak berpengaruh di 0.6B | 5 readout, 81,3–82,0% | 2611.15592 |
