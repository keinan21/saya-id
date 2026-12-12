# 02 — Celah riset (diurutkan)

Kriteria urut: **kebaruan × kemudahan dikerjakan × ketersediaan pembanding**.
Semua model pembanding yang disebut bersifat publik.

## Ringkas: 8 celah

| # | Celah | Butuh latih? | Biaya | Status bukti |
|---|---|---|---|---|
| G1 | Skala tidak monoton: kenapa encoder 400M > decoder 4B | ya (kepala saja) | sedang | fenomena ada, sebab tidak |
| G2 | Kalibrasi & abstain di bawah pergeseran distribusi | tidak (cukup refit) | murah | terserak, tidak sistematis |
| G3 | Interferensi antar-pertanyaan dalam satu bacaan | tidak | paling murah | **tidak ada sama sekali** |
| G4 | Kurva "mikir bertahap" untuk model kecil (0→16 update) | ya (data sintetis) | murah | hanya untuk model besar |
| G5 | Benchmark bebas kontaminasi + adjudikasi manusia | tidak | mahal (waktu) | tidak ada |
| G6 | Energi & fidelitas kuantisasi on-device | tidak | sedang (perangkat) | tidak ada |
| G7 | Schema drift / label churn | tidak | murah | tidak ada |
| G8 | Ketahanan terhadap injeksi/distraktor untuk encoder kecil | tidak | murah | nol untuk kelas encoder |

## Detail

### G1 — Skala tidak monoton
**Pertanyaan:** kenapa encoder 395M (50.60) mengalahkan decoder 4B (47.07) dan 9B (42.40) di S1MB,
tapi kalah di tugas penalaran? Apakah sebabnya arsitektur readout, atau data?

**Bukti yang ada:** snapshot S1MB; "Small Heads, Strong Decisions" (arXiv 2611.15592) —
di Qwen3-0.6B, kerumitan kepala hampir tidak berpengaruh, ukuran backbone yang menentukan;
"One Offset, Many Models" (2611.39674) — satu offset konstan menjelaskan sebagian besar
keuntungan 31 rilis model keputusan.

**Yang belum:** perbandingan terkontrol dengan backbone, data, dan compute yang sama.

**Eksperimen minimal:** 1 keluarga backbone × 4 arsitektur (encoder shared-prefix,
encoder gabung-teks, decoder+kepala, decoder+LoRA) × 3 ukuran (0.15B, 0.4B, 0.8B) × 3 seed.
Data sama, langkah sama. Evaluasi: S1MB + typed-decisions + JevBench.

### G2 — Kalibrasi & abstain di bawah pergeseran
**Bukti:** Beveridge ECE 0.029 → 0.170; Largha 0.252 → 0.017 tapi Brier ×6;
OpenThai refit memperburuk 2/13 subset; "Confidence Is Not a Promise" (2610.36311) —
ambang titik gagal di 147/190 evaluasi; "When Can You Trust a Jev Probability?" (2612.07552) —
keyakinan tidak turun walau bukti dihapus; hanya CalOn punya kelas "null" terlatih.

**Eksperimen:** 3 jenis pergeseran (domain baru, bukti dihapus, label ditukar) ×
3 metode (temperatur, opsi null terlatih, conformal Learn-then-Test). Metrik: ECE, AURC,
risk@coverage, biaya refit, efek samping Brier.

### G3 — Interferensi antar-pertanyaan
**Bukti:** encoder menjawab 16–64 pertanyaan dari satu bacaan; Largha mencatat nilai
berubah antar bentuk batch; JevBench menguji independensi antar-request, bukan
antar-pertanyaan dalam satu request.

**Eksperimen:** pertanyaan target + 0/1/4/15/63 pertanyaan lain (acak & sengaja mirip).
Ukur Δp, flip, sensitivitas urutan. Tanpa latihan.

### G4 — Kurva mikir bertahap
**Bukti:** "What Can't Jev Decide?" (2610.24929) — 16 state update → 53–80%;
aritmatika 0.560 (2609.23886); jevos 0.584; THX menolak aritmatika.
Belum ada kurva untuk model 150M–600M.

**Eksperimen:** n = 0,1,2,4,8,16 update, gold by construction; bandingkan satu
pertanyaan gabungan vs N pertanyaan primitif + gabung di kode.

### G5 — Benchmark bebas kontaminasi
**Bukti:** typed-decisions gold = guru 4B, ceiling 0.735; agent-jev 79.25 (> ceiling);
Largha 0.906 → 0.791 setelah buang 500 item; THX 84.2 (sendiri) vs 0.377 (pihak ketiga).

**Eksperimen:** 600 item, 3 domain di luar typed-decisions, 3 annotator + adjudikasi,
preregistrasi, audit n-gram/embedding terhadap train, probe memorisasi (state diacak, label sama).

### G6 — Energi & kuantisasi
**Bukti:** jevos INT8 vs q4 hanya 89% jawaban sama (mean |ΔP| 0.02–0.16); tidak ada
Joules/decision; tidak ada p99 di perangkat kelas menengah.

**Eksperimen:** 10.000 keputusan berkelanjutan di x86, Apple silicon, Android (WASM).
Metrik: J/decision, p50/p95/p99, penurunan throughput 30 menit, agreement matrix vs f32.

### G7 — Schema drift
**Bukti:** Open Jev probe (0.6705) > fine-tune (0.6240) → kepala keputusan hampir
tidak menambah untuk schema tetap; belum ada uji churn temporal.

**Eksperimen:** alirkan label yang ditambah/di-rename/dihapus; ukur silent misrouting,
abstain, biaya recalibration.

### G8 — Injeksi & distraktor (encoder)
**Bukti:** JevAdvBench (2609.31142) flip 46.3% (Jev) & 34.0–51.7% (8 model terbuka);
DecisionRobust (2610.19118) 1.058 serangan; JevProbe 81.5% dari 228 aplikasi.
Nol untuk kelas encoder.

## Catatan metodologis lintas-celah

- Hanya agent-jev melaporkan confidence interval (bootstrap) — standar ini perlu dijadikan kebiasaan.
- 3 seed minimum; paired bootstrap untuk perbandingan.
- Pisahkan "cakupan" dari "akurasi" setiap kali melaporkan ambang keyakinan.
