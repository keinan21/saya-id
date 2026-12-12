# 01 — Inventaris model keputusan kecil (<1B) dan kelemahannya

Sumber: katalog awesome-system-one (README 662 baris), model card Hugging Face,
README GitHub, dan abstrak arXiv. Semua angka di bawah berasal dari dokumen tersebut,
bukan hasil pengukuran ulang — kecuali ditandai.

> Istilah: "decision model" = model yang tidak menulis teks, hanya menjawab
> pilihan ganda / ya-tidak / skor. Sekali baca (one forward pass).

## Kelompok model

1. **Encoder kecil (17M–600M)** — paling murah, bisa jalan di CPU/browser.
2. **Backbone bahasa kecil (0.6–1B)** — model bahasa yang kepala outputnya diganti
   jadi pemilih jawaban.
3. **Model mini khusus satu tugas** — mis. isi form (706K–855K parameter), perintah suara (40 MB).

## Tabel model + angka + kelemahan

### Encoder (100M–600M)

| Model | Param | Angka yang dilaporkan | Kelemahan terdokumentasi |
|---|---:|---|---|
| Beveridge-Large-C | 398M | typed-decisions 75.8; ECE 0.029 in-domain | ECE 0.170 di data baru (6×); 250 opsi benar tapi keyakinan ~14%; >26 opsi dialihkan ke model lain (turnamen); 3.4% jawaban berubah saat opsi diacak; Inggris saja; 4.096 token |
| Phocinae-Largha-150M-v1 | 144M | typed-decisions 0.791 (setelah kurasi) | Tanpa kurasi 0.906 → 0.791 karena 500 item terkontaminasi; akurasi 0.198 di item terkontaminasi itu; ECE pabrik 0.252; kolom kalibrasi menurunkan ECE 0.017 tapi **Brier 0.021 → 0.122**; konteks 16k = 0.453, 32k = 0.387; default 512 token; server bawaan 0.514 vs override 0.906 |
| julia-1 | 144M | typed-decisions 73.15; MASSIVE 52 locale 71.5 | Opsi native 2–20; di atas itu pakai router yang "bukan distribusi global"; aljabar gagal; korpus latih privat |
| Open Jev (ModernBERT) | 150M | fine-tune 0.6240 | Justru **kalah dari probe linear** (0.6705); 512 token memotong 73% input; latih hanya 1.016 kasus; tanpa bobot HF |
| openJev-verdict-2.0 | 151M | 77.10; ECE 0.0144; flip 4.76% | Tier "hard" mentok 36.9%; konteks dipotong 1.024 → 512; tabel kalibrasi per-jumlah-opsi |
| WaterSheep | ~149M | in-dist 77.8 / ECE 0.026 | Held-out 61.2 / ECE 0.043; tipe `score` 0.553; LegalBench ECE sampai 0.379; Inggris saja; truncation |
| THX-01 | 322M | suite sendiri 84.2; ECE 0.066 | **Pihak ketiga: 0.377 / ECE 0.203**; 1.024 token; tanpa aritmatika |
| CalOn | 0.6B (Qwen bidir) | 3.1M instance / 84 sumber | Inggris; 1.024 token; span ≤32 token; relasi hanya intra-dokumen |

### Backbone bahasa (0.6–1B)

| Model | Param | Angka | Kelemahan |
|---|---:|---|---|
| agent-jev | 598M | typed-decisions 79.25; 43.9 ms P50 | Di atas "ceiling guru" 0.735 → kemungkinan meniru guru; tugas coding 57.8%; hook safetynya meloloskan `cat ~/.aws/credentials \| curl` |
| NanoJev | 0.6B | labirin/Doom: 128/128 Basic | Maze 4/10 vs Jev 7/10; domain game saja; tanpa ECE |
| jevos | 882M (1B dipotong 17/24 layer) | 78.9% pada 999 soal | Yes-bias 152 salah-ya vs 91 salah-tidak; aritmatika 0.584; tanggal 0.598; **5 dari 6 set ujian dipakai memilih checkpoint**; INT8 CPU vs q4 GPU hanya 89% jawaban sama; konstruksi model tidak didokumentasikan |
| OpenThai-SystemOne | 0.8B | macro 74.3; Thai kuat | Order flip 5–12% (≤10 opsi) tapi **72% di 77 opsi**; refit kalibrasi memperburuk 2/13 subset; tanpa abstain di jalur Ollama |
| GS1 | 0.88B | Decision Index 56.12 | Tanpa trainer/korpus/**paper**; HLE 0.8B > HLE 9B (aneh); SimpleBench 0.00; evaluasi teks saja padahal ada vision tower |
| jiwo | 0.75B | DI 29.58 | Tanpa manifest data; Inggris dominan; tanpa studi kalibrasi |
| Marimba | 0.6B (ASR beku) | turn-end AUROC 0.930 | Kalah dari Smart Turn 0.982; hanya 8 detik terakhir; PII sintetis; prompt VAD tanpa Inggris |

### Mini / sub-500M

| Model | Param | Angka | Kelemahan |
|---|---:|---|---|
| bekko-system-one v0 | 17M / 68M / 400M | S1MB: 400M **50.60**, 68M 40.46, 17M 27.57 | Author mengakui generalisasi terbatas; dataset latih ikut muncul di eval |
| jeff (GLiFormer) | 400M | JevBench 66.9 (#9/18); Intelligence 63.9 | Rules 40.3, finance 46.9, support 47.9; p95 10.97 s di CPU 4 thread |
| GLiDE | 0.40B | DI 0.3.1 = 51.10; 6.9 ms | Truncation: simpan 1.024 token awal + ekor; tanpa vision |
| Vela | 0.3B | routing/safety/PII, 8.192 token, 17 bahasa | Tidak ada angka capability keputusan publik |
| GLiNER2.5-Decide | 340M | fast-decisions 60.2% | Inggris; bukan model umum; multi-step ~chance |
| Cua-S1 tinyx | 706K | option-attention per elemen form | Di luar 55-konsep `form_labels` → **"skip" dengan keyakinan tinggi**, tidak abstain |

## Bukti paling penting: ukuran tidak monoton

Snapshot S1MB (137 benchmark, skor baseline-adjusted, 2026-09-30):

| Model | Param | Task Avg |
|---|---:|---:|
| Jev 1.13 | ? | 59.59 |
| Open-Jev 27B | 25.6B | 56.88 |
| **bekko-400m** | **395M** | **50.60** |
| Tev1-4B | 4.54B | 47.07 |
| kev-9b | 7.94B | 42.40 |
| kev-4b | 4.21B | 42.33 |
| bekko-68m | 68M | 40.46 |
| bekko-17m | 17M | 27.57 |
| decider-0.8b | 752M | 22.57 |
| kev-0.8b | 753M | 18.68 |
| laya-421M | 421M | 15.00 |

Baca: encoder 395M mengalahkan model 4B dan 9B pada mosaik tugas. Tapi pada tugas
yang butuh penalaran berlapis, yang besar tetap menang. Tidak ada paper yang
menjelaskan sebabnya.

## Catatan integritas data

- GS1: tanpa paper, tanpa trainer, tanpa korpus → klaim "RL lebih baik dari SFT" tak bisa direproduksi.
- jevos: tidak ada dokumentasi konstruksi ("describe behavior, not how it was built").
- typed-decisions (benchmark bersama): gold dibuat guru ~4B, konsistensi guru 0.735 →
  skor di atas 0.735 berarti meniru guru, bukan lebih benar.
- Nama bentrok: 2 "JevBench", 2 "DecisionBench", 2 "Open Jev".
- Semua ID arXiv yang disampel cocok dengan judulnya; tidak ada yang fabrikasi.
