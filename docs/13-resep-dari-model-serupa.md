# 13 — Membaca model yang dilatih dengan cara serupa (2026-12-15)

Sumber: blog teknis Karpo Decision 31B, blog OpenJev, dan dua paper arXiv yang mereka
rujuk. Setiap temuan dipetakan ke kondisi Saya. Tidak ada yang diklaim sebelum diuji.

## Ringkasan tiap sumber

### Geuter, Cheng, Alvarez-Melis (2026), *Releasing the Inner Jev*, arXiv:2610.17205

- LLM instruction-tuned **sudah** bisa jadi decision model tanpa training: baca logits
  huruf opsi di posisi token terakhir + temperature scaling.
- Resep supervised: **LoRA** pada model + head keputusan yang **diinisialisasi dari baris
  LM-head untuk token huruf jawaban**, dilatih bersama dengan cross-entropy pada
  DecisionBank (261.561 decision bersoft target), plus **model souping** 3 seed dan
  attention bidirectional untuk sebagian besar model.
- Ablasi mereka: **LoRA yang menggerakkan sebagian besar perbaikan; melatih head saja
  memberi sedikit atau tidak ada manfaat.**
- Gemma 4 31B naik 79,6 → 89,0 capability.

Relevansi: ini bukti langsung untuk dua hal yang kita alami sendiri.
(a) warmup head-only kita selalu menaikkan slice kalibrasi tapi tidak pernah menciptakan
diskriminasi judol → konsisten dengan "head alone gives little";
(b) readout huruf untuk Sailor (nb09) adalah resep yang persis sama bentuknya dengan
yang mereka buktikan.

### Karpo Research (2026), *Karpo Decision 31B* (blog)

- Head readout: 255 kode opsi diskor di marker, softmax atas opsi pertanyaan itu saja,
  temperatur per tipe.
- **Kode opsi diverifikasi satu token di setiap konteks**, dan **head dimulai dari baris
  LM-head untuk token kode itu**.
- **Urutan opsi diacak saat training** dan pertanyaan yang sama dilatih beberapa kali.
- Layout daftar-pertanyaan-dulu; tanpa pemotongan diam-diam.
- Bagian khusus: "Decision models overfit easily"; training dengan loop RSI (banyak
  kandidat, diseleksi yang menang).

Relevansi: mengonfirmasi bahwa masalah kita (order sensitivity) bukan kebetulan Saya,
melainkan hal yang mereka tangani eksplisit lewat augmentasi urutan opsi saat training.

### Gahlot (2026), *Building OpenJev in five days* (blog Loop AI)

- LoRA pada Qwen3.8-27B, lalu digabung.
- **Kunci**: posisi jawaban benar dipindah-pindah di daftar opsi saat training →
  jawaban yang berubah saat opsi diacak turun **18,5% → 2,3%**.

Relevansi: ini obat terukur untuk flip rate 46,6% yang kita temukan di E0. TTA naif
gagal karena merata-ratakan keluaran yang bias; augmentasi saat training menyerang
penyebabnya langsung.

### Iqbal, Nasim, Saleem (2026), *Typed Decision Models under Prevalence Shift and Label Budgets*, arXiv:2610.26325

- Decision training **tergantung task**: tidak selalu lebih baik dari backbone-nya.
- Under pergeseran prevalensi kelas: kalibrasi dan risiko ambang Jev memburuk;
  **koreksi prior EM tanpa label** memakai prior implisit model membantu di tempat yang
  paling buruk, dan **rekalibrasi berlabel** membantu jauh lebih banyak.
- Budget label: classifier terlatih butuh ratusan label sebelum menyamai TDM.

Relevansi: ini persis kasus judol kita (prior 84/16 vs prior mixture latih). Koreksi
prior EM tanpa label (cukup memakai sebaran prediksi pada dev) adalah perbaikan yang bisa
kita pasang tanpa training ulang, dan lebih masuk akal daripada mengutak-atik ambang 0,5.

### Konteks bahasa

- *Lost in Translation, Not in Confidence* (arXiv:2611.33307): Indonesia hanya kehilangan
  ±2,3 poin akurasi dibanding Inggris, confidence turun separuh lebih sedikit.
- *Does System One Transfer?* (arXiv:2610.14112): untuk NusaX bahasa daerah, classifier
  butuh >500 label/bahasa untuk menyamai Jev zero-shot; AURC memburuk meski ECE tidak.
- Chinese-Jev (arXiv:2609.36965): resep bahasa-spesifik = pipeline data tunggal → target
  probabilitas, backbone encoder ringan, pretrain umum lalu fine-tune domain.

## Apa artinya untuk Saya, urut yang paling bisa langsung dikerjakan

1. **Augmentasi urutan opsi saat training (semua tipe, termasuk noul), berulang.**
   Bukti: OpenJev 18,5% → 2,3% flip rate; Karpo melakukannya eksplisit. Ini lebih
   tepat daripada TTA yang sudah kita uji dan tolak.
   **Hasil uji kita (nb12, 2026-12-24): ditolak.** Augmentasi `draw_option_order`
   semua tipe di resep v2 menurunkan flip EN 46,6% → 7,3% dan ID 26,8% → 21,2%,
   tetapi merusak judol ID AUC 0,8014 → 0,7176, akurasi 0,4090 → 0,2861, ECE
   0,2473 → 0,4261, serta holdout bahasa_id akurasi 0,3256 → 0,2400. Flip rendah
   tanpa akurasi/kalibrasi bukan perbaikan; resep ini tidak dipakai lagi.
2. **Koreksi prior EM tanpa label pada dev untuk task dengan prior jauh berbeda**
   (judol 84/16). Bukti: arXiv:2610.26325. Murah, tanpa training, dan tidak menyentuh
   test set.
   **Hasil uji kita (nb13, 2026-12-24): ditolak pada v2.** Dengan v2 beku, EM tanpa
   label (`pi_s=0,5`) di arena utama judol ID penuh kolaps ke `pi_hat≈1` (semua 34.916
   dijawab `judi`; akurasi 0,4087 → 0,1584, Brier 0,3099 → 0,8416, MCC 0,2115 → 0);
   split dev 6.000 → test 28.916 juga kolaps. Semua sensitivitas `pi_s` ∈ {0,2,0,5,0,8}
   kolaps di ID. Oracle prior asli (diagnostik, pakai label) menaikkan akurasi ke
   0,8579/MCC 0,3110, tetapi bukan deployabel. Di EN subset EM tidak kolaps
   (`pi_hat=0,314` vs asli 0,158) namun ECE memburuk 0,0577 → 0,1600 dan MCC turun
   0,2709 → 0,1696. Jangan pakai resep EM tanpa label ini pada v2; koreksi prior
   dengan label/dev sah tetap belum diuji.
3. **Jangan bertumpu pada warmup head-only.** Bukti: ablasi 2610.17205. Warmup hanya
   untuk stabilitas, bukan untuk menguji transfer.
4. **Untuk nb09/Sailor: head readout diinisialisasi dari baris LM-head token kode opsi**,
   bukan head linear acak. Bukti: resep Geuter + detail Karpo. Ini perbaikan kecil yang
   bisa langsung diterapkan.
5. **Pertimbangkan attention bidirectional di posisi readout** (2610.17205) sebagai
   eksperimen terpisah, bukan default.
6. **Latih gabungan sekali jalan** (docs/12) tetap berdiri; paper ini menambah bukti
   bahwa "decision training" tidak sentralnya di head, melainkan di backbone + data.

## Yang TIDAK diklaim

Tidak satu pun paper di atas memakai IndoBERT atau Bahasa Indonesia sebagai arena utama,
jadi hasilnya adalah panduan resep, bukan bukti untuk Saya. Semua butir di atas harus
diuji sebagai run terpisah dengan satu variabel.

## Hasil riset: kapasitas 124M dan praktik DAPT (2026-12-17)

Dua lane librarian. Ringkasan dengan angka dari paper; sitasi di bawah.

### Kapasitas: 124M jauh dari penuh
- Chinchilla (arXiv:2203.15556): optimal ±20 token/parameter -> 124,5M ≈ 2,49 miliar
  token. Indo4B (23,43 GB) kira-kira 1,6-2,4x titik itu; 30-50M tambahan hanya 1-2%.
- Memorization ±2 bit/parameter (arXiv:2404.05405) -> 124M ≈ 31 MB pengetahuan;
  informasi unik 30-50M token jauh di bawah itu.
- Tidak ada plateau keras; kualitas masih naik sampai 10.000 token/parameter
  (arXiv:2401.00448, abstrak), repetisi <=4 epoch hampir setara data unik
  (arXiv:2305.16264, abstrak).

### DAPT BERT-class: dosis dan gain
- Don't Stop Pretraining (arXiv:2004.10964): 2,11-8,10 miliar token per domain pada
  RoBERTa-base; gain task median +1,5 (rata-rata +2,75; ACL-ARC +12,4; AGNews 0).
- BioBERT 4,5B kata; SciBERT 3,17B token (+2,11 F1); Legal-BERT 12GB (~40 epoch;
  gain 0,2-2,5 poin); ClinicalBERT 2M catatan.
- TAPT: 27MB (~7M token) -> F1 83,4 vs DAPT 47GB -> 82,5 (Tabel 9 DSP). Kualitas
  korpus task lebih penting daripada volume.
- Pengetahuan vs gaya: continued pretraining lemah menaikkan akurasi pengetahuan
  (KnowLLM 2024, 2024.knowllm-1.9); adaptasi topik+gaya menyumbang sebagian besar
  perubahan loss (Zhang & Wu, ICLR 2024). MLM loss domain turun bukan bukti paham.
- Kasus 30-50M token untuk model yang sudah melihat 23GB: tidak ada studi langsung
  [X]. Bukti terdekat: gain loss domain sudah terlihat di 50M token pada Llama 1B/3B,
  terbesar <200M (arXiv:2512.12384, preprint).

### Forgetting dan resep
- Lupa terukur tanpa replay; replay 1% sudah membantu, 5% (weak shift) / 25% (strong
  shift) menyamai retraining, 50% justru menghambat (arXiv:2403.08763).
- Negative transfer nyata: HyperPartisan 86,6 -> 76,4 saat adaptasi ke domain tak relevan.
- Resep: LR 2e-5..1e-4 (batch 256-512), warmup 5-6%, 1 epoch dulu (tambah hanya bila dev
  naik), masking 15%, replay 5% Indo4B, DAPT lalu TAPT, ukur dengan (i) dev downstream,
  (ii) benchmark umum Indonesia sebelum/sesudah, (iii) probing; baseline wajib
  tanpa-DAPT vs DAPT vs DAPT+TAPT.

### Implikasi untuk keputusan "pindah ke indobert-large"
DAPT bukan alasan untuk pindah: 124M tidak dibatasi kapasitas untuk data sebanyak itu.
Yang dibatasi adalah kemampuan generalisasi ke opsi/tipe pertanyaan baru (uji klaim),
dan untuk itu bukti tetap menunjuk kapasitas/keragaman backbone. Urutan murah:
DAPT ringan dulu (30-50M token, 1 epoch, replay) -> ukur baterai klaim -> baru
putuskan large+proyeksi atau mmBERT-base.

## Hasil uji arm English DecisionBank + NexteraBERTv2-base (nb14, 2026-12-24)

Implementasi pertama resep DecisionBank (arXiv:2610.17205) di Bahasa Inggris:
`RikkaBotan/NexteraBERTv2-base` + head Laya 2 layer, full fine-tune soft CE
2 epoch, DDP 2×T4, 24.000 sampel train dari 83 family, dev/test 7 family unseen
masing-masing. Detail protokol dan tabel lengkap ada di docs/11 §27.

- Sinyal belajar unseen-family nyata: test akurasi 0,3399 (head acak) → 0,6662,
  loss 1,1589 → 0,7322, Brier 0,5585 → 0,3235; dev 0,3625 → 0,5638.
- Tidak merata: 6/7 family test naik, tetapi `boolq` turun 0,6151 → 0,5086 dan
  empat family lain hanya 0,43–0,51 (`mnli`, `helpsteer3_pref`,
  `prosocial_safety`, `rules_boolean`). `score` paling lemah (akurasi 0,5852,
  ECE 0,1050) dan 51,96% item test-nya terpotong; total test terpotong 33,21%.
- Kalibrasi temperature per qtype dari dev membantu dev (ECE 0,0708 → 0,0386)
  tetapi merusak test unseen-family (ECE 0,0450 → 0,0579) — tidak dipakai
  sebagai klaim.
- Catatan operasional: encoder remote memilih FlexAttention langsung saat CUDA;
  di T4 gagal Triton (shared-memory OOM), jadi layer `swa` dipaksa ke fallback
  SDPA (`HAS_FLEX_ATTENTION=False`) pada loader/gate/script. Ini syarat khusus
  arm Nextera di T4.
- Lisensi DecisionBank campuran termasuk unknown/non-komersial → bobot belum
  diunggah; champion judol tetap `keinan21/saya-base-v2` dan arena judol tidak
  diubah oleh pivot ini.
