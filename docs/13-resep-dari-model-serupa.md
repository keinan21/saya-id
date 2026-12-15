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
2. **Koreksi prior EM tanpa label pada dev untuk task dengan prior jauh berbeda**
   (judol 84/16). Bukti: arXiv:2610.26325. Murah, tanpa training, dan tidak menyentuh
   test set.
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
