# Referensi metode (batching, gradient checkpointing, interpolasi posisi)

PDF paper **tidak disimpan dan tidak di-push ke repo ini** karena
hak cipta/ketentuan redistribusi. Yang disimpan hanya sitasi dan tautan sumber
primernya (arXiv). Semantic Scholar API menolak akses tanpa API key dari IP ini
pada saat pengecekan (HTTP 429), jadi verifikasi dilakukan ke arXiv.

| metode | paper | dipakai untuk |
|---|---|---|
| Gradient checkpointing | Chen, Xu, Zhang, Guestrin (2016), *Training Deep Nets with Sublinear Memory Cost*, arXiv:1604.06174 | asal-usul gradient checkpointing: simpan aktivasi hanya di checkpoint, hitung ulang saat backward |
| Sequence packing untuk BERT | Krell, Kosec, Perez, Fitzgibbon (2021), *Efficient Sequence Packing without Cross-contamination*, arXiv:2107.02027 | packing sequence tanpa kontaminasi antarcontoh; percepatan ~2x pada pretraining BERT |
| Packing dengan Flash Attention | Kundu et al. (2024), *Enhancing Training Efficiency Using Packing with Flash Attention*, arXiv:2407.09105 | packing dengan position_ids untuk FlashAttention; dynamic padding sebagai baseline efisien |
| Interpolasi posisi | Chen et al. (2023), *Extending Context Window of Large Language Models via Position Interpolation*, arXiv:2306.15595 | interpolasi linear embedding posisi absolut untuk memperpanjang konteks di luar batas awal |

Catatan implementasi:

- Token-budget batching di script DDP adalah adaptasi engineering dari ide
  dynamic padding + pengelompokan berdasarkan panjang, bukan replica persis
  sequence packing Krell/Kundu.
- Gradient checkpointing parsial (`every_n_layers=2`) adalah opsi transformers
  di atas mekanisme Chen et al. 2016.
- Interpolasi posisi 512→1.024 mengikuti Chen et al. 2023 untuk APE, dengan
  fine-tuning sesudahnya; hasil langsung dari interpolasi biasanya terdegradasi.
