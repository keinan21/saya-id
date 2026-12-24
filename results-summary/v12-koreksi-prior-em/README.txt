Saya v2 -- koreksi prior EM tanpa label (post-hoc, tanpa training)
checkpoint: keinan21/saya-base-v2
variabel: koreksi prior EM tanpa label (post-hoc, tanpa training)
protokol utama: JUDOL_Q_ID (Bahasa Indonesia), penuh 34916 baris; raw vs EM transduktif; split dev 6000 -> test 28916 out-of-sample
protokol diagnostik: JUDOL_Q (Inggris), subset terkunci 6000 baris (seed=13)
pi_sumber utama: 0.50 (sensitivitas: 0.2, 0.5, 0.8)
split ID: dev 6000 / test 28916, seed 20261224, acak murni tanpa label
file: out/ (metrik-prior.csv, sensitivitas-pi-sumber.csv, estimasi-prior.json,
      per-baris-id.csv, status-run.csv, manifest.json)
catatan: oracle memakai label asli hanya sebagai batas diagnostik, bukan deployabel.
