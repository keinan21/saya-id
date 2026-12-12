# 04 — Kontrak keputusan (domain penipuan & judi online)

Prinsip: model **hanya menjawab**, kode yang **memutuskan**. Semua aturan tindakan
ditulis di kode, bukan di model.

## 1. Masukan (state)

```
teks       : isi pesan (SMS / WhatsApp / komentar / iklan)
pengirim   : dikenal | tidak dikenal | tidak berlaku
ada_link   : ya | tidak        (dihitung di kode, bukan ditebak model)
sumber     : sms | whatsapp | komentar | iklan | lainnya
```

Catatan: `ada_link` dihitung di kode karena model kecil sering salah pada hal yang
bisa dihitung pasti. Hal yang bisa dihitung, jangan ditanyakan ke model.

## 2. Pertanyaan (satu kali baca, beberapa pertanyaan)

| Nama | Tipe | Pilihan / skala | Kenapa dipisah |
|---|---|---|---|
| `is_penipuan` | noul (ya/tidak + peluang) | — | inti tugas |
| `kategori` | choice | `judi_online`, `pinjol_ilegal`, `undian_hadiah`, `impersonasi_bank`, `investasi_bodong`, `lowongan_palsu`, `bukan_penipuan` | satu label gabungan membuat model bingung antara "ilegal" dan "menipu" |
| `bahaya` | score | 0–3 | untuk memilih tindakan |
| `bukti` | excerpt (opsional) | potongan teks | dipakai untuk audit manusia; bonus kalau encoder sanggup |

### Definisi kategori (harus tegas, ini yang menentukan kualitas label)

- **judi_online** — mengajak/menawarkan judi, slot, kasino, taruhan. Biasanya tidak
  "menipu" dalam arti mengambil uang lewat tipu daya, tapi ilegal dan harus diblokir.
- **pinjol_ilegal** — pinjaman tanpa izin, bunga tidak wajar, ancaman penyebaran data.
- **undian_hadiah** — "selamat Anda menang", minta biaya administrasi/klik link.
- **impersonasi_bank** — mengaku bank/instansi, minta OTP/PIN/data kartu.
- **investasi_bodong** — janji untung tetap, rekrut anggota, skema ponzi.
- **lowongan_palsu** — kerja dengan syarat transfer/biaya di muka.
- **bukan_penipuan** — promosi sah, obrolan biasa, spam iklan non-penipuan.

Aturan tambahan: kalau satu pesan memenuhi dua kategori, pilih **yang paling berbahaya**;
catat kategori kedua di kolom terpisah (bukan dijawab model).

## 3. Aturan tindakan (kode, bukan model)

| Kondisi | Tindakan |
|---|---|
| `bahaya` = 3 dan `is_penipuan` ≥ 0.8 | blokir otomatis |
| `bahaya` = 2 | sembunyikan + antre tinjau manusia |
| `bahaya` = 1 | tandai, tetap tampil |
| `bahaya` = 0 | biarkan |
| keyakinan jawaban < 0.7 | **jangan putuskan** → antre manusia |

Ambang 0.7 bukan angka keramat; nanti dipilih dari data validasi untuk mencapai
presisi target (mis. 95%) dan **cakupan dilaporkan bersama presisi**.

## 4. Data uji harus beda sumber

- Latih: SMS (atau komentar), uji: komentar (atau SMS). Silang.
- Simpan 300 contoh "segar" yang tidak dilihat sampai akhir.
- Jangan split acak. Split acak = skor palsu.

## 5. Yang sengaja TIDAK dilakukan

- Tidak memakai model generatif untuk menulis alasan. Kalau butuh alasan, ambil
  potongan teks (`bukti`), bukan kalimat karangan.
- Tidak menambahkan pertanyaan "apakah ini spam?" — tumpang tindih dengan kategori
  dan menambah label noise.
- Tidak memakai ambang keyakinan global tanpa kalibrasi; kalibrasi dulu di validasi.
