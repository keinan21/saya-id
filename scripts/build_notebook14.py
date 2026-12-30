#!/usr/bin/env python3
"""Generate notebooks/14-solar-terjemahan-opus.ipynb (Kaggle 2xT4).

Reads scripts/translate_solar.py + scripts/audit_translation.py and embeds
them as string constants, so the notebook is self-contained except for the
input dataset: muhammadyusufsintara/saya-solar250k-en containing
solar_en_250k.jsonl, solar_en_val.jsonl, solar_en_cal.jsonl,
solar_en_ood.jsonl, solar_en_test.jsonl, audit.json (+ provenance).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "14-solar-terjemahan-opus.ipynb"
TRANSLATE_SRC = (ROOT / "scripts" / "translate_solar.py").read_text(encoding="utf-8")
AUDIT_SRC = (ROOT / "scripts" / "audit_translation.py").read_text(encoding="utf-8")


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


CELLS = [
    md("""# 14 — Terjemahan Solar→ID (OPUS-MT, Kaggle 2×T4)

Protokol: `docs/14-solar-id-protokol.md` (terkunci sebelum run). Corpus:
`SargeDev/solar-decisions-corpus-v4` @ `2b91072c…` (Apache-2.0), pool train
250k baris pertama (file order) + split val/cal/ood/test penuh.

- Mesin: `Helsinki-NLP/opus-mt-en-id` (Apache-2.0), greedy, batching pooled
  lintas baris (512 sekuens per `generate`, window 4000 baris per GPU).
- Hanya `state`+`question`+teks opsi diterjemahkan; token kategorikal
  (`false`/`true`, level score numerik) dan `target` tidak disentuh.
- **2 GPU dipakai penuh**: baris di-shard round-robin ke cuda:0/cuda:1
  (satu proses + satu replika model per GPU), di-merge kembali urutan input;
  nama GPU + peak memori per rank masuk summary JSON sebagai bukti.
- Output ditulis inkremental per baris (resume-safe): session mati di tengah
  → jalankan ulang, baris yang sudah ada dilewati.
- Audit sampel EN vs ID di cell terakhir sebelum training apa pun.
"""),
    code("""import json, shutil
from pathlib import Path

WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
INP = Path("/kaggle/input")
hits = sorted(INP.glob("**/solar_en_250k.jsonl")) if INP.exists() else []
print("diag /kaggle/input:", list(INP.iterdir()) if INP.exists() else "missing")
print("hits:", hits)
if not hits:
    raise RuntimeError("dataset input saya-solar250k-en tidak ditemukan")
BASE = hits[0].parent
OUT = WORK / "solar_id"
OUT.mkdir(parents=True, exist_ok=True)
print("BASE:", BASE)
for name in ["solar_en_val.jsonl", "solar_en_cal.jsonl", "solar_en_ood.jsonl", "solar_en_test.jsonl"]:
    print(name, (BASE / name).exists())
"""),
    code("TRANSLATE_SRC = " + repr(TRANSLATE_SRC) + "\n"),
    code("AUDIT_SRC = " + repr(AUDIT_SRC) + "\n"),
    code("""(WORK / "translate_solar.py").write_text(TRANSLATE_SRC, encoding="utf-8")
(WORK / "audit_translation.py").write_text(AUDIT_SRC, encoding="utf-8")
print("scripts written:", (WORK / 'translate_solar.py').stat().st_size,
      (WORK / 'audit_translation.py').stat().st_size)
"""),
    code("""import subprocess, sys, torch
print("torch", torch.__version__, "cuda devices:", torch.cuda.device_count(),
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
if torch.cuda.device_count() < 2:
    raise RuntimeError("butuh 2 GPU (Kaggle T4 x2); terdeteksi %d" % torch.cuda.device_count())
def run(cmd):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"gagal rc={r.returncode}: {' '.join(cmd)}")
    return r
"""),
    md("""## 1. Smoke 200 baris dulu (batching pooled v2; ukur throughput nyata)"""),
    code("""run([sys.executable, str(WORK / "translate_solar.py"),
     "--input", str(BASE / "solar_en_250k.jsonl"),
     "--output", str(OUT / "solar_id_smoke50.jsonl"),
     "--limit", "200", "--batch", "512", "--ngpu", "2"])
print(open(OUT / "solar_id_smoke50.jsonl").readline()[:600])
_smoke = json.loads((OUT / "solar_id_smoke50.summary.json").read_text())
for _w in _smoke["workers"]:
    print("SMOKE gpu%d %s peak %.0fMB chars/s %.0f truncated %d" % (
        _w["gpu_id"], _w.get("device_name"), _w.get("peak_allocated_mb") or -1,
        _w.get("chars_per_s") or -1, _w["n_truncated_pieces"]))
"""),
    md("""## 2. Terjemahan penuh 250k (resume-safe; jalankan ulang bila sesi mati)"""),
    code("""run([sys.executable, str(WORK / "translate_solar.py"),
     "--input", str(BASE / "solar_en_250k.jsonl"),
     "--output", str(OUT / "solar_id_250k.jsonl"),
     "--batch", "512", "--window-rows", "4000", "--progress-every", "4000", "--ngpu", "2"])
"""),
    md("""## 3. Split pendukung (val/cal/ood/test) — sama, inkremental"""),
    code("""for name in ["solar_en_val.jsonl", "solar_en_cal.jsonl", "solar_en_ood.jsonl", "solar_en_test.jsonl"]:
    out_name = name.replace("solar_en_", "solar_id_")
    run([sys.executable, str(WORK / "translate_solar.py"),
         "--input", str(BASE / name),
         "--output", str(OUT / out_name),
         "--batch", "512", "--window-rows", "4000", "--progress-every", "4000", "--ngpu", "2"])
"""),
    md("""## 4. Audit sampel EN vs ID"""),
    code("""run([sys.executable, str(WORK / "audit_translation.py"),
     "--en", str(BASE / "solar_en_250k.jsonl"),
     "--id", str(OUT / "solar_id_250k.jsonl"),
     "--sample", "200", "--seed", "20261229",
     "--out", str(OUT / "translation-audit.json")])
"""),
    md("""## 5. Zip hasil (corpus ID + audit + progress; tanpa bobot)"""),
    code("""zip_base = WORK / "saya-solar-id-hasil"
if zip_base.with_suffix(".zip").exists():
    zip_base.with_suffix(".zip").unlink()
shutil.make_archive(str(zip_base), "zip", root_dir=str(OUT), base_dir=".")
zp = zip_base.with_suffix(".zip")
print("zip:", zp, zp.stat().st_size // (1024 * 1024), "MB")
copy = OUT / "saya-solar-id-hasil.zip"
shutil.copy2(zp, copy)
print("also:", copy)
"""),
]


def main():
    nb = {"cells": CELLS,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"},
                       "accelerator": "GPU"},
          "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
