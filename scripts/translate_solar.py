#!/usr/bin/env python3
"""Translate Solar-decisions corpus EN -> ID with OPUS-MT on Kaggle GPU.

Reads a JSONL pool (rows with state/question/options/kind + metadata),
translates state, question and option texts with Helsinki-NLP/opus-mt-en-id
(batched, GPU), leaving categorical tokens untouched:
  - noul options ["false","true"] pass through
  - score options that are pure numbers pass through
  - target distribution and all metadata fields pass through unchanged
Writes the translated JSONL incrementally (resume-safe: rows already in the
output by id are skipped) plus a progress JSON. Input is never modified.

Long texts (>480 tokens) are split at sentence boundaries, translated per
sentence, and rejoined; any remaining overlong piece is truncated by the
tokenizer and counted in the log (n_truncated_pieces).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

MODEL_ID = "Helsinki-NLP/opus-mt-en-id"
MAX_SRC_TOKENS = 480  # OPUS-MT Marian max position 512; keep margin


def split_sentences(text: str):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


def is_numeric_token(s: str) -> bool:
    return bool(re.fullmatch(r"-?\d+(\.\d+)?", str(s).strip()))


def fields_to_translate(row):
    """Yield (field_key, text) pairs that need translation, in row order."""
    yield ("state", row.get("state") or "")
    yield ("question", row.get("question") or "")
    kind = row.get("kind")
    for i, opt in enumerate(row.get("options") or []):
        s = str(opt)
        if kind == "noul" and s in ("false", "true"):
            continue
        if kind == "score" and is_numeric_token(s):
            continue
        yield (f"opt{i}", s)


class Translator:
    def __init__(self, device="cuda", batch=64):
        import torch
        from transformers import MarianMTModel, MarianTokenizer

        self.torch = torch
        self.device = device
        self.batch = batch
        self.tok = MarianTokenizer.from_pretrained(MODEL_ID)
        self.model = MarianMTModel.from_pretrained(MODEL_ID).to(device).eval()
        self.n_truncated = 0
        self.n_pieces = 0

    def _encode_len(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=True)["input_ids"])

    def translate_batch(self, texts):
        """Translate a list of strings (already sentence-sized)."""
        torch = self.torch
        out = []
        for s in range(0, len(texts), self.batch):
            chunk = texts[s:s + self.batch]
            enc = self.tok(chunk, return_tensors="pt", padding=True,
                           truncation=True, max_length=MAX_SRC_TOKENS).to(self.device)
            if enc["input_ids"].shape[1] >= MAX_SRC_TOKENS:
                self.n_truncated += 1
            with torch.no_grad():
                gen = self.model.generate(**enc, num_beams=1, max_length=512)
            out.extend(self.tok.batch_decode(gen, skip_special_tokens=True))
        return out

    def translate_text(self, text: str) -> str:
        if not text.strip():
            return text
        if self._encode_len(text) <= MAX_SRC_TOKENS:
            self.n_pieces += 1
            return self.translate_batch([text])[0]
        # sentence-split path
        pieces = split_sentences(text)
        solo = [p for p in pieces if self._encode_len(p) <= MAX_SRC_TOKENS]
        long_pieces = [p for p in pieces if self._encode_len(p) > MAX_SRC_TOKENS]
        translated = {}
        if solo:
            for p, t in zip(solo, self.translate_batch(solo)):
                translated[p] = t
        for p in long_pieces:  # tokenizer truncation inside translate_batch
            self.n_pieces += 1
            translated[p] = self.translate_batch([p])[0]
        self.n_pieces += len(solo)
        return " ".join(translated.get(p, p) for p in pieces)


def translate_row(row, translator: Translator):
    out = dict(row)
    texts = dict(fields_to_translate(row))
    # batch all short fields of the row in one go when possible
    keys = list(texts)
    vals = [texts[k] for k in keys]
    shorts = [v for v in vals if translator._encode_len(v) <= MAX_SRC_TOKENS]
    results = {}
    if shorts:
        for v, t in zip(shorts, translator.translate_batch(shorts)):
            results[v] = t
        translator.n_pieces = getattr(translator, "n_pieces", 0) + len(shorts)
    for v in vals:
        if v not in results:
            results[v] = translator.translate_text(v)
    for k in keys:
        if k == "state":
            out["state"] = results[texts[k]]
        elif k == "question":
            out["question"] = results[texts[k]]
        elif k.startswith("opt"):
            i = int(k[3:])
            opts = list(out.get("options") or [])
            opts[i] = results[texts[k]]
            out["options"] = opts
    return out


def load_done_ids(out_path: Path):
    done = set()
    if out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        done.add(json.loads(line)["id"])
                    except Exception:
                        pass
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="debug: first N rows only")
    ap.add_argument("--progress-every", type=int, default=2000)
    args = ap.parse_args()

    inp, outp = Path(args.input), Path(args.output)
    outp.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_ids(outp)
    print(f"resume: {len(done)} rows already translated", flush=True)

    translator = Translator(args.device, args.batch)
    rows_in = rows_out = chars = 0
    t0 = time.time()
    with inp.open(encoding="utf-8") as fin, outp.open("a", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rows_in += 1
            if args.limit and rows_in > args.limit:
                break
            row = json.loads(line)
            if row["id"] in done:
                continue
            chars += sum(len(v) for _, v in fields_to_translate(row))
            out_row = translate_row(row, translator)
            fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            fout.flush()
            rows_out += 1
            if rows_out % args.progress_every == 0:
                el = time.time() - t0
                rate = chars / max(el, 1e-9)
                eta_min = (chars / max(rate, 1e-9)) / 60.0
                prog = {"rows_in": rows_in, "rows_out_new": rows_out,
                        "chars_done": chars, "elapsed_s": round(el, 1),
                        "chars_per_s": round(rate, 1),
                        "eta_min_at_start_rate": round(eta_min, 1),
                        "n_truncated_pieces": translator.n_truncated}
                (outp.parent / (outp.stem + ".progress.json")).write_text(
                    json.dumps(prog, indent=2) + "\n", encoding="utf-8")
                print(json.dumps(prog), flush=True)
    total_time = round(time.time() - t0, 1)
    summary = {"rows_in": rows_in, "rows_translated_new": rows_out,
               "chars_translated_new": chars, "seconds": total_time,
               "chars_per_s": round(chars / max(total_time, 1e-9), 1)
               if chars else None,
               "n_pieces": translator.n_pieces,
               "n_truncated_pieces": translator.n_truncated,
               "model": MODEL_ID}
    (outp.parent / (outp.stem + ".summary.json")).write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
