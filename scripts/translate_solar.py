#!/usr/bin/env python3
"""Translate Solar-decisions corpus EN -> ID with OPUS-MT on Kaggle GPU(s).

Pipeline (v2, batched properly):
  Rows are parsed first, then ALL short fields (state/question/option texts
  <= MAX_SRC_TOKENS) from a large window of rows are pooled, deduplicated,
  sorted by token length, and translated in a handful of large GPU batches
  (``--batch`` sequences per generate call). Long fields are sentence-split
  and their pieces enter the same pool. Results map back by exact text, so
  chunking never changes semantics. Categorical tokens (noul false/true,
  numeric score options) and the ``target`` distribution pass through
  untouched.

With --ngpu 2 the row stream is sharded round-robin across cuda:0/cuda:1
(one worker process + one model replica per GPU); shard outputs are merged
back in input order at the end. Each shard file is written incrementally
(resume-safe: ids already present are skipped) and carries progress +
summary JSON including GPU name and peak memory, so 2-GPU use is provable
from artifacts. Input is never modified.

Any piece still longer than MAX_SRC_TOKENS after sentence-splitting is
truncated by the tokenizer and counted (n_truncated_pieces).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import time
from pathlib import Path

MODEL_ID = "Helsinki-NLP/opus-mt-en-id"
MAX_SRC_TOKENS = 480  # OPUS-MT Marian max position 512; keep margin
WINDOW_ROWS = 4000    # rows buffered per translation window (per worker)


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


class BatchTranslator:
    """Collect texts, then translate them in length-sorted large batches."""

    def __init__(self, device="cuda", batch=512):
        import torch
        from transformers import MarianMTModel, MarianTokenizer

        self.torch = torch
        self.device = device
        self.batch = batch
        self.tok = MarianTokenizer.from_pretrained(MODEL_ID)
        self.model = MarianMTModel.from_pretrained(MODEL_ID).to(device).eval()
        self.n_truncated = 0
        self.n_pieces = 0
        self._len_cache = {}

    # -- length handling -------------------------------------------------
    def tok_len(self, text: str) -> int:
        n = self._len_cache.get(text)
        if n is None:
            n = len(self.tok(text, add_special_tokens=True)["input_ids"])
            self._len_cache[text] = n
        return n

    def pieces_for(self, text: str):
        """Sentence pieces if long, else the text itself. Pieces may still
        exceed MAX_SRC_TOKENS for pathological single sentences — those are
        counted as truncated when translated."""
        if self.tok_len(text) <= MAX_SRC_TOKENS:
            return (text,)
        return tuple(split_sentences(text) or (text,))

    # -- core batched translate ------------------------------------------
    def translate_pooled(self, texts):
        """Translate a deduplicated list of unique strings.

        Sorts by token length (min padding), then chunks by a **token
        budget** (batch x padded-length), not just sequence count: a chunk
        of 512 long sequences OOMs the decoder KV cache on a 16GB T4,
        while 512 short ones is fine. On OOM the chunk is halved and
        retried (down to 1), so a single window can never kill the run.
        Overlong inputs truncate (counted).
        """
        torch = self.torch
        order = sorted(texts, key=lambda t: self.tok_len(t))
        results = {}
        chunks, cur = [], []
        cur_max = 0
        for t in order:
            n = self.tok_len(t)
            new_max = max(cur_max, n)
            if cur and (len(cur) + 1) * new_max > self._token_budget():
                chunks.append(cur)
                cur, cur_max = [], 0
                new_max = n
            cur.append(t)
            cur_max = new_max
            if len(cur) >= self.batch:
                chunks.append(cur)
                cur, cur_max = [], 0
        if cur:
            chunks.append(cur)
        for chunk in chunks:
            self._translate_chunk(chunk, results)
        return results

    def _token_budget(self):
        # ~ decoder KV + cross-attention fits comfortably on 16GB T4.
        return 65536

    def _translate_chunk(self, chunk, results):
        torch = self.torch
        try:
            self._run_chunk(chunk, results)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(chunk) == 1:
                raise
            mid = len(chunk) // 2
            self._translate_chunk(chunk[:mid], results)
            self._translate_chunk(chunk[mid:], results)

    def _run_chunk(self, chunk, results):
        torch = self.torch
        enc = self.tok(chunk, return_tensors="pt", padding=True,
                       truncation=True, max_length=MAX_SRC_TOKENS).to(self.device)
        if enc["input_ids"].shape[1] >= MAX_SRC_TOKENS:
            self.n_truncated += int((enc["attention_mask"].sum(1) >= MAX_SRC_TOKENS).sum().item())
        with torch.no_grad():
            gen = self.model.generate(**enc, num_beams=1, max_length=512)
        for src, dst in zip(chunk, self.tok.batch_decode(gen, skip_special_tokens=True)):
            results[src] = dst
        self.n_pieces += len(chunk)


def translate_window(rows, translator: BatchTranslator):
    """Translate all fields of `rows` via one pooled pass. Returns new rows."""
    # Collect unique pieces (whole short fields + pieces of long fields).
    need = set()
    plans = []  # per row: list of (field_key, [(piece), ...])
    for row in rows:
        plan = []
        for key, text in fields_to_translate(row):
            if not text.strip():
                plan.append((key, (text,)))
                continue
            pieces = translator.pieces_for(text)
            plan.append((key, pieces))
            need.update(pieces)
        plans.append(plan)
    translated = translator.translate_pooled(sorted(need)) if need else {}

    out_rows = []
    for row, plan in zip(rows, plans):
        out = dict(row)
        for key, pieces in plan:
            vals = [translated[p] for p in pieces]
            joined = " ".join(v.strip() for v in vals).strip()
            if key == "state":
                out["state"] = joined
            elif key == "question":
                out["question"] = joined
            elif key.startswith("opt"):
                i = int(key[3:])
                opts = list(out.get("options") or [])
                opts[i] = joined
                out["options"] = opts
        out_rows.append(out)
    return out_rows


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


def iter_input_rows(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def process_file(inp, outp, device, batch, limit, ngpu=1, gpu_id=0,
                 progress_every=2000, window_rows=WINDOW_ROWS):
    """Translate this worker's shard (rows where idx % ngpu == gpu_id).

    With `limit`, the worker handles at most `limit` of its shard rows.
    Returns the summary dict (also written next to the output).
    """
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    inp, outp = Path(inp), Path(outp)
    outp.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_ids(outp)
    print(f"[gpu{gpu_id}] resume: {len(done)} rows already translated", flush=True)

    translator = BatchTranslator(device, batch)
    rows_in = rows_seen = rows_out = chars = 0
    t0 = time.time()

    def flush_window(buf):
        nonlocal rows_out
        if not buf:
            return
        for out_row in translate_window(buf, translator):
            fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            rows_out += 1
        fout.flush()

    buf = []
    with inp.open(encoding="utf-8") as fin, outp.open("a", encoding="utf-8") as fout:
        for idx, line in enumerate(fin):
            if not line.strip():
                continue
            rows_in += 1
            if idx % ngpu != gpu_id:
                continue
            rows_seen += 1
            if limit is not None and rows_seen > limit:
                break
            row = json.loads(line)
            if row["id"] in done:
                continue
            chars += sum(len(v) for _, v in fields_to_translate(row))
            buf.append(row)
            if len(buf) >= window_rows:
                flush_window(buf)
                buf = []
                if rows_out % progress_every < window_rows and rows_out:
                    el = time.time() - t0
                    prog = {"gpu_id": gpu_id, "ngpu": ngpu, "device": str(device),
                            "rows_in_total": rows_in, "rows_out_new": rows_out,
                            "chars_done": chars, "elapsed_s": round(el, 1),
                            "chars_per_s": round(chars / max(el, 1e-9), 1),
                            "n_truncated_pieces": translator.n_truncated,
                            "n_pieces": translator.n_pieces}
                    (outp.parent / (outp.stem + ".progress.json")).write_text(
                        json.dumps(prog, indent=2) + "\n", encoding="utf-8")
                    print(f"[gpu{gpu_id}] " + json.dumps(prog), flush=True)
        flush_window(buf)
    total_time = round(time.time() - t0, 1)
    summary = {"gpu_id": gpu_id, "ngpu": ngpu, "device": str(device),
               "rows_in_total": rows_in, "rows_in_shard": rows_seen,
               "rows_translated_new": rows_out, "chars_translated_new": chars,
               "seconds": total_time,
               "chars_per_s": round(chars / max(total_time, 1e-9), 1) if chars else None,
               "n_pieces": translator.n_pieces,
               "n_truncated_pieces": translator.n_truncated,
               "model": MODEL_ID, "batch_per_generate": batch,
               "window_rows": window_rows}
    try:
        import torch
        if str(device).startswith("cuda"):
            gi = torch.cuda.current_device()
            summary["device_name"] = torch.cuda.get_device_name(gi)
            summary["peak_allocated_mb"] = round(
                torch.cuda.max_memory_allocated(gi) / 1e6, 1)
    except Exception as e:  # noqa: BLE001
        summary["gpu_info_error"] = f"{type(e).__name__}: {e}"
    (outp.parent / (outp.stem + ".summary.json")).write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[gpu{gpu_id}] done " + json.dumps(summary), flush=True)
    return summary


def _worker_entry(task):
    inp, shard, gpu_id, ngpu, batch, limit, progress_every = task
    return process_file(inp, shard, f"cuda:{gpu_id}", batch, limit,
                        ngpu=ngpu, gpu_id=gpu_id, progress_every=progress_every)


def merge_shards(inp, shard_paths, outp, limit=None):
    """Merge shard outputs (+ any pre-existing output) in input order.

    Fails loud if any covered input row is missing from every source.
    With `limit`, only the first `limit` input rows are covered (smoke mode:
    shards hold a strided prefix, so the merged file is that prefix in order).
    """
    inp, outp = Path(inp), Path(outp)
    by_id = {}
    sources = [Path(p) for p in shard_paths] + ([outp] if outp.exists() else [])
    for sp in sources:  # later sources (existing output) are fallback only
        if not sp.exists():
            continue
        for row in iter_input_rows(sp):
            by_id.setdefault(row["id"], row)
    ordered, missing = [], []
    for n, row in enumerate(iter_input_rows(inp)):
        if limit is not None and n >= limit:
            break
        got = by_id.get(row["id"])
        if got is None:
            missing.append(row["id"])
        else:
            ordered.append(got)
    if missing:
        raise RuntimeError(
            f"merge incomplete: {len(missing)} input rows untranslated, e.g. {missing[:5]}")
    tmp = outp.with_suffix(outp.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in ordered:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(outp)
    return {"merged_rows": len(ordered), "sources": [str(s) for s in sources]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ngpu", type=int, default=1)
    ap.add_argument("--batch", type=int, default=512,
                    help="sequences per generate() call (large = fast; T4 16GB)")
    ap.add_argument("--window-rows", type=int, default=WINDOW_ROWS)
    ap.add_argument("--limit", type=int, default=None,
                    help="debug: first N rows per worker")
    ap.add_argument("--progress-every", type=int, default=2000)
    args = ap.parse_args()

    inp, outp = Path(args.input), Path(args.output)
    outp.parent.mkdir(parents=True, exist_ok=True)

    if args.ngpu > 1:
        import multiprocessing as mp
        import torch
        ndev = torch.cuda.device_count()
        if ndev < args.ngpu:
            raise RuntimeError(
                f"--ngpu {args.ngpu} requested but only {ndev} CUDA devices visible")
        base_stem = outp.stem
        shard_paths = [outp.parent / f"{base_stem}.shard{g}.jsonl"
                       for g in range(args.ngpu)]
        tasks = [(str(inp), str(shard_paths[g]), g, args.ngpu,
                  args.batch, args.limit, args.progress_every)
                 for g in range(args.ngpu)]
        ctx = mp.get_context("fork")
        procs = [ctx.Process(target=_worker_entry, args=(t,)) for t in tasks]
        t0 = time.time()
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        wall = round(time.time() - t0, 1)
        bad = [(i, p.exitcode) for i, p in enumerate(procs) if p.exitcode != 0]
        if bad:
            raise RuntimeError(f"worker(s) failed: {bad}")
        summaries = []
        for g in range(args.ngpu):
            sp = outp.parent / (shard_paths[g].stem + ".summary.json")
            summaries.append(json.loads(sp.read_text(encoding="utf-8")))
        dev_names = [s.get("device_name") for s in summaries]
        peaks = [s.get("peak_allocated_mb") for s in summaries]
        print(f"2-GPU proof: devices={dev_names} peak_mb={peaks} wall={wall}s",
              flush=True)
        merge = merge_shards(inp, shard_paths, outp, limit=args.limit)
        total = {
            "ngpu": args.ngpu, "wall_seconds": wall,
            "workers": summaries, "merge": merge,
            "rows_translated_total": sum(
                s["rows_translated_new"] for s in summaries),
            "chars_translated_total": sum(
                s["chars_translated_new"] for s in summaries),
            "n_truncated_pieces_total": sum(
                s["n_truncated_pieces"] for s in summaries),
        }
        (outp.parent / (outp.stem + ".summary.json")).write_text(
            json.dumps(total, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: total[k] for k in
                          ("ngpu", "wall_seconds", "rows_translated_total",
                           "chars_translated_total",
                           "n_truncated_pieces_total")}, indent=2))
        return 0

    device = args.device or ("cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu")
    summary = process_file(inp, outp, device, args.batch, args.limit,
                           ngpu=1, gpu_id=0, progress_every=args.progress_every,
                           window_rows=args.window_rows)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
