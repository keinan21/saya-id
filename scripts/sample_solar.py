#!/usr/bin/env python3
"""Sample Solar-decisions corpus v4 → 250k-row pool(s) + per-split side files.

Input: pinned raw JSONL files (default /tmp/opencode/solar, sha256 in
docs/14). Output (default /tmp/opencode/solar250k):
  solar_en_250k.jsonl     train pool #1: first 250,000 rows of train.jsonl
                          in file order (deterministic; no shuffle)
  solar_en_250k_b.jsonl   train pool #2 (--pool-b): the NEXT 250,000 rows
                          (file lines 250,001..500,000) shuffled with a
                          fixed seed for a representative order
  solar_en_val.jsonl      full validation split (18,813)
  solar_en_cal.jsonl      full calibration split (13,589)
  solar_en_ood.jsonl      full OOD split (17,720)
  solar_en_test.jsonl     full test split (10,000)
  audit.json              counts, kind/domain distribution, char stats
                          (per pool when --pool-b is set)

All rows are copied verbatim (no field edits). Text-field char counts are
computed over the fields the translation step will send to MT:
state + question + option texts (score numeric options and noul
false/true tokens excluded per locked carve-out).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import statistics
from pathlib import Path

TRAIN_POOL_TARGET = 250_000


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def translatable_chars(row) -> int:
    n = len(row.get("state") or "") + len(row.get("question") or "")
    kind = row.get("kind")
    opts = row.get("options") or []
    if kind == "noul":
        return n  # false/true tokens pass through untranslated
    for o in opts:
        s = str(o)
        if kind == "score" and s.lstrip("-").isdigit():
            continue  # numeric rubric tokens pass through
        n += len(s)
    return n


def iter_rows(path: Path):
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if line:
                yield i, json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/tmp/opencode/solar")
    ap.add_argument("--out", default="/tmp/opencode/solar250k")
    ap.add_argument("--train-target", type=int, default=TRAIN_POOL_TARGET)
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    audit = {"builder": "scripts/sample_solar.py", "files": {}}

    # --- train pool: first N rows in file order ---
    train_path = raw / "train.jsonl"
    assert train_path.exists(), train_path
    dest = out / "solar_en_250k.jsonl"
    kinds = collections.Counter()
    domains = collections.Counter()
    chars = []
    n = 0
    with dest.open("w", encoding="utf-8") as w:
        for _lineno, row in iter_rows(train_path):
            if n >= args.train_target:
                break
            w.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            kinds[row.get("kind")] += 1
            domains[row.get("domain")] += 1
            chars.append(translatable_chars(row))
    assert n == args.train_target, n
    audit["files"]["solar_en_250k.jsonl"] = {
        "rows": n, "source": "train.jsonl (first N in file order)",
        "kinds": dict(kinds), "domains_top": domains.most_common(15),
        "sha256": sha256_file(dest), "bytes": dest.stat().st_size,
    }

    # --- side splits: copy verbatim ---
    side_map = {
        "validation.jsonl": "solar_en_val.jsonl",
        "calibration.jsonl": "solar_en_cal.jsonl",
        "ood.jsonl": "solar_en_ood.jsonl",
        "test.jsonl": "solar_en_test.jsonl",
    }
    for src_name, dst_name in side_map.items():
        src, dst = raw / src_name, out / dst_name
        k2 = collections.Counter()
        d2 = collections.Counter()
        c2 = []
        n2 = 0
        with dst.open("w", encoding="utf-8") as w:
            for _lineno, row in iter_rows(src):
                w.write(json.dumps(row, ensure_ascii=False) + "\n")
                n2 += 1
                k2[row.get("kind")] += 1
                d2[row.get("domain")] += 1
                c2.append(translatable_chars(row))
        audit["files"][dst_name] = {
            "rows": n2, "source": src_name, "kinds": dict(k2),
            "domains_top": d2.most_common(15),
            "sha256": sha256_file(dst), "bytes": dst.stat().st_size,
        }
        chars.extend(c2[:0])  # char stats below cover train pool only

    # --- char stats over the 250k train pool ---
    qs = statistics.quantiles(chars, n=100) if chars else []
    audit["char_stats_train250k"] = {
        "total_chars": sum(chars),
        "mean": round(statistics.fmean(chars), 1) if chars else None,
        "median": statistics.median(chars) if chars else None,
        "p90": qs[89] if len(qs) >= 90 else None,
        "p99": qs[98] if len(qs) >= 99 else None,
        "max": max(chars) if chars else None,
    }
    (out / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit["char_stats_train250k"], indent=2))
    for name, info in audit["files"].items():
        print(f"{name}: rows={info['rows']} kinds={info['kinds']} "
              f"sha256={info['sha256'][:12]}…")


if __name__ == "__main__":
    main()
