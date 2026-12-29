#!/usr/bin/env python3
"""Audit EN->ID translation quality on a sample of translated rows.

Usage: audit_translation.py --en solar_en_250k.jsonl --id solar_id_250k.jsonl \
         --sample 200 --seed 20261229 --out audit/translation-audit.json

Checks per sampled row (fields: state, question, options):
  - id present in both files, kind/target/options-length unchanged
  - categorical tokens unchanged (noul false/true, numeric score options)
  - target distribution unchanged and still sums to ~1
  - non-empty translations; length ratio ID/EN in [0.3, 3.0] band counts
  - looks-Indonesian heuristic: share of Indonesian stopwords present
Generates side-by-side EN/ID pairs (truncated) for eyeball review.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from pathlib import Path

ID_WORDS = {
    "yang", "dan", "adalah", "tidak", "ini", "itu", "dengan", "untuk", "pada",
    "dalam", "juga", "akan", "telah", "sudah", "atau", "karena", "tetapi",
    "namun", "oleh", "sebagai", "jika", "maka", "dari", "ke", "di", "ada",
}
EN_WORDS = {
    "the", "and", "is", "are", "will", "would", "should", "this", "that",
    "with", "for", "from", "have", "has", "not", "but", "when", "which",
}


def wordset(text: str):
    return set(re.findall(r"[a-z']+", text.lower()))


def looks_indonesian(text: str) -> bool:
    w = wordset(text)
    return len(w & ID_WORDS) > len(w & EN_WORDS)


def load_by_id(path: Path):
    d = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                d[r["id"]] = r
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--en", required=True)
    ap.add_argument("--id", required=True, dest="id_path")
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    en = load_by_id(Path(args.en))
    idd = load_by_id(Path(args.id_path))
    common = sorted(set(en) & set(idd))
    print(f"EN rows={len(en)} ID rows={len(idd)} common={len(common)}")
    if not common:
        raise SystemExit("no common ids — wrong files?")
    rng = random.Random(args.seed)
    sample = rng.sample(common, min(args.sample, len(common)))

    stats = {
        "n_sampled": len(sample),
        "kind_changed": 0, "target_changed": 0, "target_bad_sum": 0,
        "options_len_changed": 0, "categorical_changed": 0,
        "empty_translation": 0, "looks_indonesian_fields": 0,
        "total_fields": 0, "len_ratio_out_of_band": 0,
    }
    ratios = []
    pairs = []
    for rid in sample:
        e, t = en[rid], idd[rid]
        if e.get("kind") != t.get("kind"):
            stats["kind_changed"] += 1
        if e.get("target") != t.get("target"):
            stats["target_changed"] += 1
        tgt = t.get("target") or []
        if tgt and abs(sum(tgt) - 1.0) > 1e-5:
            stats["target_bad_sum"] += 1
        eo, to = e.get("options") or [], t.get("options") or []
        if len(eo) != len(to):
            stats["options_len_changed"] += 1
        for a, b in zip(eo, to):
            if (a in ("false", "true") or (isinstance(a, str) and a.lstrip("-").isdigit())) and a != b:
                stats["categorical_changed"] += 1
        for field in ("state", "question"):
            ev, tv = e.get(field) or "", t.get(field) or ""
            stats["total_fields"] += 1
            if not tv.strip():
                stats["empty_translation"] += 1
            if looks_indonesian(tv):
                stats["looks_indonesian_fields"] += 1
            if ev.strip():
                r = len(tv) / max(len(ev), 1)
                ratios.append(r)
                if r < 0.3 or r > 3.0:
                    stats["len_ratio_out_of_band"] += 1
        if len(pairs) < 12:
            pairs.append({
                "id": rid, "kind": e.get("kind"),
                "en_state": (e.get("state") or "")[:300],
                "id_state": (t.get("state") or "")[:300],
                "en_q": (e.get("question") or "")[:200],
                "id_q": (t.get("question") or "")[:200],
                "en_opts": eo, "id_opts": to,
            })

    stats["len_ratio_median"] = round(statistics.median(ratios), 3) if ratios else None
    stats["looks_indonesian_share"] = round(
        stats["looks_indonesian_fields"] / max(stats["total_fields"], 1), 4)
    report = {"stats": stats, "pairs_for_eyeball": pairs}
    print(json.dumps(stats, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
