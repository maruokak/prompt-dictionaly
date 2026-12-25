from __future__ import annotations

import sys
import argparse
import datetime as dt
import json
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from common import (
    PROTECTED_STATUSES,
    atomic_write_jsonl,
    atomic_write_text,
    load_topics_config,
    normalize_for_match,
    read_jsonl,
    slugify_id,
)


def term_similarity(a: str, b: str) -> float:
    na, nb = normalize_for_match(a), normalize_for_match(b)
    if not na or not nb:
        return 0.0
    ratio = SequenceMatcher(None, na, nb).ratio()
    sa, sb = set(na.split()), set(nb.split())
    jaccard = len(sa & sb) / float(len(sa | sb)) if (sa | sb) else 0.0
    return max(ratio, jaccard)


def build_index(vocab: list[dict[str, Any]]) -> dict[str, int]:
    idx: dict[str, int] = {}
    for i, entry in enumerate(vocab):
        keys = [entry.get("term", ""), *(entry.get("aliases") or [])]
        for k in keys:
            nk = normalize_for_match(str(k))
            if nk and nk not in idx:
                idx[nk] = i
    return idx


def merge_entries(
    vocab: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    topics_cfg: dict[str, Any],
    review_threshold: float = 0.80,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    topics_meta = topics_cfg.get("topics", {})
    index = build_index(vocab)
    reviews: list[dict[str, Any]] = []
    report = {
        "added": 0,
        "matched_existing": 0,
        "skipped_ineffective": 0,
        "review_queued": 0,
        "errors": 0,
    }
    today = dt.date.today().isoformat()

    for cand in candidates:
        term = str(cand.get("term", "")).strip()
        cand_topics = [str(t).strip() for t in (cand.get("topics") or []) if str(t).strip()]
        if not term or not cand_topics:
            report["errors"] += 1
            continue

        norm_term = normalize_for_match(term)
        if norm_term in index:
            entry = vocab[index[norm_term]]
            status = entry.get("status", "candidate")
            if status in PROTECTED_STATUSES:
                report["skipped_ineffective"] += 1
                continue
            merged_topics = sorted(set(entry.get("topics") or []) | set(cand_topics))
            entry["topics"] = merged_topics
            report["matched_existing"] += 1
            continue

        best_match: tuple[float, str] | None = None
        for entry in vocab:
            sim = term_similarity(term, str(entry.get("term", "")))
            if sim >= review_threshold and (best_match is None or sim > best_match[0]):
                best_match = (sim, str(entry.get("id", "")))

        if best_match is not None:
            reviews.append(
                {
                    "candidate": cand,
                    "similar_vocab_id": best_match[1],
                    "similarity": round(best_match[0], 4),
                }
            )
            report["review_queued"] += 1
            continue

        primary_topic = cand_topics[0]
        prefix = str(topics_meta.get(primary_topic, {}).get("prefix", primary_topic[:2] or "vx"))
        new_id = slugify_id(prefix, term)
        existing_ids = {str(e.get("id", "")) for e in vocab}
        if new_id in existing_ids:
            new_id = f"{new_id}_{len(vocab) + 1}"

        new_entry = {
            "id": new_id,
            "term": term,
            "topics": sorted(set(cand_topics)),
            "status": "candidate",
            "aliases": [],
            "models": {},
            "source": {
                "url": str(cand.get("source_url", "")),
                "added_at": today,
            },
            "notes": "",
        }
        vocab.append(new_entry)
        index[norm_term] = len(vocab) - 1
        report["added"] += 1

    return vocab, reviews, report


def main(argv: list[str] | None = None) -> None:
    args_list = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description="Merge candidates into vocab.jsonl")
    parser.add_argument("--vocab", type=Path, default=Path("vocab.jsonl"), help="Path to vocab.jsonl")
    parser.add_argument("--candidates", type=Path, default=Path("work/candidates.jsonl"))
    parser.add_argument("--topics", type=Path, default=Path("vocab_ops/topics.yml"))
    parser.add_argument("--review-out", type=Path, default=Path("work/merge_review.jsonl"))
    parser.add_argument("--report-out", type=Path, default=Path("work/merge_report.json"))
    parser.add_argument("--review-threshold", type=float, default=0.80)
    parser.add_argument("--dry-run", action="store_true")
 
    args = parser.parse_args(args_list)

    vocab = read_jsonl(args.vocab)
    candidates = read_jsonl(args.candidates)
    topics_cfg = load_topics_config(args.topics)

    merged, reviews, report = merge_entries(
        vocab=vocab,
        candidates=candidates,
        topics_cfg=topics_cfg,
        review_threshold=args.review_threshold,
    )

    if not args.dry_run:
        atomic_write_jsonl(args.vocab, merged)
        atomic_write_jsonl(args.review_out, reviews)
        atomic_write_text(args.report_out, json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
