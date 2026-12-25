from __future__ import annotations

import sys
import argparse
from html import parser
import json
from pathlib import Path
from typing import Any

from common import atomic_write_jsonl, load_topics_config, normalize_for_match, read_jsonl

EXCLUDED_DEFAULT = frozenset({"ineffective", "deprecated"})


def build_jobs(
    vocab: list[dict[str, Any]],
    topics_cfg: dict[str, Any],
    topic: str,
    statuses: list[str],
    model_key: str,
    token_type: str = "object",
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    status_set = {s.strip() for s in statuses if s.strip()} - EXCLUDED_DEFAULT
    topic_cfg = (topics_cfg.get("topics") or {}).get(topic, {})
    base_prompt = str(
        topic_cfg.get("default_base_prompt")
        or "nsfw, best quality, amazing quality, very aesthetic, absurdres, newest, 1girl, upper body"
    ).strip()

    seen_terms: set[str] = set()
    jobs: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []
    skipped = 0

    for entry in vocab:
        status = str(entry.get("status", ""))
        entry_topics = [str(t) for t in (entry.get("topics") or [])]
        if status not in status_set or topic not in entry_topics:
            skipped += 1
            continue

        phrase = str(entry.get("term", "")).strip()
        norm = normalize_for_match(phrase)
        if not norm or norm in seen_terms:
            skipped += 1
            continue
        seen_terms.add(norm)

        entry_id = str(entry.get("id", norm.replace(" ", "_")))
        job_id = f"{entry_id}__{topic}"
        prompt_without = base_prompt
        prompt_with = f"{base_prompt}, {phrase}"

        jobs.append(
            {
                "job_id": job_id,
                "prompt_with": prompt_with,
                "prompt_without": prompt_without,
                "target_phrase": phrase,
                "token_type": token_type,
            }
        )
        meta_rows.append(
            {
                "job_id": job_id,
                "vocab_id": entry_id,
                "model": model_key,
                "topic": topic,
                "source": entry.get("source", {}),
            }
        )

        if limit is not None and len(jobs) >= limit:
            break

    return jobs, meta_rows, {"emitted": len(jobs), "skipped": skipped}


def main(argv: list[str] | None = None) -> None:
    args_list = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description="Build jobs.jsonl from vocab.jsonl")
    
    parser.add_argument("--vocab", type=Path, default=Path("vocab.jsonl"), help="Path to vocab.jsonl")
    parser.add_argument("--topics", type=Path, default=Path("vocab_ops/topics.yml"), help="Path to topics.yml")
    parser.add_argument("--topic", required=True, help="Topic key in topics.yml")
    parser.add_argument("--status", action="append", default=["candidate"], help="Status to include (repeatable)")
    parser.add_argument("--model", default="illustrious", help="Model key in vocab models dict")
    parser.add_argument("--token-type", default="object", help="Token type for generated jobs")
    parser.add_argument("--out", type=Path, default=Path("work/jobs.jsonl"), help="Path to output jobs.jsonl")
    parser.add_argument("--meta-out", type=Path, default=Path("work/jobs_meta.jsonl"), help="Path to output jobs_meta.jsonl")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of jobs to generate")
    
    if not args_list:
        parser.print_help()
        return 0

    args = parser.parse_args(args_list)

    vocab = read_jsonl(args.vocab)
    topics_cfg = load_topics_config(args.topics)
    jobs, meta_rows, stats = build_jobs(
        vocab=vocab,
        topics_cfg=topics_cfg,
        topic=args.topic,
        statuses=args.status,
        model_key=args.model,
        token_type=args.token_type,
        limit=args.limit,
    )
    atomic_write_jsonl(args.out, jobs)
    atomic_write_jsonl(args.meta_out, meta_rows)
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
