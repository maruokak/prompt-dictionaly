#!/usr/bin/env python3
from __future__ import annotations

import sys
import argparse
import json
import os
import re
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml


def normalize_term(text: str) -> str:
    """語彙突合用の正規化（重み括弧の整理・区切り文字空白化・小文字化・空白圧縮）。"""
    s = text.strip()
    # (foo:1.2) / (foo) のような簡易重み構文を剥がす
    weighted = re.match(r"^\((.+):[-+]?\d+(?:\.\d+)?\)$", s)
    if weighted:
        s = weighted.group(1)
    elif s.startswith("(") and s.endswith(")") and len(s) > 2:
        s = s[1:-1]
    s = s.replace("_", " ").replace("-", " ").replace("/", " ").lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    atomic_write_text(path, body)


@dataclass
class TopicPolicy:
    active_labels: set[str]
    ineffective_labels: set[str]
    recheck_labels: set[str]


@dataclass
class AggregatedEvalJob:
    job_id: str
    target_phrase: str
    aggregated_label: str
    scores: list[float] = field(default_factory=list)
    warnings: set[str] = field(default_factory=set)
    seed_count: int = 0

    @property
    def mean_score(self) -> float | None:
        if not self.scores:
            return None
        return sum(self.scores) / len(self.scores)


def load_topics_policy(topics_path: Path) -> dict[str, TopicPolicy]:
    raw = yaml.safe_load(topics_path.read_text(encoding="utf-8")) or {}
    topics_raw = raw.get("topics") or {}
    policies: dict[str, TopicPolicy] = {}

    for topic_name, cfg in topics_raw.items():
        if not isinstance(cfg, dict):
            continue
        active = set(cfg.get("active_labels") or [])
        ineffective = set(cfg.get("ineffective_labels") or [])
        recheck = set(cfg.get("recheck_labels") or [])
        policies[str(topic_name)] = TopicPolicy(
            active_labels=active,
            ineffective_labels=ineffective,
            recheck_labels=recheck,
        )
    return policies


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSONL at {path}:{line_no}: {e}") from e
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object at {path}:{line_no}")
        rows.append(obj)
    return rows


def load_jobs_meta(meta_path: Path | None) -> dict[str, dict[str, Any]]:
    """job_id -> メタ情報（vocab_id / term / topics 等）の対応表を読み込む。"""
    if meta_path is None:
        return {}
    mapping: dict[str, dict[str, Any]] = {}
    for row in load_jsonl(meta_path):
        job_id = row.get("job_id")
        if isinstance(job_id, str) and job_id:
            mapping[job_id] = row
    return mapping


def aggregate_eval_results(rows: list[dict[str, Any]]) -> dict[str, AggregatedEvalJob]:
    """results.jsonl（1行=1 seed）を job_id 単位へ集約する。"""
    grouped: dict[str, AggregatedEvalJob] = {}
    label_votes: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for row in rows:
        job_id = str(row.get("job_id", "")).strip()
        if not job_id:
            continue

        phrase = str(row.get("target_phrase", "")).strip()
        agg_label = row.get("aggregated_label")
        seed_label = row.get("label")
        chosen_label = str(agg_label or seed_label or "ignored")

        if job_id not in grouped:
            grouped[job_id] = AggregatedEvalJob(
                job_id=job_id,
                target_phrase=phrase,
                aggregated_label=chosen_label,
            )
        entry = grouped[job_id]
        if phrase and not entry.target_phrase:
            entry.target_phrase = phrase

        entry.seed_count += 1
        if agg_label:
            entry.aggregated_label = str(agg_label)
        elif seed_label:
            label_votes[job_id][str(seed_label)] += 1

        s_eff = row.get("s_eff")
        if isinstance(s_eff, (int, float)):
            entry.scores.append(float(s_eff))

        warnings = row.get("warnings")
        if isinstance(warnings, list):
            for w in warnings:
                if w:
                    entry.warnings.add(str(w))

    for job_id, entry in grouped.items():
        if job_id in label_votes and not entry.aggregated_label:
            votes = label_votes[job_id]
            entry.aggregated_label = sorted(votes.items(), key=lambda x: (-x[1], x[0]))[0][0]

    return grouped


def build_vocab_index(vocab_rows: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, list[int]]]:
    by_id: dict[str, int] = {}
    by_norm_term: dict[str, list[int]] = defaultdict(list)

    for idx, row in enumerate(vocab_rows):
        vid = row.get("id")
        if isinstance(vid, str) and vid:
            by_id[vid] = idx
        term = row.get("term")
        if isinstance(term, str) and term:
            by_norm_term[normalize_term(term)].append(idx)
        aliases = row.get("aliases")
        if isinstance(aliases, list):
            for alias in aliases:
                if isinstance(alias, str) and alias:
                    by_norm_term[normalize_term(alias)].append(idx)

    return by_id, by_norm_term


def resolve_vocab_indices(
    job: AggregatedEvalJob,
    meta: dict[str, Any] | None,
    by_id: dict[str, int],
    by_norm_term: dict[str, list[int]],
) -> list[int]:
    if meta:
        for key in ("vocab_id", "id"):
            vid = meta.get(key)
            if isinstance(vid, str) and vid in by_id:
                return [by_id[vid]]
        for key in ("term", "target_phrase"):
            t = meta.get(key)
            if isinstance(t, str) and t:
                matches = by_norm_term.get(normalize_term(t), [])
                if matches:
                    return matches

    if job.target_phrase:
        return by_norm_term.get(normalize_term(job.target_phrase), [])
    return []


def decide_status(
    current_status: str,
    topics: list[str],
    aggregated_label: str,
    policies: dict[str, TopicPolicy],
    multi_topic_policy: str,
    allow_deprecated_override: bool,
) -> tuple[str, str, bool]:
    """
    戻り値: (new_status, reason, review_queued)
    """
    if current_status == "deprecated" and not allow_deprecated_override:
        return current_status, "deprecated_protected", False

    if not topics:
        return current_status, "no_topics_configured", True

    missing_topics = [t for t in topics if t not in policies]
    if missing_topics:
        return current_status, f"missing_topic_policy:{','.join(missing_topics)}", True

    topic_policies = [policies[t] for t in topics]
    active_flags = [aggregated_label in p.active_labels for p in topic_policies]
    ineffective_flags = [aggregated_label in p.ineffective_labels for p in topic_policies]

    # 複数トピック間で active と ineffective が衝突する場合は隔離（要確認）
    if any(active_flags) and any(ineffective_flags):
        return current_status, "policy_conflict_active_vs_ineffective", True

    if multi_topic_policy == "all":
        if all(active_flags):
            return "active", "matched_all_topic_active_labels", False
    elif multi_topic_policy == "any":
        if any(active_flags):
            return "active", "matched_any_topic_active_labels", False
    else:
        raise ValueError(f"Unsupported multi_topic_policy: {multi_topic_policy}")

    if all(ineffective_flags):
        return "ineffective", "matched_all_topic_ineffective_labels", False

    if any(active_flags) and not all(active_flags):
        # 例: angle では active だが face_contour では entangled（recheck）
        return current_status, "partial_active_policy_keep_status", True

    return current_status, "recheck_or_keep_status", False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Update vocab.jsonl from cli_eval.py results.jsonl using topics.yml label policies."
    )
    parser.add_argument("--vocab", required=True, type=Path, help="Path to vocab.jsonl")
    parser.add_argument("--eval", required=True, type=Path, help="Path to cli_eval.py results.jsonl")
    parser.add_argument("--topics", default="vocab_ops/topics.yml", type=Path, help="Path to topics.yml")
    parser.add_argument("--jobs-meta", type=Path, default=None, help="Optional jobs_meta.jsonl / jobs.jsonl")
    parser.add_argument("--model", default="illustrious", help="Model key in vocab models dict")
    parser.add_argument("--eval-date", default=date.today().isoformat(), help="Evaluation date (YYYY-MM-DD)")
    parser.add_argument(
        "--multi-topic-policy",
        choices=("all", "any"),
        default="all",
        help="Require active_labels in ALL topics ('all') or ANY topic ('any')",
    )
    parser.add_argument(
        "--allow-deprecated-override",
        action="store_true",
        help="Allow updating status of deprecated entries",
    )
    parser.add_argument("--review-out", type=Path, default=None, help="Optional JSONL for conflict/review items")
    parser.add_argument("--report-out", type=Path, default=None, help="Optional JSON report path")
    parser.add_argument("--dry-run", action="store_true", help="Do not write vocab/review/report files")
    return parser


def main(argv: list[str] | None = None) -> int:
    args_list = sys.argv[1:] if argv is None else argv
    parser = build_parser()

    if not args_list:
        parser.print_help()
        return 0

    args = parser.parse_args(args_list)

    vocab_rows = load_jsonl(args.vocab)
    eval_rows = load_jsonl(args.eval)
    policies = load_topics_policy(args.topics)
    jobs_meta = load_jobs_meta(args.jobs_meta)

    aggregated_jobs = aggregate_eval_results(eval_rows)
    by_id, by_norm_term = build_vocab_index(vocab_rows)

    transitions: list[dict[str, Any]] = []
    review_items: list[dict[str, Any]] = []
    unmatched_jobs: list[dict[str, Any]] = []
    updated_indices: set[int] = set()

    for job_id, job in sorted(aggregated_jobs.items()):
        meta = jobs_meta.get(job_id)
        matched_indices = resolve_vocab_indices(job, meta, by_id, by_norm_term)
        if not matched_indices:
            unmatched_jobs.append(
                {
                    "job_id": job_id,
                    "target_phrase": job.target_phrase,
                    "aggregated_label": job.aggregated_label,
                    "warnings": sorted(job.warnings),
                }
            )
            continue

        for idx in matched_indices:
            entry = vocab_rows[idx]
            old_status = str(entry.get("status", "candidate"))
            topics = [str(t) for t in (entry.get("topics") or [])]

            models_dict = entry.get("models")
            if not isinstance(models_dict, dict):
                models_dict = {}
                entry["models"] = models_dict

            model_record: dict[str, Any] = {
                "state": job.aggregated_label,
                "score": round(job.mean_score, 6) if job.mean_score is not None else None,
                "last_eval": args.eval_date,
                "warnings": sorted(job.warnings),
            }
            models_dict[args.model] = model_record

            new_status, reason, review_queued = decide_status(
                current_status=old_status,
                topics=topics,
                aggregated_label=job.aggregated_label,
                policies=policies,
                multi_topic_policy=args.multi_topic_policy,
                allow_deprecated_override=args.allow_deprecated_override,
            )
            entry["status"] = new_status
            updated_indices.add(idx)

            record = {
                "id": entry.get("id"),
                "term": entry.get("term"),
                "job_id": job_id,
                "topics": topics,
                "aggregated_label": job.aggregated_label,
                "score": model_record["score"],
                "old_status": old_status,
                "new_status": new_status,
                "reason": reason,
                "warnings": sorted(job.warnings),
            }
            transitions.append(record)

            if review_queued or "empty_matched_token_ids" in job.warnings:
                review_items.append(record)

    report = {
        "eval_date": args.eval_date,
        "model": args.model,
        "dry_run": args.dry_run,
        "multi_topic_policy": args.multi_topic_policy,
        "eval_seed_rows": len(eval_rows),
        "aggregated_jobs": len(aggregated_jobs),
        "updated_vocab_entries": len(updated_indices),
        "unmatched_jobs_count": len(unmatched_jobs),
        "review_queued_count": len(review_items),
        "transitions": transitions,
        "unmatched_jobs": unmatched_jobs,
    }

    if not args.dry_run:
        atomic_write_jsonl(args.vocab, vocab_rows)
        if args.review_out is not None:
            atomic_write_jsonl(args.review_out, review_items)
        if args.report_out is not None:
            atomic_write_text(args.report_out, json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    print(
        f"Done (dry_run={args.dry_run}): jobs={len(aggregated_jobs)}, "
        f"updated_entries={len(updated_indices)}, unmatched={len(unmatched_jobs)}, "
        f"review_queued={len(review_items)}"
    )


if __name__ == "__main__":
    raise SystemExit(main())