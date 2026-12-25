from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any

from common import atomic_write_jsonl, atomic_write_text, load_topics_config, normalize_for_match, read_jsonl


def adapt_eval_records(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """cli_eval.py の results.jsonl を job_id/phrase 単位の集計へ変換する。"""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        key = str(row.get("job_id") or normalize_for_match(str(row.get("target_phrase", ""))))
        if key:
            grouped.setdefault(key, []).append(row)

    adapted: dict[str, dict[str, Any]] = {}
    for key, items in grouped.items():
        scores = [float(r["s_eff"]) for r in items if r.get("s_eff") is not None]
        mean_score = sum(scores) / len(scores) if scores else 0.0
        last = items[-1]
        adapted[key] = {
            "job_id": str(last.get("job_id", "")),
            "target_phrase": str(last.get("target_phrase", "")),
            "score": mean_score,
            "label": str(last.get("aggregated_label") or last.get("label") or ""),
        }
    return adapted


def _find_entry_for_eval(
    vocab: list[dict[str, Any]],
    job_id: str,
    target_phrase: str,
    topics_cfg: dict[str, Any],
) -> dict[str, Any] | None:
    by_id = {str(e.get("id", "")): e for e in vocab}
    if "__" in job_id:
        prefix_id = job_id.split("__", 1)[0]
        if prefix_id in by_id:
            return by_id[prefix_id]

    topics_meta = topics_cfg.get("topics") or {}
    for cfg in topics_meta.values():
        prefix = str(cfg.get("prefix", ""))
        if prefix and job_id.startswith(f"{prefix}_") and job_id in by_id:
            return by_id[job_id]

    norm_phrase = normalize_for_match(target_phrase)
    for e in vocab:
        if normalize_for_match(str(e.get("term", ""))) == norm_phrase:
            return e
    return None


def update_vocab_from_eval(
    vocab: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    topics_cfg: dict[str, Any],
    model_key: str = "illustrious",
    eval_date: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    today = eval_date or dt.date.today().isoformat()
    adapted = adapt_eval_records(eval_rows)
    topics_meta = topics_cfg.get("topics") or {}
    transitions: list[dict[str, Any]] = []

    for rec in adapted.values():
        entry = _find_entry_for_eval(vocab, rec["job_id"], rec["target_phrase"], topics_cfg)
        if entry is None:
            continue

        entry_topics = entry.get("topics") or []
        primary_topic = str(entry_topics[0]) if entry_topics else ""
        t_cfg = topics_meta.get(primary_topic, {})
        eff_th = float(t_cfg.get("effective_score_threshold", 0.35))
        ineff_th = float(t_cfg.get("ineffective_score_threshold", 0.15))

        score = float(rec["score"])
        if score >= eff_th:
            state = "effective"
            next_status = "active" if entry.get("status") != "deprecated" else "deprecated"
        elif score < ineff_th:
            state = "ineffective"
            next_status = "ineffective"
        else:
            state = "ambiguous"
            next_status = str(entry.get("status", "candidate"))

        old_status = str(entry.get("status", "candidate"))
        models = entry.setdefault("models", {})
        models[model_key] = {
            "state": state,
            "last_eval": today,
            "score": round(score, 4),
        }
        entry["status"] = next_status

        transitions.append(
            {
                "id": entry.get("id"),
                "term": entry.get("term"),
                "score": round(score, 4),
                "state": state,
                "old_status": old_status,
                "new_status": next_status,
            }
        )

    return vocab, transitions


def main() -> None:
    parser = argparse.ArgumentParser(description="Update vocab.jsonl from cli_eval.py output")
    parser.add_argument("--vocab", type=Path, default=Path("vocab_ops/vocab.jsonl"))
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--topics", type=Path, default=Path("vocab_ops/topics.yml"))
    parser.add_argument("--model", default="illustrious")
    parser.add_argument("--report-out", type=Path, default=Path("vocab_ops/eval_update_report.json"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    vocab = read_jsonl(args.vocab)
    eval_rows = read_jsonl(args.eval)
    topics_cfg = load_topics_config(args.topics)

    updated, transitions = update_vocab_from_eval(
        vocab=vocab,
        eval_rows=eval_rows,
        topics_cfg=topics_cfg,
        model_key=args.model,
    )

    if not args.dry_run:
        atomic_write_jsonl(args.vocab, updated)
        atomic_write_text(args.report_out, json.dumps(transitions, ensure_ascii=False, indent=2) + "\n")

    print(f"updated_entries={len(transitions)}")


if __name__ == "__main__":
    main()
