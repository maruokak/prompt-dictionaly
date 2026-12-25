from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

STATUS_LABELS: dict[str, str] = {
    "candidate": "🟡 候補 (candidate)",
    "active": "🟢 有効 (active)",
    "ineffective": "⚪ 無効・低反応 (ineffective)",
    "deprecated": "🔴 非推奨 (deprecated)",
}


def escape_md(text: str) -> str:
    """Markdown表のセル崩れを防ぐエスケープ"""
    return text.replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").strip()


def format_status(status: str) -> str:
    return STATUS_LABELS.get(status, f"❔ {status}")


def slugify_anchor(heading: str) -> str:
    """GitHub風のセクション見出しアンカーを生成"""
    slug = heading.strip().lower()
    slug = re.sub(r"[^\w\s-]", "", slug)
    slug = re.sub(r"\s+", "-", slug)
    slug = re.sub(r"-+", "-", slug)
    return slug.strip("-")


def load_vocab(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                records.append(json.loads(raw))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} のJSON解析に失敗しました: {exc}") from exc
    return records


def load_topic_labels(path: Path | None) -> dict[str, dict]:
    if path is None or not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    topics = data.get("topics") or {}
    return {str(k): (v or {}) for k, v in topics.items()}


def get_topic_label(topic: str, labels_cfg: dict[str, dict]) -> str:
    entry = labels_cfg.get(topic, {})
    label = str(entry.get("label") or "").strip()
    return label if label else topic


def build_markdown(
    records: list[dict],
    labels_cfg: dict[str, dict] | None = None,
    uncategorized_label: str = "(未分類)",
) -> tuple[str, int]:
    labels_cfg = labels_cfg or {}
    grouped: dict[str, list[dict]] = defaultdict(list)

    for rec in records:
        topics = rec.get("topics") or [uncategorized_label]
        for topic in topics:
            grouped[str(topic)].append(rec)

    def topic_sort_key(topic: str) -> tuple[int, str, str]:
        entry = labels_cfg.get(topic, {})
        order_raw = entry.get("order")
        order = int(order_raw) if isinstance(order_raw, int) else 10**9
        label = get_topic_label(topic, labels_cfg)
        return (order, label, topic)

    sorted_topics = sorted(grouped.keys(), key=topic_sort_key)

    lines: list[str] = [
        "# 語彙辞書一覧（topics別）",
        "",
        "## Topics 一覧",
        "",
    ]

    heading_map: dict[str, tuple[str, str]] = {}
    for topic in sorted_topics:
        count = len(grouped[topic])
        label = get_topic_label(topic, labels_cfg)
        heading_text = f"{label} ({count})"
        entry = labels_cfg.get(topic, {})
        custom_anchor = str(entry.get("anchor") or "").strip()
        anchor = custom_anchor if custom_anchor else slugify_anchor(heading_text)
        heading_map[topic] = (heading_text, anchor)
        lines.append(f"- [{escape_md(label)}](#{anchor}) ({count})")

    lines.append("")

    missing_desc_count = 0

    for topic in sorted_topics:
        items = sorted(
            grouped[topic],
            key=lambda r: (str(r.get("status", "")), str(r.get("term", "")), str(r.get("id", ""))),
        )
        heading_text, anchor = heading_map[topic]
        lines.append(f'<a id="{escape_md(anchor)}"></a>')
        lines.append(f"## {escape_md(heading_text)}")
        lines.append("")
        lines.append("| Term | Description | Status | Aliases | Notes |")
        lines.append("| --- | --- | --- | --- | --- |")

        for rec in items:
            term = escape_md(str(rec.get("term", "")))
            desc_raw = str(rec.get("description", "") or "")
            if not desc_raw.strip():
                missing_desc_count += 1
                description = "-"
            else:
                description = escape_md(desc_raw)
            status = escape_md(format_status(str(rec.get("status", ""))))
            aliases_raw = rec.get("aliases") or []
            aliases = escape_md(", ".join(str(a) for a in aliases_raw)) if aliases_raw else "-"
            notes_raw = str(rec.get("notes", "") or "")
            notes = escape_md(notes_raw) if notes_raw else "-"
            lines.append(f"| {term} | {description} | {status} | {aliases} | {notes} |")

        lines.append("")

    return "\n".join(lines).rstrip() + "\n", missing_desc_count


def main() -> None:
    parser = argparse.ArgumentParser(description="vocab.jsonl から topics別 Markdown 表を生成します。")
    parser.add_argument("--input", type=Path, default=Path("vocab.jsonl"), help="入力 vocab.jsonl のパス")
    parser.add_argument("--topic-labels", type=Path, default=Path("topic_labels.yml"), help="トピック和訳YAMLのパス")
    parser.add_argument("--output", type=Path, default=Path("vocab.md"), help="出力 Markdown のパス")
    args = parser.parse_args()

    records = load_vocab(args.input)
    labels_cfg = load_topic_labels(args.topic_labels)
    markdown, missing_desc_count = build_markdown(records, labels_cfg=labels_cfg)
    args.output.write_text(markdown, encoding="utf-8")
    print(f"生成完了: {args.output} ({len(records)} 件)")
    if missing_desc_count:
        print(f"警告: description 未設定のエントリが {missing_desc_count} 件あります。", file=sys.stderr)


if __name__ == "__main__":
    main()
