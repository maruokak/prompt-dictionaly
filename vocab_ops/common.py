from __future__ import annotations

import json
import os
import re
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

VALID_STATUSES = ("candidate", "active", "ineffective", "deprecated")
PROTECTED_STATUSES = frozenset({"ineffective", "deprecated"})

WEIGHT_PAREN_RE = re.compile(r"^\((.+?):[-+]?\d+(?:\.\d+)?\)$")


def strip_weight_syntax(text: str) -> str:
    s = text.strip()
    m = WEIGHT_PAREN_RE.match(s)
    if m:
        return m.group(1).strip()
    return s


def normalize_for_match(text: str) -> str:
    norm = unicodedata.normalize("NFKC", strip_weight_syntax(text)).lower()
    norm = re.sub(r"[-_/]+", " ", norm)
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm


def normalize_quote_text(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text).lower()
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm


def slugify_id(prefix: str, term: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", normalize_for_match(term)).strip("_") or "term"
    return f"{prefix}_{base}"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    atomic_write_text(path, payload)


def load_topics_config(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {
            "version": 1,
            "statuses": list(VALID_STATUSES),
            "topics": {
                "general": {
                    "prefix": "gen",
                    "default_base_prompt": "1girl, solo, upper body",
                    "effective_score_threshold": 0.35,
                    "ineffective_score_threshold": 0.15,
                }
            },
        }
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    try:
        import yaml  # type: ignore[import-not-found]

        return yaml.safe_load(text) or {}
    except ImportError as exc:
        raise RuntimeError("PyYAML is required for .yml topics files (or pass .json).") from exc
