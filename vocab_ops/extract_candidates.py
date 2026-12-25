from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from common import (
    atomic_write_text,
    normalize_for_match,
    normalize_quote_text,
    strip_weight_syntax,
)

QUALITY_BLOCKLIST = frozenset(
    {"masterpiece", "best quality", "amazing quality", "absurdres", "newest", "lowres", "worst quality"}
)

CANDIDATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["candidates"],
    "properties": {
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["term", "topics", "evidence_quote", "confidence"],
                "properties": {
                    "term": {"type": "string", "minLength": 1, "maxLength": 120},
                    "topics": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    "evidence_quote": {"type": "string", "minLength": 1, "maxLength": 200},
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                },
            },
        }
    },
}

SYSTEM_PROMPT = (
    "You are a strict span-extraction assistant. Extract concise prompt expressions "
    "introduced or exemplified in the input chunk. "
    "Exclude: (1) quality tags (e.g. masterpiece, best quality, absurdres), "
    "(2) art style, lighting, shading, camera, or clothing/outfit terms "
    "(e.g. anime-style soft shading), "
    "(3) UI labels, headings, explanatory sentences, or instructions to the model "
    "(e.g. '詳細プロンプト', 'これをタグ形式のプロンプトに変換して'). "
    "Do not paraphrase, translate, or invent tags. "
    "Set 'term' to the cleanest minimal span without surrounding quotes or trailing particles; "
    "if a bilingual pair like 'A（B）' or 'A｜B' appears, keep the primary expression consistently. "
    "Set 'evidence_quote' to the exact verbatim substring from the chunk supporting 'term'. "
    "If no prompt expressions exist, return {\"candidates\": []}."
)




@dataclass
class ProgressTracker:
    total: int
    interval_sec: float = 0.5
    done: int = 0
    cache_hits: int = 0
    llm_calls: int = 0
    accepted: int = 0
    rejected: int = 0
    start_ts: float = field(default_factory=time.monotonic)
    last_print_ts: float = 0.0
    ema_llm_sec: float | None = None
    is_tty: bool = field(default_factory=lambda: sys.stderr.isatty())

    def record(
        self,
        *,
        from_cache: bool,
        elapsed_sec: float,
        accepted_delta: int,
        rejected_delta: int,
        chunk_id: str,
        force: bool = False,
    ) -> None:
        self.done += 1
        self.accepted += accepted_delta
        self.rejected += rejected_delta

        if from_cache:
            self.cache_hits += 1
        else:
            self.llm_calls += 1
            alpha = 0.3
            self.ema_llm_sec = (
                elapsed_sec
                if self.ema_llm_sec is None
                else (alpha * elapsed_sec + (1 - alpha) * self.ema_llm_sec)
            )

        now = time.monotonic()
        if not force and (now - self.last_print_ts) < self.interval_sec and self.done < self.total:
            return
        self.last_print_ts = now

        src = "CACHE" if from_cache else "OLLAMA"
        eta_str = self._format_eta()
        elapsed_str = self._format_duration(now - self.start_ts)
        pct = (self.done / self.total * 100.0) if self.total else 100.0

        msg = (
            f"[{pct:5.1f}%] {self.done}/{self.total} "
            f"({src} {elapsed_sec:.1f}s | acc={self.accepted} rej={self.rejected} "
            f"cache={self.cache_hits} | elapsed={elapsed_str} eta={eta_str}) "
            f"chunk={chunk_id}"
        )

        if self.is_tty:
            sys.stderr.write(f"\r\x1b[2K{msg}")
            sys.stderr.flush()
        else:
            sys.stderr.write(msg + "\n")
            sys.stderr.flush()

    def finish(self) -> None:
        if self.is_tty:
            sys.stderr.write("\n")
            sys.stderr.flush()

    def _format_eta(self) -> str:
        rem = self.total - self.done
        if rem <= 0:
            return "0s"
        if self.ema_llm_sec is None:
            return "計算中"
        cache_rate = self.cache_hits / max(self.done, 1)
        expected_llm_rem = rem * (1.0 - cache_rate)
        return self._format_duration(expected_llm_rem * self.ema_llm_sec)

    @staticmethod
    def _format_duration(sec: float) -> str:
        s = max(0, int(sec))
        h, rem = divmod(s, 3600)
        m, ss = divmod(rem, 60)
        if h > 0:
            return f"{h}h{m:02d}m"
        if m > 0:
            return f"{m}m{ss:02d}s"
        return f"{ss}s"


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def process_chunks(
    chunks: list[dict[str, Any]],
    call_ollama_fn: Callable[[dict[str, Any]], dict[str, Any]],
    verify_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[list[dict[str, Any]], list[dict[str, Any]]]],
    cache_dir: Path,
    *,
    use_cache: bool = True,
    on_chunk_done: Callable[[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]], None] | None = None,
    quiet: bool = False,
    progress_interval: float = 0.5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    accepted_all: list[dict[str, Any]] = []
    rejected_all: list[dict[str, Any]] = []
    interrupted = False

    tracker = ProgressTracker(total=len(chunks), interval_sec=progress_interval)
    if not quiet and len(chunks) > 0:
        sys.stderr.write(f"Ollama extraction start: {len(chunks)} chunks\n")
        sys.stderr.flush()

    try:
        for idx, chunk in enumerate(chunks, start=1):
            chunk_id = str(chunk.get("id", f"chunk_{idx:04d}"))
            cache_key = str(chunk["cache_key"])
            cache_path = cache_dir / f"{cache_key}.json"

            t0 = time.monotonic()
            from_cache = False

            if use_cache and cache_path.exists():
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if "verified_candidates" in cached and "rejected_candidates" in cached:
                    verified = list(cached.get("verified_candidates", []))
                    rejected = list(cached.get("rejected_candidates", []))
                else:
                    raw_candidates = cached.get("raw_candidates", [])
                    verified, rejected = verify_fn({"candidates": raw_candidates}, chunk)
                from_cache = True
            else:
                raw_response = call_ollama_fn(chunk)
                verified, rejected = verify_fn(raw_response, chunk)
                cache_obj = {
                    "request_meta": {
                        "provider": chunk.get("provider", "ollama"),
                        "model": chunk.get("model", ""),
                        "prompt_version": chunk.get("prompt_version", "v1"),
                        "allowed_topics": chunk.get("allowed_topics", []),
                        "cache_key": cache_key,
                    },
                    "raw_response": raw_response,
                    "verified_candidates": verified,
                    "rejected_candidates": rejected,
                    "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                }
                atomic_write_text(cache_path, json.dumps(cache_obj, ensure_ascii=False, indent=2))

            elapsed = time.monotonic() - t0
            accepted_all.extend(verified)
            rejected_all.extend(rejected)

            if on_chunk_done is not None:
                on_chunk_done(chunk, verified, rejected)

            if not quiet:
                tracker.record(
                    from_cache=from_cache,
                    elapsed_sec=elapsed,
                    accepted_delta=len(verified),
                    rejected_delta=len(rejected),
                    chunk_id=chunk_id,
                    force=(not from_cache),
                )
    except KeyboardInterrupt:
        interrupted = True
        if not quiet:
            sys.stderr.write("\nInterrupted by user (Ctrl+C). Saved progress up to current chunk.\n")
            sys.stderr.flush()
    finally:
        if not quiet:
            tracker.finish()

    return accepted_all, rejected_all, interrupted


def chunk_text(text: str, min_chars: int = 500, max_chars: int = 1500) -> list[str]:
    cleaned = re.sub(r"<[^>]+>", " ", text)
    cleaned = re.sub(r"[ \t]+", " ", cleaned).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    n = len(cleaned)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            split_at = cleaned.rfind("\n", start + min_chars, end)
            if split_at == -1:
                split_at = cleaned.rfind(". ", start + min_chars, end)
            if split_at != -1:
                end = split_at + 1
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end
    return chunks


def make_cache_key(
    provider: str,
    model: str,
    prompt_version: str,
    allowed_topics: list[str],
    chunk: str,
) -> str:
    topics_sorted = ",".join(sorted(allowed_topics))
    material = f"{provider}|{model}|{prompt_version}|{topics_sorted}|{chunk}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _ns_to_sec(ns: Any) -> float:
    try:
        return max(0.0, float(ns) / 1e9)
    except (TypeError, ValueError):
        return 0.0


def _log_ollama_timings(raw: dict[str, Any], *, model: str, source_section: str) -> None:
    load_s = _ns_to_sec(raw.get("load_duration"))
    prompt_s = _ns_to_sec(raw.get("prompt_eval_duration"))
    eval_s = _ns_to_sec(raw.get("eval_duration"))
    eval_count = raw.get("eval_count", 0)
    prompt_count = raw.get("prompt_eval_count", 0)

    try:
        eval_n = int(eval_count)
    except (TypeError, ValueError):
        eval_n = 0

    tps = (eval_n / eval_s) if eval_s > 0 else 0.0
    sys.stderr.write(
        f"\n[ollama-timing] model={model} section={source_section} "
        f"load={load_s:.2f}s prompt={prompt_s:.2f}s({prompt_count}tok) "
        f"eval={eval_s:.2f}s({eval_n}tok, {tps:.1f}tok/s)\n"
    )
    sys.stderr.flush()


def call_ollama_structured(
    ollama_url: str,
    model: str,
    chunk: str,
    allowed_topics: list[str],
    source_section: str,
    timeout: float = 60.0,
    *,
    log_timings: bool = False,
) -> dict[str, Any]:
    user_payload = json.dumps(
        {
            "allowed_topics": allowed_topics,
            "source_section": source_section,
            "text": chunk,
        },
        ensure_ascii=False,
    )
    body = {
        "model": model,
        "stream": False,
        "format": CANDIDATE_SCHEMA,
        "options": {"temperature": 0.0},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_payload},
        ],
    }
    req = urllib.request.Request(
        url=ollama_url.rstrip("/") + "/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Ollama API request failed: {exc}") from exc

    if log_timings:
        _log_ollama_timings(raw, model=model, source_section=source_section)

    message = raw.get("message", {})
    content = message.get("content", "{}")
    if isinstance(content, dict):
        return content
    return json.loads(content)


def verify_candidates(
    raw_candidates: list[dict[str, Any]],
    chunk: str,
    allowed_topics: set[str],
    min_confidence: float,
    source_url: str,
    source_section: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    chunk_norm = normalize_quote_text(chunk)
    verified: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for item in raw_candidates:
        term_raw = str(item.get("term", "")).strip()
        quote = str(item.get("evidence_quote", "")).strip()
        topics = [str(t).strip() for t in (item.get("topics") or []) if str(t).strip()]
        conf_raw = item.get("confidence", 0.0)
        try:
            confidence = float(conf_raw)
        except (TypeError, ValueError):
            confidence = 0.0

        reasons: list[str] = []
        if not term_raw or len(term_raw) > 120:
            reasons.append("invalid_term")
        if not topics or not set(topics).issubset(allowed_topics):
            reasons.append("invalid_topics")
        if not quote or len(quote) > 200:
            reasons.append("invalid_quote")

        quote_norm = normalize_quote_text(quote)
        if quote_norm and quote_norm not in chunk_norm:
            reasons.append("quote_not_in_chunk")

        plain_term = strip_weight_syntax(term_raw)
        term_norm = normalize_for_match(plain_term)
        if not term_norm or term_norm in QUALITY_BLOCKLIST:
            reasons.append("blocked_or_empty_term")
        elif quote_norm and term_norm not in normalize_for_match(quote):
            reasons.append("term_not_in_quote")

        if confidence < min_confidence:
            reasons.append("low_confidence")

        record = {
            "term": plain_term,
            "topics": sorted(set(topics)),
            "evidence_quote": quote,
            "confidence": confidence,
            "source_url": source_url,
            "source_section": source_section,
        }
        if reasons:
            record["reasons"] = reasons
            rejected.append(record)
        else:
            verified.append(record)

    return verified, rejected


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract candidate terms with Ollama + cache")
    parser.add_argument("--input-text", type=Path, required=True)
    parser.add_argument("--source-url", default="")
    parser.add_argument("--source-section", default="body")
    parser.add_argument("--allowed-topics", default="face_contour,angle")
    parser.add_argument("--llm-provider", choices=("none", "ollama"), default="ollama")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--ollama-model", default="qwen2.5:7b")
    parser.add_argument("--prompt-version", default="v1")
    parser.add_argument("--cache-dir", type=Path, default=Path("vocab_ops/cache/ollama"))
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--min-confidence", type=float, default=0.5)
    parser.add_argument("--out-candidates", type=Path, default=Path("vocab_ops/candidates.jsonl"))
    parser.add_argument("--out-rejected", type=Path, default=Path("vocab_ops/rejected_llm.jsonl"))
    parser.add_argument("--progress-interval", type=float, default=0.5)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--log-timings", action="store_true")
    args = parser.parse_args()

    allowed = [t.strip() for t in args.allowed_topics.split(",") if t.strip()]
    allowed_set = set(allowed)
    text = args.input_text.read_text(encoding="utf-8")
    raw_chunks = chunk_text(text)

    chunks: list[dict[str, Any]] = []
    for idx, c_text in enumerate(raw_chunks):
        section = f"{args.source_section}#{idx}"
        key = make_cache_key(
            provider=args.llm_provider,
            model=args.ollama_model,
            prompt_version=args.prompt_version,
            allowed_topics=allowed,
            chunk=c_text,
        )
        chunks.append(
            {
                "id": f"chunk_{idx:04d}",
                "section": section,
                "text": c_text,
                "provider": args.llm_provider,
                "model": args.ollama_model,
                "prompt_version": args.prompt_version,
                "allowed_topics": allowed,
                "cache_key": key,
            }
        )

    def call_ollama_fn(chunk: dict[str, Any]) -> dict[str, Any]:
        if args.llm_provider == "none":
            return {"candidates": []}
        return call_ollama_structured(
            ollama_url=args.ollama_url,
            model=args.ollama_model,
            chunk=chunk["text"],
            allowed_topics=chunk["allowed_topics"],
            source_section=chunk["section"],
            log_timings=args.log_timings,
        )

    def verify_fn(
        raw_response: dict[str, Any],
        chunk: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        raw_candidates = raw_response.get("candidates", [])
        return verify_candidates(
            raw_candidates=raw_candidates,
            chunk=chunk["text"],
            allowed_topics=allowed_set,
            min_confidence=args.min_confidence,
            source_url=args.source_url,
            source_section=chunk["section"],
        )

    def on_chunk_done(
        _chunk: dict[str, Any],
        verified: list[dict[str, Any]],
        rejected: list[dict[str, Any]],
    ) -> None:
        append_jsonl(args.out_candidates, verified)
        append_jsonl(args.out_rejected, rejected)

    accepted_all, rejected_all, interrupted = process_chunks(
        chunks=chunks,
        call_ollama_fn=call_ollama_fn,
        verify_fn=verify_fn,
        cache_dir=args.cache_dir,
        use_cache=not args.no_cache,
        on_chunk_done=on_chunk_done,
        quiet=args.quiet,
        progress_interval=args.progress_interval,
    )

    print(
        f"verified={len(accepted_all)} rejected={len(rejected_all)} interrupted={interrupted}"
    )


if __name__ == "__main__":
    main()
