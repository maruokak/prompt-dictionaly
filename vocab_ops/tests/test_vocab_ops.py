from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from build_jobs import build_jobs  # noqa: E402
from extract_candidates import make_cache_key, verify_candidates  # noqa: E402
from merge_vocab import merge_entries  # noqa: E402
from update_vocab_from_eval import update_vocab_from_eval  # noqa: E402


class TestVocabOps(unittest.TestCase):
    def test_evidence_quote_verification(self) -> None:
        chunk = "Use (high cheekbones:1.2) for subtle contour, avoid best quality."
        raw = [
            {
                "term": "(high cheekbones:1.2)",
                "topics": ["face_contour"],
                "evidence_quote": "(high cheekbones:1.2) for subtle contour",
                "confidence": 0.9,
            },
            {
                "term": "sharp jaw",
                "topics": ["face_contour"],
                "evidence_quote": "not in chunk at all",
                "confidence": 0.9,
            },
            {
                "term": "jawline",
                "topics": ["face_contour"],
                "evidence_quote": "for subtle contour",
                "confidence": 0.9,
            },
        ]
        ok, rejected = verify_candidates(
            raw_candidates=raw,
            chunk=chunk,
            allowed_topics={"face_contour"},
            min_confidence=0.5,
            source_url="https://example.com",
            source_section="body#0",
        )
        self.assertEqual([r["term"] for r in ok], ["high cheekbones"])
        reasons_map = {r["term"]: r["reasons"] for r in rejected}
        self.assertIn("quote_not_in_chunk", reasons_map["sharp jaw"])
        self.assertIn("term_not_in_quote", reasons_map["jawline"])

    def test_cache_key_and_hit_behavior(self) -> None:
        k1 = make_cache_key("ollama", "qwen2.5:7b", "v1", ["angle", "face_contour"], "abc")
        k2 = make_cache_key("ollama", "qwen2.5:7b", "v1", ["face_contour", "angle"], "abc")
        self.assertEqual(k1, k2)

        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / f"{k1}.json"
            cache_file.write_text(
                json.dumps(
                    {
                        "verified_candidates": [{"term": "cached term", "topics": ["face_contour"]}],
                        "rejected_candidates": [],
                    }
                ),
                encoding="utf-8",
            )
            with patch("extract_candidates.call_ollama_structured") as mock_call:
                loaded = json.loads(cache_file.read_text(encoding="utf-8"))
                self.assertEqual(loaded["verified_candidates"][0]["term"], "cached term")
                mock_call.assert_not_called()

    def test_merge_protects_status_and_queues_review(self) -> None:
        vocab = [
            {
                "id": "fc_egg_shaped_face",
                "term": "egg-shaped face",
                "topics": ["face_contour"],
                "status": "ineffective",
                "aliases": [],
                "models": {},
                "source": {"url": "", "added_at": "2026-12-18"},
                "notes": "",
            },
            {
                "id": "fc_sharp_jawline",
                "term": "sharp jawline",
                "topics": ["face_contour"],
                "status": "active",
                "aliases": [],
                "models": {},
                "source": {"url": "", "added_at": "2026-12-18"},
                "notes": "",
            },
        ]
        candidates = [
            {"term": "egg-shaped face", "topics": ["face_contour", "angle"]},
            {"term": "sharp jawlines", "topics": ["face_contour"]},
            {"term": "high cheekbones", "topics": ["face_contour"]},
        ]
        merged, reviews, report = merge_entries(
            vocab=vocab,
            candidates=candidates,
            topics_cfg={"topics": {"face_contour": {"prefix": "fc"}}},
            review_threshold=0.80,
        )
        self.assertEqual(report["skipped_ineffective"], 1)
        self.assertEqual(report["review_queued"], 1)
        self.assertEqual(report["added"], 1)
        by_id = {e["id"]: e for e in merged}
        self.assertEqual(by_id["fc_egg_shaped_face"]["status"], "ineffective")
        self.assertEqual(reviews[0]["similar_vocab_id"], "fc_sharp_jawline")

    def test_build_jobs_dedup_and_schema(self) -> None:
        vocab = [
            {"id": "fc_a", "term": "high cheekbones", "topics": ["face_contour"], "status": "active"},
            {"id": "fc_b", "term": "High_Cheekbones", "topics": ["face_contour"], "status": "candidate"},
            {"id": "fc_c", "term": "bad tag", "topics": ["face_contour"], "status": "ineffective"},
        ]
        topics_cfg = {"topics": {"face_contour": {"prefix": "fc", "default_base_prompt": "1girl, upper body"}}}
        jobs, _, stats = build_jobs(vocab, topics_cfg, "face_contour", ["active", "candidate"], "illustrious")
        self.assertEqual(stats["emitted"], 1)
        expected_keys = {"job_id", "prompt_with", "prompt_without", "target_phrase", "token_type"}
        self.assertEqual(set(jobs[0].keys()), expected_keys)
        self.assertEqual(jobs[0]["target_phrase"], "high cheekbones")

    def test_update_vocab_threshold_transitions(self) -> None:
        vocab = [
            {"id": "fc_high", "term": "high cheekbones", "topics": ["face_contour"], "status": "candidate", "models": {}},
            {"id": "fc_low", "term": "weak tag", "topics": ["face_contour"], "status": "active", "models": {}},
            {"id": "fc_mid", "term": "mid tag", "topics": ["face_contour"], "status": "candidate", "models": {}},
        ]
        topics_cfg = {
            "topics": {
                "face_contour": {
                    "prefix": "fc",
                    "effective_score_threshold": 0.35,
                    "ineffective_score_threshold": 0.15,
                }
            }
        }
        eval_rows = [
            {"job_id": "fc_high__face_contour", "target_phrase": "high cheekbones", "s_eff": 0.62, "aggregated_label": "effective"},
            {"job_id": "fc_low__face_contour", "target_phrase": "weak tag", "s_eff": 0.05, "aggregated_label": "ignored"},
            {"job_id": "fc_mid__face_contour", "target_phrase": "mid tag", "s_eff": 0.25, "aggregated_label": "misaligned"},
        ]
        updated, transitions = update_vocab_from_eval(vocab, eval_rows, topics_cfg, model_key="illustrious", eval_date="2026-12-24")
        by_id = {e["id"]: e for e in updated}
        self.assertEqual(by_id["fc_high"]["status"], "active")
        self.assertEqual(by_id["fc_high"]["models"]["illustrious"]["state"], "effective")
        self.assertEqual(by_id["fc_low"]["status"], "ineffective")
        self.assertEqual(by_id["fc_mid"]["status"], "candidate")
        self.assertEqual(by_id["fc_mid"]["models"]["illustrious"]["state"], "ambiguous")
        self.assertEqual(len(transitions), 3)


if __name__ == "__main__":
    unittest.main()
