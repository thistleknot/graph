"""Unit tests for T2/T3 in src/interpret.py (decoupled NLI verification & span offsets)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import interpret


def test_excerpt_spans_preserve_raw_offsets():
    body = "Intro filler. " * 200 + "Specific answer: token pruning keeps 92% accuracy."
    spans = interpret.excerpt_spans(body, "token pruning accuracy", n_chars=250, source_id=42)
    assert spans
    for sp in spans:
        assert body[sp.start_char : sp.end_char] == sp.text
    assert any("92% accuracy" in sp.text for sp in spans)


def test_verify_reason_claims_downgrades_unentailed_premises_and_drops_uncited_sentences():
    body_by_ord = {
        10: "Model A achieved 0.67 recall on Stage B.",
        11: "Model B achieved 0.48 recall on Stage B.",
    }
    out = {
        "ok": True,
        "premises": [
            {"text": "Model A achieved 0.67 recall.", "ids": [10], "verdict": "supports", "why": "ok"},
            {"text": "Model B beat Model A.", "ids": [11], "verdict": "supports", "why": "self-judged"},
        ],
        "supported_ids": [10, 11],
        "answer": (
            "Model A achieved 0.67 recall #10. "
            "Uncited claim that should drop. "
            "Model B beat Model A #11."
        ),
        "cited": [10, 11],
        "self_contradicting": [],
    }

    def fake_nli(premise: str, claim: str) -> dict:
        if "0.67" in claim and "0.67" in premise:
            return {"entailment": 0.95, "contradiction": 0.01, "neutral": 0.04}
        return {"entailment": 0.05, "contradiction": 0.85, "neutral": 0.10}

    verified = interpret.verify_reason_claims(out, body_by_ord, verifier=fake_nli)
    assert verified["premises"][0]["verdict"] == "supports"
    assert verified["premises"][1]["verdict"] == "contradicts"
    assert verified["supported_ids"] == [10]
    assert verified["answer"] == "Model A achieved 0.67 recall #10."
    assert verified["cited"] == [10]
    assert verified["grounding_report"]["kept_claims"] == 1
    assert verified["grounding_report"]["dropped_uncited"] == 1
    assert verified["grounding_report"]["dropped_foreign"] == 1


def test_verify_reason_claims_fails_closed_on_verifier_error():
    body_by_ord = {10: "Some raw text."}
    out = {
        "ok": True,
        "premises": [{"text": "Claim", "ids": [10], "verdict": "supports", "why": "ok"}],
        "supported_ids": [10],
        "answer": "Claim #10.",
        "cited": [10],
        "self_contradicting": [],
    }

    def broken_nli(premise: str, claim: str) -> dict:
        raise TimeoutError("NLI timeout")

    verified = interpret.verify_reason_claims(out, body_by_ord, verifier=broken_nli)
    assert verified["premises"][0]["verdict"] == "insufficient"
    assert "verifier error" in verified["premises"][0]["why"]
    assert verified["supported_ids"] == []
    assert verified["answer"] == ""
