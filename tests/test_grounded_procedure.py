"""Unit tests for src/grounded_procedure.py (AIP procedure + NOOA CorpusView)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import grounding as gr
from grounded_procedure import (
    CorpusView,
    GroundedProcedure,
    ProcedureError,
    ProcedureStep,
    StepAuditRecord,
)


def test_corpus_view_preview_spans_and_read_span_no_head_clipping():
    head = " ".join(f"Background filler sentence {i} about unrelated topics." for i in range(120))
    tail = "BreadBowl-Embed achieves 49x latency speedup over MiniLM."
    raw = head + "\n" + tail
    view = CorpusView({"doc#tail": raw})

    previews = view.preview_spans(
        "What is the latency speedup of BreadBowl-Embed?",
        max_chars_per_source=300,
    )
    assert previews
    assert any("49x latency speedup" in p["text"] for p in previews)
    for p in previews:
        deref = view.read_span(p["source_id"], p["start_char"], p["end_char"])
        assert deref == p["text"]
        assert raw[p["start_char"] : p["end_char"]] == deref


def test_corpus_view_from_items_and_bounds_errors():
    view = CorpusView.from_items(
        [{"key": "arxiv/1#0", "text": "Alpha beta gamma."}]
    )
    assert view.read_span("arxiv/1#0", 6, 10) == "beta"

    with pytest.raises(KeyError):
        view.read_span("missing#0", 0, 1)
    with pytest.raises(ValueError):
        view.read_span("arxiv/1#0", -1, 5)
    with pytest.raises(ValueError):
        view.read_span("arxiv/1#0", 10, 5)
    with pytest.raises(ValueError):
        view.read_span("arxiv/1#0", 0, 999)


def test_grounded_procedure_enforces_order_mandatory_and_audit():
    with pytest.raises(ValueError, match="Duplicate"):
        GroundedProcedure(
            [
                ProcedureStep("dup", "deterministic", lambda s: None),
                ProcedureStep("dup", "deterministic", lambda s: None),
            ]
        )

    proc_blocked = GroundedProcedure(
        [
            ProcedureStep(
                "needs_missing",
                "deterministic",
                lambda s: None,
                required_prior=("retrieve",),
            )
        ]
    )
    with pytest.raises(ProcedureError, match="missing prior steps"):
        proc_blocked.run()
    assert len(proc_blocked.audit_log) == 1
    assert proc_blocked.audit_log[0].status == "failed"

    def fail_fn(_state):
        raise RuntimeError("boom")

    proc_opt = GroundedProcedure(
        [
            ProcedureStep("ok", "deterministic", lambda s: {"summary": "good"}),
            ProcedureStep(
                "optional_fail",
                "llm",
                fail_fn,
                required_prior=("ok",),
                mandatory=False,
            ),
            ProcedureStep(
                "after_ok",
                "deterministic",
                lambda s: {"summary": "done"},
                required_prior=("ok",),
            ),
        ]
    )
    proc_opt.run()
    audit = proc_opt.export_audit()
    assert [r["step_name"] for r in audit] == ["ok", "optional_fail", "after_ok"]
    assert [r["status"] for r in audit] == ["passed", "failed", "passed"]
    assert isinstance(proc_opt.audit_log[0], StepAuditRecord)


def test_default_pipeline_enforces_nli_and_pass_by_reference():
    head = " ".join(f"Irrelevant padding sentence {i}." for i in range(100))
    tail = "Walk recall is 0.48 while plain hybrid recall is 0.67."
    docs = {"doc#1": head + "\n" + tail}

    seen_prompt_chars = []

    def retrieve_fn(_query: str, _state: dict) -> dict[str, str]:
        return docs

    def synthesize_fn(_query: str, state: dict) -> str:
        previews = state["span_previews"]
        seen_prompt_chars.append(sum(len(p["text"]) for p in previews))
        # Verify on-demand dereference works without full doc in prompt
        first = previews[0]
        assert state["read_span"](first["source_id"], first["start_char"], first["end_char"]) == first["text"]
        return (
            "Walk recall is 0.48 while plain hybrid recall is 0.67 [doc#1]. "
            "Walk recall beats plain hybrid [doc#1]. "
            "Uncited claim should be dropped."
        )

    def fake_nli(_premise: str, claim: str) -> dict:
        if "0.48" in claim and "0.67" in claim:
            return {"entailment": 0.93, "contradiction": 0.02, "neutral": 0.05}
        if "beats" in claim:
            return {"entailment": 0.04, "contradiction": 0.91, "neutral": 0.05}
        return {"entailment": 0.1, "contradiction": 0.1, "neutral": 0.8}

    proc = GroundedProcedure.build_default(
        retrieve_fn=retrieve_fn,
        synthesize_fn=synthesize_fn,
        verifier=fake_nli,
        max_chars_per_source=400,
        require_verifier=True,
    )
    out = proc.run({"query": "What is walk recall vs plain hybrid recall?"})

    # Bounded span preview (no prompt bloat from full doc)
    assert seen_prompt_chars[0] <= 400
    assert "0.48" in out["final_answer"]
    assert "beats" not in out["final_answer"]
    assert "Uncited claim" not in out["final_answer"]
    assert out["abstained"] is False
    assert out["provenance"]["report"]["kept_claims"] == 1
    assert out["provenance"]["report"]["dropped_unentailed"] == 1
    assert out["provenance"]["report"]["dropped_uncited"] == 1

    audit = proc.export_audit()
    assert [r["step_name"] for r in audit] == [
        "retrieve",
        "prune_spans",
        "synthesize",
        "nli_verify",
        "filter_grounded",
    ]
    assert all(r["status"] == "passed" for r in audit)


def test_default_pipeline_fails_closed_without_verifier_or_on_abstention():
    proc_no_verifier = GroundedProcedure.build_default(
        retrieve_fn=lambda _q, _s: {"doc#1": "Fact A."},
        synthesize_fn=lambda _q, _s: "Fact A [doc#1].",
        verifier=None,
        require_verifier=True,
    )
    with pytest.raises(ProcedureError, match="nli_verify"):
        proc_no_verifier.run({"query": "Fact A?"})
    assert [r["step_name"] for r in proc_no_verifier.export_audit()] == [
        "retrieve",
        "prune_spans",
        "synthesize",
        "nli_verify",
    ]
    assert proc_no_verifier.audit_log[-1].status == "failed"

    proc_abstain = GroundedProcedure.build_default(
        retrieve_fn=lambda _q, _s: {"doc#1": "Fact A."},
        synthesize_fn=lambda _q, _s: "Unsupported claim [doc#1].",
        verifier=lambda _p, _c: {"entailment": 0.05, "contradiction": 0.1, "neutral": 0.85},
    )
    out = proc_abstain.run({"query": "Fact A?"})
    assert out["final_answer"] == gr.DEFAULT_ABSTENTION
    assert out["abstained"] is True
