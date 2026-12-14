"""Unit tests for src/grounding.py (T1/T2/T3 shared span & NLI verifier contract)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import grounding as gr


def test_split_sentences_preserves_exact_offsets_unicode_and_repeats():
    raw = (
        "Alpha café is first.\n"
        "Alpha café is first.\n\n"
        "Tail sentence with naïve metric 42.5% appears here!"
    )
    spans = gr.split_sentences_with_offsets(raw, source_id="doc#1")
    assert len(spans) == 3
    for sp in spans:
        assert raw[sp.start_char : sp.end_char] == sp.text
    assert spans[0].start_char != spans[1].start_char
    assert spans[2].text.endswith("42.5% appears here!")


def test_select_relevant_spans_recovers_long_tail_answer_with_exact_offsets():
    head = " ".join(f"Background filler sentence {i} about unrelated topics." for i in range(120))
    tail = "The exact latency improvement of BreadBowl-Embed is 49x over MiniLM."
    raw = head + "\n" + tail
    assert len(raw) > 3000
    spans = gr.select_relevant_spans(
        "What is the latency improvement of BreadBowl-Embed?",
        raw,
        source_id="arxiv/2601_00001#4",
        max_chars=400,
    )
    assert spans
    for sp in spans:
        assert raw[sp.start_char : sp.end_char] == sp.text
    rendered = gr.render_spans_text(spans)
    assert "49x over MiniLM" in rendered


def test_select_relevant_spans_handles_oversized_single_sentence():
    raw = "A" * 2000 + " target_keyword_hit " + "B" * 2000
    spans = gr.select_relevant_spans("target_keyword_hit", raw, max_chars=200)
    assert len(spans) == 1
    sp = spans[0]
    assert raw[sp.start_char : sp.end_char] == sp.text
    assert "target_keyword_hit" in sp.text


def test_filter_grounded_answer_drops_uncited_tables_bullets_and_mixed_foreign():
    evidence = {
        "doc#1": "Hybrid retrieval combines dense cosine and BM25 sparse scores.",
        "doc#2": "Cross-encoders score query-document pairs jointly.",
    }
    text = (
        "# Summary\n"
        "Uncited prose should be dropped.\n"
        "Supported claim with [link](https://example.com) and citation. [doc#1]\n"
        "- Uncited bullet should drop\n"
        "- Cited bullet survives [doc#2]\n"
        "| Method | Claim |\n"
        "| --- | --- |\n"
        "| Bad | Uncited row |\n"
        "| Mixed | Mixed foreign [doc#1, unknown#9] |\n"
        "| Good | Valid row [doc#2] |\n"
        "# Empty Heading\n"
        "Uncited tail.\n"
    )
    filtered, report = gr.filter_grounded_answer(text, evidence)
    assert "Uncited prose" not in filtered
    assert "Uncited bullet" not in filtered
    assert "Uncited row" not in filtered
    assert "Mixed foreign" not in filtered
    assert "Empty Heading" not in filtered
    assert "# Summary" in filtered
    assert "[link](https://example.com)" in filtered
    assert "[doc#1]" in filtered
    assert "- Cited bullet survives [doc#2]" in filtered
    assert "| Good | Valid row [doc#2] |" in filtered
    assert report["kept_claims"] == 3
    assert report["dropped_uncited"] == 4
    assert report["dropped_foreign"] == 1


def test_filter_grounded_answer_nli_verifier_and_fail_closed():
    evidence = {"doc#1": "Walk recall is 0.48 while plain hybrid recall is 0.67."}

    def fake_nli(premise: str, claim: str) -> dict:
        if "0.48" in claim and "0.67" in claim:
            return {"entailment": 0.92, "contradiction": 0.02, "neutral": 0.06}
        if "beats" in claim:
            return {"entailment": 0.05, "contradiction": 0.90, "neutral": 0.05}
        raise TimeoutError("verifier timeout")

    text = (
        "Walk recall is 0.48 while plain hybrid is 0.67 [doc#1]. "
        "Walk recall beats plain hybrid [doc#1]."
    )
    filtered, report = gr.filter_grounded_answer(text, evidence, verifier=fake_nli)
    assert "0.48" in filtered
    assert "beats" not in filtered
    assert report["kept_claims"] == 1
    assert report["dropped_unentailed"] == 1

    # Timeout / verifier error fails closed to abstention
    abstained, err_report = gr.filter_grounded_answer(
        "Some other claim [doc#1].", evidence, verifier=fake_nli
    )
    assert abstained == gr.DEFAULT_ABSTENTION
    assert err_report["verifier_errors"] == 1


def test_load_nli_verifier_missing_path_fails_closed(tmp_path):
    missing_dir = str(tmp_path / "does-not-exist-nli")
    verifier = gr.load_nli_verifier(missing_dir, local_files_only=True)
    vd = verifier("Some premise.", "Some claim.")
    assert vd.label == "error"
    assert vd.error and "not found" in vd.error

    out, report = gr.filter_grounded_answer(
        "Some claim [doc#1].", {"doc#1": "Some premise."}, verifier=verifier
    )
    assert out == gr.DEFAULT_ABSTENTION
    assert report["verifier_errors"] == 1


def test_labeled_negation_quantity_and_multispan_battery():
    evidence = {
        "doc#1": (
            "Background intro. "
            "Plain hybrid recall is 0.67 on Stage B. "
            "Graph walk does not beat plain hybrid recall on Stage B. "
            "BreadBowl-Embed achieves 49x speedup over MiniLM."
        ),
        "doc#2": "Secondary span: Cross-encoder CE_TAU is 0.0 with CE_POOL 50.",
    }

    def labeled_nli(premise: str, claim: str) -> dict:
        p, c = premise.lower(), claim.lower()
        # Negation flip
        if "does not beat" in p and "beats" in c and "not" not in c:
            return {"entailment": 0.03, "contradiction": 0.94, "neutral": 0.03}
        # Quantity mismatch
        if "49x" in p and "4.9x" in c:
            return {"entailment": 0.04, "contradiction": 0.91, "neutral": 0.05}
        if "0.67" in p and "0.67" in c and "does not beat" in p and "does not beat" in c:
            return {"entailment": 0.93, "contradiction": 0.02, "neutral": 0.05}
        if "ce_tau is 0.0" in p and "ce_tau is 0.0" in c:
            return {"entailment": 0.91, "contradiction": 0.02, "neutral": 0.07}
        return {"entailment": 0.10, "contradiction": 0.10, "neutral": 0.80}

    answer = (
        "Graph walk does not beat plain hybrid where recall is 0.67 [doc#1]. "
        "Graph walk beats plain hybrid [doc#1]. "
        "BreadBowl achieves 4.9x speedup [doc#1]. "
        "CE_TAU is 0.0 across windows [doc#1, doc#2]."
    )
    filtered, report = gr.filter_grounded_answer(answer, evidence, verifier=labeled_nli)
    assert "0.67" in filtered
    assert "CE_TAU is 0.0" in filtered
    assert "beats plain hybrid" not in filtered
    assert "4.9x" not in filtered
    assert report["kept_claims"] == 2
    assert report["dropped_unentailed"] == 2


def test_chunk_child_windows_respects_budget_and_preserves_parent_offsets():
    raw = " ".join(f"Sentence number {i} discusses retrieval." for i in range(80))
    windows = gr.chunk_child_windows(raw, source_id="arxiv/2601_00001#7", max_tokens=128)
    assert len(windows) >= 2
    for w in windows:
        assert w.source_id == "arxiv/2601_00001#7"
        assert len(w.text) <= 128 * 3
        assert raw[w.start_char : w.end_char] == w.text
