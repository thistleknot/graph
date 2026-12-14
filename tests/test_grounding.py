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
