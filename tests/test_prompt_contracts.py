"""tests/test_prompt_contracts.py -- unit tests for NOOA + DSPy-style typed prompt contracts."""
from __future__ import annotations

import json

import prompt_contracts as pc


def test_compile_few_shot_keeps_passing_demos_and_rejects_missing_phrase():
    ex1 = pc.CitedAnswerInput(
        question="Which approaches store agent memory outside the model?",
        certified_definitions="Agent memory: state surviving a process restart.",
        evidence="[arxiv/2504_15965#2] External stores persist across sessions.",
    )
    ex2 = pc.CitedAnswerInput(
        question="What is a scratchpad?",
        certified_definitions="Agent memory: state surviving a process restart.",
        evidence="[arxiv/2501_07278#91] Scratchpads live in the active context window.",
    )

    replies = iter([
        json.dumps({"answer": "External stores hold state across a process restart [arxiv/2504_15965#2]."}),
        json.dumps({"answer": "Scratchpads live in the context window [arxiv/2501_07278#91]."}),  # misses phrase
    ])
    compiled = pc.compile_few_shot(
        pc.GraphPromptAgent.cited_answer_sig,
        trainset=[
            (ex1, {"required_phrase": "process restart", "valid_keys": {"arxiv/2504_15965#2"}}),
            (ex2, {"required_phrase": "process restart", "valid_keys": {"arxiv/2501_07278#91"}}),
        ],
        predict_fn=lambda _prompt: next(replies),
        metric_fn=pc.GraphPromptAgent.cited_adherence_metric,
    )
    assert len(compiled.demos) == 1
    assert "process restart" in compiled.demos[0][1].answer
    rendered = compiled.render(ex2)
    assert "Examples:" in rendered and "process restart" in rendered


def test_nooa_agent_executes_typed_contracts():
    agent = pc.GraphPromptAgent(
        chat_fn=lambda _p: json.dumps({"label": "yes", "reason": "Uses external retrieval [arxiv/1#0]."})
    )
    out = agent.classify_predicate(pc.PredicateInput(predicate="uses RAG", paper_text="Uses external retrieval."))
    assert out.label == "yes" and "external retrieval" in out.reason
