"""prompt_contracts.py -- NOOA-style typed agent contracts + DSPy-style few-shot compiler.

Combines:
1. NOOA (`NVIDIA-NeMo/labs-OO-Agents`): deterministic validation/scoring methods and LLM-dispatched
   signatures live on one typed Python class; docstrings and Pydantic schemas are the contract.
2. DSPy (`SerjSmor/LLM-Applications-DSPy`): prompts are compiled artifacts (`Signature` + `BootstrapFewShot`)
   optimized against an explicit metric rather than hand-tuned zero-shot strings.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Generic, TypeVar

from pydantic import BaseModel, Field

InT = TypeVar("InT", bound=BaseModel)
OutT = TypeVar("OutT", bound=BaseModel)


class CitedAnswerInput(BaseModel):
    question: str = Field(description="User question to answer.")
    certified_definitions: str = Field(default="", description="Human-certified term definitions that govern terminology.")
    evidence: str = Field(description="Retrieved sections tagged with [doc_id#section_idx].")


class CitedAnswerOutput(BaseModel):
    answer: str = Field(description="Concise answer applying certified definitions and citing [doc_id#section_idx] after every claim.")


class PredicateInput(BaseModel):
    predicate: str = Field(description="Binary corpus predicate to evaluate.")
    paper_text: str = Field(description="Paper title and excerpt.")


class PredicateOutput(BaseModel):
    label: str = Field(pattern="^(yes|no|uncertain)$", description="Classification verdict: yes, no, or uncertain.")
    reason: str = Field(description="One-sentence justification grounded in paper_text.")


@dataclass
class TypedSignature(Generic[InT, OutT]):
    """Declarative prompt contract with typed I/O schemas and compiled few-shot demos."""

    name: str
    instruction: str
    input_model: type[InT]
    output_model: type[OutT]
    demos: list[tuple[InT, OutT]] = field(default_factory=list)

    def render(self, item: InT) -> str:
        """Render instruction, compiled few-shot demos, and typed input fields into a prompt."""
        schema_fields = ", ".join(self.output_model.model_fields.keys())
        parts = [
            f"Task: {self.name}",
            f"Instructions: {self.instruction}",
            f"Respond with ONE JSON object containing keys: {schema_fields}.",
        ]
        if self.demos:
            parts.append("Examples:")
            for idx, (ex_in, ex_out) in enumerate(self.demos, 1):
                parts.append(f"Example {idx} Input: {ex_in.model_dump_json()}")
                parts.append(f"Example {idx} Output: {ex_out.model_dump_json()}")
        parts.append(f"Input: {item.model_dump_json()}")
        parts.append("Output:")
        return "\n\n".join(parts)

    def parse(self, raw_text: str) -> OutT:
        """Extract and validate the typed JSON output from a model reply."""
        cleaned = raw_text.strip()
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise ValueError(f"{self.name}: no JSON object in model reply")
        return self.output_model.model_validate_json(match.group(0))


def compile_few_shot(
    signature: TypedSignature[InT, OutT],
    trainset: list[tuple[InT, dict[str, Any]]],
    predict_fn: Callable[[str], str],
    metric_fn: Callable[[InT, OutT, dict[str, Any]], float],
    max_demos: int = 3,
    min_score: float = 1.0,
) -> TypedSignature[InT, OutT]:
    """DSPy-style BootstrapFewShot: keep passing `(input, output)` pairs that satisfy `metric_fn`."""
    kept: list[tuple[float, InT, OutT]] = []
    for ex_in, gold in trainset:
        prompt = signature.render(ex_in)
        try:
            pred = signature.parse(predict_fn(prompt))
            score = float(metric_fn(ex_in, pred, gold))
        except Exception:
            continue
        if score >= min_score:
            kept.append((score, ex_in, pred))
    kept.sort(key=lambda row: -row[0])
    return TypedSignature(
        name=signature.name,
        instruction=signature.instruction,
        input_model=signature.input_model,
        output_model=signature.output_model,
        demos=[(ex_in, pred) for _, ex_in, pred in kept[:max_demos]],
    )


class GraphPromptAgent:
    """NOOA-style agent class: deterministic validators + typed LLM signatures on one object."""

    cited_answer_sig = TypedSignature(
        name="cited_certified_answer",
        instruction=(
            "Answer the question using only the retrieved evidence, but strictly apply any "
            "certified_definitions to govern what counts under those terms (explicitly state the "
            "certified boundary). Cite [doc_id#section_idx] after every empirical claim."
        ),
        input_model=CitedAnswerInput,
        output_model=CitedAnswerOutput,
    )

    predicate_sig = TypedSignature(
        name="predicate_classify",
        instruction="Decide whether paper_text satisfies predicate. Return yes, no, or uncertain with one reason.",
        input_model=PredicateInput,
        output_model=PredicateOutput,
    )

    def __init__(self, chat_fn: Callable[[str], str] | None = None) -> None:
        self._chat_fn = chat_fn

    @staticmethod
    def cited_adherence_metric(ex_in: CitedAnswerInput, pred: CitedAnswerOutput, gold: dict[str, Any]) -> float:
        """Deterministic gate: required certified phrase present AND at least one valid [doc#sec] citation."""
        phrase = (gold.get("required_phrase") or "").lower()
        has_phrase = (not phrase) or (phrase in pred.answer.lower())
        cites = re.findall(r"\[([^\[\]]+#\d+)\]", pred.answer)
        valid_keys = set(gold.get("valid_keys") or [])
        has_valid_cite = bool(cites) and (not valid_keys or all(c in valid_keys for c in cites))
        return 1.0 if (has_phrase and has_valid_cite) else 0.0

    def answer_cited(self, item: CitedAnswerInput, sig: TypedSignature[CitedAnswerInput, CitedAnswerOutput] | None = None) -> CitedAnswerOutput:
        """LLM-dispatched method using the compiled or default `cited_answer_sig`."""
        if self._chat_fn is None:
            raise RuntimeError("chat_fn is required for LLM execution")
        active = sig or self.cited_answer_sig
        return active.parse(self._chat_fn(active.render(item)))

    def classify_predicate(self, item: PredicateInput, sig: TypedSignature[PredicateInput, PredicateOutput] | None = None) -> PredicateOutput:
        """LLM-dispatched method using `predicate_sig`."""
        if self._chat_fn is None:
            raise RuntimeError("chat_fn is required for LLM execution")
        active = sig or self.predicate_sig
        return active.parse(self._chat_fn(active.render(item)))
