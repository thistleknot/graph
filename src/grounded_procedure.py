"""AIP enforced provenance procedure & NOOA pass-by-reference `CorpusView`.

Combines:
- AIP-style declarative step enforcement (`GroundedProcedure`, `ProcedureStep`,
  `StepAuditRecord`, `ProcedureError`) with `required_prior` topological
  gating and structured audit logging.
- NOOA-style pass-by-reference `CorpusView` (`preview_spans` via
  `grounding.select_relevant_spans`, `read_span` for on-demand exact
  character-offset dereferencing) so routes can enforce NLI verification
  (`grounding.filter_grounded_answer`) and audit logging without blind
  head-clipping or prompt bloat.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any, Callable, Literal, Mapping, Sequence

try:
    import grounding
except ImportError:  # pragma: no cover - package-style import fallback
    from . import grounding  # type: ignore[no-redef]


StepMode = Literal["deterministic", "llm"]
StepStatus = Literal["passed", "failed"]


@dataclass(frozen=True)
class ProcedureStep:
    """One declarative step in an enforced grounded-response procedure.

    Require: `name` is unique within a procedure; `fn` accepts a shared `state` dict.
    Guarantee: `required_prior` names steps that must have status `passed` first.
    """

    name: str
    mode: StepMode
    fn: Callable[[dict[str, Any]], Any]
    required_prior: tuple[str, ...] = ()
    mandatory: bool = True


@dataclass(frozen=True)
class StepAuditRecord:
    """Immutable audit entry recorded for every executed procedure step."""

    step_name: str
    mode: StepMode
    status: StepStatus
    duration_s: float
    summary: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict representation."""
        return asdict(self)


class ProcedureError(RuntimeError):
    """Raised when a mandatory AIP step fails or preconditions are violated."""


class CorpusView:
    """NOOA-style pass-by-reference view over raw retrieved documents.

    Require: `documents` maps `source_id` to full raw text.
    Guarantee: `preview_spans()` returns bounded verbatim pointers using
               `grounding.select_relevant_spans`; `read_span()` dereferences
               exact character slices on demand without duplicating full texts
               into LLM prompts.
    Maintain: underlying document strings are never mutated or head-clipped.
    Assert: out-of-bounds `read_span()` calls fail fast with `KeyError`/`ValueError`.
    """

    def __init__(self, documents: Mapping[str | int, str] | None = None) -> None:
        self._docs: dict[str | int, str] = dict(documents or {})

    @classmethod
    def from_items(
        cls,
        items: Sequence[Mapping[str, Any]],
        *,
        key_field: str = "key",
        text_field: str = "text",
    ) -> CorpusView:
        """Build a `CorpusView` from retrieval item dicts (e.g. `section_graphrag`)."""
        docs: dict[str | int, str] = {}
        for item in items:
            docs[item[key_field]] = str(item.get(text_field, ""))
        return cls(docs)

    def source_ids(self) -> list[str | int]:
        """Return all registered source IDs in insertion order."""
        return list(self._docs.keys())

    def add_document(self, source_id: str | int, text: str) -> None:
        """Register or replace a raw document by `source_id`."""
        self._docs[source_id] = text

    def preview_spans(
        self,
        query: str,
        *,
        source_ids: Sequence[str | int] | None = None,
        max_sources: int | None = None,
        max_chars_per_source: int = 2500,
        scorer: Callable[[str, Sequence[str]], Sequence[float]] | None = None,
    ) -> list[dict[str, Any]]:
        """Return bounded verbatim `SourceSpan` pointers instead of full documents."""
        target_ids = list(source_ids) if source_ids is not None else list(self._docs.keys())
        if max_sources is not None:
            target_ids = target_ids[: max(0, max_sources)]

        previews: list[dict[str, Any]] = []
        for sid in target_ids:
            if sid not in self._docs:
                raise KeyError(f"Source {sid!r} not in CorpusView")
            raw = self._docs[sid]
            spans = grounding.select_relevant_spans(
                query,
                raw,
                source_id=sid,
                max_chars=max_chars_per_source,
                scorer=scorer,
            )
            for sp in spans:
                previews.append(
                    {
                        "source_id": sp.source_id,
                        "start_char": sp.start_char,
                        "end_char": sp.end_char,
                        "sentence_idx": sp.sentence_idx,
                        "text": sp.text,
                    }
                )
        return previews

    def read_span(self, source_id: str | int, start_char: int, end_char: int) -> str:
        """Dereference an exact character slice from in-memory documents."""
        if source_id not in self._docs:
            raise KeyError(f"Source {source_id!r} not in CorpusView")
        raw = self._docs[source_id]
        if start_char < 0 or end_char > len(raw) or start_char > end_char:
            raise ValueError(
                f"Invalid span bounds [{start_char}:{end_char}] for source {source_id!r}"
            )
        return raw[start_char:end_char]

    def evidence_map(
        self, source_ids: Sequence[str | int] | None = None
    ) -> dict[str, str]:
        """Return `{str(source_id): raw_text}` for `grounding.filter_grounded_answer`."""
        target_ids = list(source_ids) if source_ids is not None else list(self._docs.keys())
        return {str(sid): self._docs[sid] for sid in target_ids if sid in self._docs}


class GroundedProcedure:
    """Enforced, auditable step runner for grounded RAG synthesis.

    Require: steps are registered in valid topological order.
    Guarantee: no step runs unless all `required_prior` steps passed; every
               execution appends a `StepAuditRecord` to `self.audit_log`.
    Maintain: `state` holds intermediate artifacts without silent mutation
              when a mandatory step fails.
    Assert: a failed mandatory step raises `ProcedureError` immediately.
    """

    def __init__(self, steps: Sequence[ProcedureStep]) -> None:
        seen: set[str] = set()
        for step in steps:
            if step.name in seen:
                raise ValueError(f"Duplicate procedure step: {step.name}")
            seen.add(step.name)
        self.steps = list(steps)
        self.audit_log: list[StepAuditRecord] = []

    def run(self, initial_state: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute all steps in order, enforcing preconditions and recording audits."""
        state: dict[str, Any] = dict(initial_state or {})
        passed: set[str] = set()
        self.audit_log = []

        for step in self.steps:
            missing = [req for req in step.required_prior if req not in passed]
            if missing:
                msg = f"Step '{step.name}' blocked; missing prior steps: {missing}"
                self.audit_log.append(
                    StepAuditRecord(
                        step_name=step.name,
                        mode=step.mode,
                        status="failed",
                        duration_s=0.0,
                        error=msg,
                    )
                )
                raise ProcedureError(msg)

            t0 = time.monotonic()
            try:
                out = step.fn(state)
                dt = round(time.monotonic() - t0, 4)
                summary = f"type={type(out).__name__}"
                if isinstance(out, dict) and "summary" in out:
                    summary = str(out["summary"])
                self.audit_log.append(
                    StepAuditRecord(
                        step_name=step.name,
                        mode=step.mode,
                        status="passed",
                        duration_s=dt,
                        summary=summary,
                    )
                )
                passed.add(step.name)
            except Exception as ex:
                dt = round(time.monotonic() - t0, 4)
                err = f"{type(ex).__name__}: {ex}"
                self.audit_log.append(
                    StepAuditRecord(
                        step_name=step.name,
                        mode=step.mode,
                        status="failed",
                        duration_s=dt,
                        error=err,
                    )
                )
                if step.mandatory:
                    raise ProcedureError(f"Mandatory step '{step.name}' failed: {err}") from ex

        return state

    def export_audit(self) -> list[dict[str, Any]]:
        """Return the full step audit trail as JSON-serializable dicts."""
        return [rec.to_dict() for rec in self.audit_log]

    @classmethod
    def build_default(
        cls,
        *,
        retrieve_fn: Callable[[str, dict[str, Any]], Mapping[str | int, str] | CorpusView],
        synthesize_fn: Callable[[str, dict[str, Any]], str],
        verifier: Callable[[str, str], dict | grounding.ClaimVerdict] | None = None,
        max_sources: int | None = None,
        max_chars_per_source: int = 2500,
        scorer: Callable[[str, Sequence[str]], Sequence[float]] | None = None,
        require_citations: bool = True,
        require_verifier: bool = False,
        abstention_text: str = grounding.DEFAULT_ABSTENTION,
        entail_tau: float = 0.5,
    ) -> GroundedProcedure:
        """Build the canonical 5-step grounded pipeline.

        Order: `retrieve -> prune_spans -> synthesize -> nli_verify -> filter_grounded`.
        """

        def step_retrieve(state: dict[str, Any]) -> dict[str, Any]:
            query = str(state.get("query", ""))
            raw_or_view = retrieve_fn(query, state)
            corpus = (
                raw_or_view
                if isinstance(raw_or_view, CorpusView)
                else CorpusView(raw_or_view)
            )
            state["corpus_view"] = corpus
            state["evidence_by_id"] = corpus.evidence_map()
            return {"summary": f"sources={len(corpus.source_ids())}"}

        def step_prune_spans(state: dict[str, Any]) -> dict[str, Any]:
            query = str(state.get("query", ""))
            corpus: CorpusView = state["corpus_view"]
            previews = corpus.preview_spans(
                query,
                max_sources=max_sources,
                max_chars_per_source=max_chars_per_source,
                scorer=scorer,
            )
            state["span_previews"] = previews
            state["read_span"] = corpus.read_span
            return {"summary": f"spans={len(previews)}"}

        def step_synthesize(state: dict[str, Any]) -> dict[str, Any]:
            query = str(state.get("query", ""))
            draft = synthesize_fn(query, state)
            state["draft_answer"] = draft
            return {"summary": f"draft_chars={len(draft)}"}

        def step_nli_verify(state: dict[str, Any]) -> dict[str, Any]:
            if require_verifier and verifier is None:
                raise ValueError("NLI verifier is required but none was provided.")
            filtered, report = grounding.filter_grounded_answer(
                state["draft_answer"],
                state["evidence_by_id"],
                verifier=verifier,
                require_citations=require_citations,
                abstention_text=abstention_text,
                entail_tau=entail_tau,
            )
            state["filtered_answer"] = filtered
            state["grounding_report"] = report
            return {
                "summary": (
                    f"kept={report['kept_claims']}, "
                    f"dropped_unentailed={report['dropped_unentailed']}, "
                    f"errors={report['verifier_errors']}"
                )
            }

        def step_filter_grounded(state: dict[str, Any]) -> dict[str, Any]:
            filtered = state["filtered_answer"]
            report = dict(state["grounding_report"])
            abstained = filtered == abstention_text
            state["final_answer"] = filtered
            state["abstained"] = abstained
            state["provenance"] = {
                "abstained": abstained,
                "source_ids": state["corpus_view"].source_ids(),
                "span_count": len(state.get("span_previews", [])),
                "report": report,
            }
            return {"summary": f"abstained={abstained}, kept={report['kept_claims']}"}

        return cls(
            [
                ProcedureStep("retrieve", "deterministic", step_retrieve),
                ProcedureStep(
                    "prune_spans",
                    "deterministic",
                    step_prune_spans,
                    required_prior=("retrieve",),
                ),
                ProcedureStep(
                    "synthesize",
                    "llm",
                    step_synthesize,
                    required_prior=("prune_spans",),
                ),
                ProcedureStep(
                    "nli_verify",
                    "deterministic",
                    step_nli_verify,
                    required_prior=("synthesize",),
                ),
                ProcedureStep(
                    "filter_grounded",
                    "deterministic",
                    step_filter_grounded,
                    required_prior=("nli_verify",),
                ),
            ]
        )
