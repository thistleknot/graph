<!-- Spec: .spec/specs/certified-term-definitions/requirements.md R1-R10. Operator decision 2026-12-01. -->

# Certified term definitions design

## Ownership

- `src/section_graphrag.py` owns the match, the prompt block, the flag, and the read of the store. Guard G27 in its module docstring states the contract; the stage row is DEFINITIONS, optional.
- The auto-ontology service (`.tmp/auto-ontology`, a separate checkout and a separate database `auto_ontology`) owns certification and storage. This feature changes none of its code.
- `tests/test_section_graphrag.py` pins G27.

## Store and role

Table `public.term` in database `auto_ontology` holds `id`, `name`, `description`, `synonyms`, `description_certified`. A term is eligible when `description_certified` is true; `name_certified` is not required because only the description is injected. The read uses the existing role `auto_ontology_ro`, granted `SELECT` on `public.term` in that database (one grant, recorded in the plan). The connection string comes from the environment variable `AUTO_ONTOLOGY_DSN`; the session is opened read-only.

## Structural contract

```
MAX_DEFINITIONS = 5
DSN_ENV = "AUTO_ONTOLOGY_DSN"

fetch_certified_terms(dsn: str) -> list[dict]
    Require: dsn names the auto_ontology database. Guarantee: rows {id, name, description, synonyms} for every
    term with description_certified; read-only session. Raises: the driver's error on any failure.

match_certified_terms(question: str, terms: list[dict], cap: int = MAX_DEFINITIONS) -> list[dict]
    Pure. A term matches when its name or a synonym appears in the question as a whole word or phrase,
    ignoring case, with an optional plural (-s, -es); never inside a longer word. Order: longest matched
    name or synonym first, then name, then id. At most cap terms.

definitions_block(matched: list[dict]) -> str
    Pure. "" when matched is empty; otherwise a block headed as human-certified definitions, one line per term.

certified_definitions(question: str) -> tuple[str, list[dict]]
    Reads DSN_ENV, then fetch_certified_terms, match_certified_terms, definitions_block.
    Returns (block, [{"id", "name"}, ...]); ("", []) when nothing matches.
    Raises RuntimeError("certified term store unavailable: ...") when DSN_ENV is unset or the driver fails,
    chained to the cause. fetch_certified_terms itself still raises the driver's own error.

answer_prompt(question, global_answer, items, section_chars=6000, definitions: str = "") -> str
    definitions lands directly after the question line; "" leaves the prompt byte-identical.

answer(..., certified_terms: bool = False) and agent_answer(..., certified_terms: bool = False)
    When True: call certified_definitions(question) before any retrieval (a broken store fails early),
    pass the block to answer_prompt, and return result["certified_terms"] = [{"id", "name"}, ...]
    (empty list when none matched), also on a rejected question.
    When False: no read, no result key.
```

## Flow

Question -> `fetch_certified_terms` -> `match_certified_terms` -> `definitions_block` -> `answer_prompt` -> the final model call. Retrieval, communities, the agent loop, and the evidence set do not see the definitions.

## Why it fails fast

The stage is optional, but once an operator turns it on, a quiet skip would answer without definitions while the result claims the stage ran. The request raises instead. The error is a `RuntimeError` on purpose: `agent_ep` already maps `RuntimeError` to HTTP 503, so the failure is attributable (it names the certified-term store) and no new `except` clause touches the default path.

## Exposure (R11, R12)

`arxiv_rag_api.AgentRequest` gains `certified_terms: bool = False`. `agent_ep` passes it to `agent_answer` and adds `certified_terms` to the report fields it returns; the field is absent from the report when not requested. `owui_filter.Filter.Valves` gains `certified_terms: bool = False` and the Function sends it in the `/agent` payload. The API host needs `AUTO_ONTOLOGY_DSN`; without it a request with the flag on gets a 503.

## Gates

Unit tests need no GPU and no database for the pure functions; the store read is checked against the live `auto_ontology` database. A live model answer with a certified domain term is the later end-to-end check (the answer model is hosted on OpenRouter, so it is not GPU-bound) and is listed in `pending_work.md`.

## Observed behavior (2026-12-14)

- **API & filter suites:** `tests/test_owui_filter.py` (`68 passed, 3 skipped in 0.68s`) and `tests/test_arxiv_rag_api.py` (`40 passed in 30.88s`, including `section_ep` `RuntimeError -> 503`, `agent_ep` map-file check before DB connections, `resolve_release` mismatch 503s, and `has_new_arxiv_store=True` routing).
- **Local Ollama E2E & 1-call `answer_prompt` probe (`ollama/gemma-4-e4b-it-128k:latest`):**
  - End-to-end DB lookup and `certified_terms` plumbing succeeded (`rows=[{'id': 'b1a0c575-9ef2-4482-aaa5-5757103bd265', 'name': 'Agent memory'}]`, `status=200`), while `phrase_in_answer` (`"process restart"`) was `False`.
  - A 17s 1-call `answer_prompt` probe on Q2 confirmed `RAW_HAS_PHRASE=False`, `FILTERED_HAS_PHRASE=False`, and `REPORT={'kept_claims': 3, 'dropped_uncited': 0, 'dropped_foreign': 0, 'dropped_unentailed': 0, 'verifier_errors': 0}`: `keep_grounded_sentences` did not strip any sentence; the 4B local model itself omitted `"process restart"` in favor of cited paper wording under `"Write one answer using only supported evidence"`.
  - Note: if a future model is asked to cite `[human-certified]` or emit an uncited definition sentence, `keep_grounded_sentences` (`src/grounding.py`) would drop it unless `[human-certified]` is registered in `evidence_by_id`.
