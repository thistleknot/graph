## Current disposition — 2026-11-04

- GLiNER extracts typed entity mentions from chunks; the follow-on resolver derives SPO facts, synsets, and hypernyms from source text plus those mentions.
- Each random resolver cohort contains exactly 20 chunks; each worker batch submits at most 32 independent cohort jobs.
- The v1-v5 direct relation experiments are historical and isolated; they do not satisfy the current pipeline.
- Dependency-role parsing and independent review are implemented locally, but live quality remains unproven because cohorts 14–16 retained zero facts.
- Cohort16 alias diagnostics: 1 invalid mention reference, 3 invalid quotes, 13 quote/mention mismatches, 1 invalid predicate span, 2 dependency-role failures, and 0 reviewer rejections.
- Cohort16's rejection samples pair valid chunk-owned GLiNER mentions with quotes that omit those surfaces; alias restoration maps the returned IDs correctly, so the failure occurs in model candidate/evidence selection.
- Sentence-scoped evidence binding is implemented locally: the full chunk is partitioned losslessly; each sentence lists only its contained mentions; the model returns sentence and mention IDs; the application derives the exact evidence quote.
- The first live sentence-scoped cohort failed before validation because the provider truncated its response at 32,768 output tokens; the job is marked failed with zero fact, slot, or hypernym rows.
- A matched compact-response retry completed under the output cap but failed because the model repeated normalized label+sense definitions under different keys; it also wrote zero ontology rows.
- The current repair canonicalizes duplicate synset identities and remaps slot keys; conflicting duplicate hypernyms are omitted while unknown/repeated keys still fail closed. The focused ontology and store suites pass after these changes.
- Backfill and retrieval integration remain gated.

| ID | State | Task | Acceptance evidence |
|---|---|---|---|
| SPO-01 | DONE | Align current plan, critique, todo, and governing specs to entity-first SPO resolution. | Current sections consistently specify GLiNER mentions -> random 20-chunk resolver cohorts. |
| SPO-02 | DONE | Run the separate entity-only GLiNER extraction lane on a bounded live sample. | Build 1163: 72 sections completed with 737 entities and 1,014 mentions; prior complete sections skipped and the relation run remains unchanged. |
| SPO-03 | DONE | Derive source-grounded triples, predicate spans, synsets, and hypernyms from each 20-chunk cohort. | Varied synthetic active/passive/copula facts, same-chunk IDs, exact predicate offsets, alias convergence, and slot abstention pass. |
| SPO-04 | DONE | Submit up to 32 independent cohort jobs concurrently and atomically persist each result. | Focused PostgreSQL fact/slot/hypernym/manifest readback and 32-job failure-isolation tests pass (69 focused tests, including current resolver guards). |
| SPO-05 | DONE | Validate parser roles, nominal prepositions, and missing-model fail-fast. | Focused ontology/store suite: 132 passed with one stale helper test excluded; compile/diff pass; R1–R26 validate 26/26. |
| SPO-06 | SUPERSEDED BY SPO-18 | Close the live source/role gate with a random 20-chunk cohort that yields auditable facts. | The shared live-cohort gate is tracked once under SPO-18 to avoid duplicate status and acceptance criteria. |
| SPO-09 | DONE | Reject relations inferred from coordinated arguments or substituted non-role entities before review. | R18 prompt and mandatory dependency-role gate implemented; parser synthetic battery exists, live confirmation remains under SPO-06. |
| SPO-10 | DONE | Enforce at most one strongest fact per chunk. | Prompt and application contract enforce the limit; covered by focused tests. |
| SPO-11 | SUPERSEDED | Separate source-role LLM review. | The chosen contract is one resolver call with Pydantic validation; local source and dependency checks remain. |
| SPO-12 | DONE | Preload spaCy/`en_core_web_sm` and validate syntactic links locally before persistence. | Runtime instructions and parser fail-fast/battery tests pass; R20-R22 validated. No LLM reviewer call is used. |
| SPO-13 | DONE | Report per-stage exclusion counts and bounded source-linked samples. | Cohort 14 replay returned 2 mention-reference, 2 quote, 6 quote-surface, and 4 dependency-role failures; varied synthetic rejection test and R23-R24 validation pass. |
| SPO-14 | DONE, FAILED | Add an exact mention-to-quote positive/negative prompt example and test it live. | Cohort15 retained zero facts: 2 invalid mention refs, 2 invalid quotes, 15 missing selected surfaces, and 1 invalid predicate; no candidates reached parser/reviewer. |
| SPO-15 | DONE, FAILED | Replace long cohort-global IDs with short chunk-scoped aliases mapped to stable GLiNER IDs. | Synthetic alias tests pass, but cohort16 retained zero facts and had 13 missing-surface failures; shortening IDs alone did not repair alignment. |
| SPO-16 | DONE | Trace cohort16 candidate-to-quote failures using bounded samples and local alias ownership checks. | 13/20 candidates referenced selected surfaces absent from their exact quote; aliases mapped to the selected stable mention IDs. No raw provider response was persisted, but bounded samples locate the divergence before local quote validation. |
| SPO-17 | DONE | Replace free-form quote selection with a lossless sentence partition; bind fact, source sentence, and both entity aliases to the same sentence, and derive the quote locally. | R27-R29; varied partition/alias fixtures; exact source reconstruction; parser/reviewer behavior; 87 focused ontology tests and 50 store tests pass (one stale helper test excluded). |
| SPO-18 | DONE | Replace the legacy predicate/relation schema with the granular entity-only GLiNER2.5 ontology schema and a new run identity. | First live output emits entity mentions and zero relation rows; the previous schema remains isolated to the legacy relation sidecar. |
| SPO-19 | DONE | Extract all sections in build 1163 with CUDA and resumable digest checkpoints. | Log `13:18:41 SPO entity extraction complete`: extracted 79,873, skipped 1,600 (completed under the same run id), relations 0. |
| SPO-20 | DONE | Replace resolver/reviewer calls with one Pydantic-validated structured SPO + synset + hypernym response. | One provider call per cohort; 73 focused ontology tests pass for source validation, slot lists, abstention, and malformed responses. |
| SPO-21 | NEXT | Run focused store tests, then one 20-chunk live cohort and audit PostgreSQL rows. | Persisted facts, slot outcomes, hypernyms, manifest, digests, mention IDs, and offsets match source before retrieval or backfill. |
| SPO-22 | OPEN | Amend requirements, design and tasks for the consistency probe (R38-R43). | This file, requirements.md and design.md carry the guards and the Arm L / Arm G / verdict definitions. |
| SPO-23 | OPEN | Arm L: single-tuple slots with nullable synset and hypernym, plus `generalized_fact`; new prompt version; idempotent ALTER. | `_Files:` src/section_ontology.py, src/section_store.py, tests/test_section_ontology.py, tests/test_section_store.py. `_Verify:` focused pytest on both files. |
| SPO-24 | OPEN | Arm G smoke: GLiNER structure fact record on 5 probe sentences; retry on 2.5-base if the small checkpoint yields nothing usable. | `_Files:` src/section_gliner.py, tests/test_section_gliner.py. `_Verify:` pytest plus the quoted smoke output. |
| SPO-25 | OPEN | Spread-cohort selector and `--spo-targets` / `--spo-seed` flags; live 3-cohort gate with PostgreSQL readback. | `_Files:` src/section_ontology.py, src/section_store.py. `_Verify:` select_spread_cohorts unit tests, then a live readback audit. |
| SPO-26 | OPEN | Consistency report `--spo-consistency` with pre-registered bars (R41, R42). | `_Files:` src/section_store.py, tests/test_section_store.py. `_Verify:` synthetic fixtures with exact expected counts, then the live verdict. |
| SPO-07 | GATED | Backfill through staged resumable increments. | 5→10→20→40→80 gates pass without replacing existing graph data. |
| SPO-08 | GATED | Compare ontology-assisted retrieval with unchanged baseline. | Matched evaluation supports enabling the optional path. |

The former entity-only tasks remain in `superseded_2026-11-04_entity-mention-tasks.md`.
