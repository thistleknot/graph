---
description: "Extract source entities, derive SPO facts, and resolve synsets and hypernyms from random chunk cohorts"
import: []
---

## Entity-first SPO ontology

Behavioral layer: GLiNER extracts typed entity mentions; a follow-on structured LLM pass receives random 20-chunk cohorts and derives facts and ontology identities.

- R1 When entity extraction runs, the system shall use the granular entity-only GLiNER schema and preserve exact section-relative spans.
- R2 When entity extraction runs, the system shall use a GLiNER prompt that identifies research entities without requesting predicates or role edges.
- R3 When a resolver job is formed, the system shall include exactly 20 distinct chunks and a source digest for each chunk.
- R4 The system shall treat the 20 chunks as unlabeled inference inputs for joint identity comparison, not as gold demonstrations.
- R5 When resolving a cohort, the system shall derive at most one highest-support fact per source chunk and at most 20 facts per 20-chunk response.
- R6 When a fact is derived, the system shall bind its subject and object to mention IDs from that same source sentence and owning chunk.
- R7 When a fact is derived, the system shall bind it to one source sentence in its owning chunk.
- R8 When a fact is resolved, the system shall return independent subject, predicate, and object synset outcomes or explicit per-slot abstentions.
- R9 The system shall distinguish corpus-local synset identities by normalized label and sense.
- R10 The system shall store hypernym links separately from synset identities and direct them from narrower to broader concepts.
- R11 If a fact candidate contains unknown or cross-sentence mention aliases, identical subject/object entity keys, a missing sentence reference, a predicate outside its sentence, or an equation-like predicate, then the system shall exclude it and report its first-failure stage before persistence.
- R12 When a worker batch runs, the system shall submit no more than 32 independent resolver jobs, each with one exact 20-chunk prompt.
- R13 When a cohort completes, the system shall atomically persist facts, three slot outcomes per fact, accepted hypernyms, source digests, run identity, cohort manifest, and completion marker.
- R14 When resuming, the system shall skip only a completed cohort whose run identity, batch ID, and source digests match.
- R15 The system shall keep the existing relation-based GLiNER extraction, RELATE behavior, information-theoretic entity tables, and default retrieval unchanged.
- R16 If synthetic validation and live 20-chunk database readback have not passed, then the system shall keep full backfill and ontology-assisted retrieval gated.
- R17 If matched baseline evaluation has not passed, then the system shall keep ontology-assisted retrieval disabled.
- R18 The system shall instruct the resolver to omit a fact when an allowed GLiNER mention does not fill the source's grammatical subject or object role, or when the selected entities only share a governor without a binary relation.
- R19 Each 20-chunk cohort shall use one structured LLM call to return facts, named subject/predicate/object slots, and synset/hypernym candidates; no follow-up reviewer call shall run.
- R20 The system shall require a local dependency parse to link each selected subject and object mention to the predicate as grammatical arguments before persistence; no role-review call follows.
- R21 When the SPO resolver starts, the system shall load spaCy and the configured English dependency model before creating a cohort request.
- R22 If spaCy or the configured English dependency model is unavailable, then the system shall stop SPO resolution before making a provider request.
- R23 When an SPO candidate is excluded, the system shall report the count for its first failing validation stage before persisting the cohort.
- R24 When a cohort has discarded candidates, the system shall report bounded chunk/mention identifiers, selected surfaces, predicate, quote excerpt, and first failing stage without persisting full model output.
- R25 When the resolver payload is formed, the system shall assign short mention aliases unique within each source sentence.
- R26 When a candidate returns mention aliases, the system shall resolve each alias only within its claimed source sentence and chunk.
- R27 When a resolver payload is formed, the system shall partition each chunk so ordered sentence text reconstructs the exact original source.
- R28 When a fact candidate is returned, the system shall resolve its sentence ID and both mention aliases to one source sentence and derive the exact quote from that sentence.
- R29 When predicate offsets are derived, the system shall require the predicate text to occur exactly once in the selected source sentence or reject the candidate with a bounded diagnostic.
- R30 Every fact shall expose separately named subject, predicate, and object slots, each with its own ordered synset and hypernym candidate lists.
- R31 Each cohort shall use one structured resolver call for facts and slot ontology candidates, without a follow-up reviewer or ontology call.
- R32 The complete resolver response shall validate against the cohort-specific Pydantic model before source validation or persistence.
- R33 When a slot list is empty, the system shall persist an explicit abstention for that slot while retaining supported facts and other slots.
- R34 When a slot contains candidates, the system shall use only the first synset and first hypernym candidate; candidate lists SHALL be capped at three items.
- R35 The Pydantic model shall reject missing, extra, mistyped, or overlong response fields and limit each synset and hypernym list to three candidates.
- R36 The application shall validate source mentions, sentence ownership, exact predicate spans, and response structure before persisting any fact or ontology row.
- R37 A broader or related class shall be represented as a hypernym candidate, not as a same-synset identity; empty candidate lists shall become explicit abstentions.

### Consistency probe and single-tuple record (2026-11-05)

Operator intent, verbatim: each source statement yields one generalized fact, its subject-predicate-object triplet, and one (first synset, first hypernym) tuple per element. The probe asks whether the typed graph stays consistent after merging across sections.

- R38 The fact record SHALL carry a source-supported `generalized_fact` string that is stored and never used as evidence.
- R39 Each fact slot (subject, predicate, object) SHALL carry exactly one `synset` and one `hypernym` candidate, each nullable; a null value is an explicit abstention. This supersedes the list shape of R30, R34 and R35 for the single-tuple record.
- R40 When a spread probe is formed, the system SHALL place each target entity in at most one chunk per cohort, use distinct chunks within a cohort, and record the policy, seed and targets in the cohort manifest.
- R41 When the consistency report runs, the system SHALL report, per target entity, the modal-synset share k/n with a Wilson interval at exact-synset and compatible (equal or one hypernym edge) levels, beside the bare GLiNER entity-type share on the same mentions.
- R42 A target SHALL be TESTED only with at least 3 resolved slots from at least 3 distinct cohorts; otherwise its verdict SHALL be NOT TESTED. A target is consistent only at modal share of at least 0.8; otherwise inconsistent.
- R45 When a resolver payload is formed, the system SHALL withhold every sentence that contains fewer than two GLiNER mentions, because no fact can validate without a subject and an object in one sentence. This narrows R27: the payload is lossless for the sentences it includes, and withheld sentences cannot yield facts.
- R44 When a spaCy sentence boundary falls inside a GLiNER mention span, the system SHALL remove that boundary so the segment covers the whole mention; sentence text SHALL still concatenate exactly to the source chunk, and no resolver request SHALL be formed for a partition that leaves a mention in no sentence.
- R43 Where a GLiNER structure record is produced (Arm G), its fields SHALL be source spans or members of a closed choice list, and each span SHALL match its source text exactly; Arm G records SHALL NOT carry a generalized fact.

### Acceptance scenarios

- Given an entity-only GLiNER mention set and its source chunk, when the resolver returns a fact, then both entity references belong to its source sentence and unique predicate matching derives exact source offsets.
- Given 20 distinct chunks, when a resolver job is formed, then all 20 full texts are represented losslessly by ordered sentence segments with digests and sentence-local mentions in the prompt and cohort manifest.
- Given a 20-chunk resolver response, when facts are returned, then no chunk has more than one fact and the response contains no more than 20 facts total.
- Given a 32-job worker batch, when execution starts, then each job is independently validated and persisted; a failed job does not mark another incomplete job complete.
- Given a cross-sentence reference, identical subject/object entity keys, missing sentence reference, predicate not in the selected sentence, or equation-like predicate, when candidate validation runs, then the system excludes that candidate and preserves other valid candidates in the cohort.
- Given ambiguous slot meaning, when resolution runs, then that slot abstains while valid slots and facts remain eligible.
- Given identical labels with incompatible senses, when resolution runs, then they remain separate synsets or abstain; hypernyms never merge identities.
- Given a source phrase that coordinates two arguments under one governor, when the resolver considers relating those arguments to each other, then it omits the fact unless the source independently states that binary relation.
- Given a source relation whose grammatical subject is absent from the allowed GLiNER mentions, when the resolver considers substituting a nearby mention, then it omits the fact.
- Given a fact candidate that passes exact mention and quote checks, when the separate reviewer rejects its source roles, then the system excludes the fact and creates no synset or hypernym rows for it.
- Given a structurally valid candidate whose entity mentions are not syntactically attached to the selected predicate, when role validation runs, then the system excludes it before the LLM review.
- Given the configured dependency parser or model is unavailable, when the SPO resolver initializes, then it reports the missing runtime dependency and makes no provider request.
- Given candidates fail at different source, mention, predicate, or dependency-role checks, when a cohort finishes, then the result reports the exclusion count for each first failing stage.
- Given a cohort has discarded candidates, when the resolver reports diagnostics, then each sample contains only bounded source-linked fields and is not stored as a model response.
- Given two sentences contain mention aliases with the same local index, when a fact returns one alias with its sentence ID, then the application resolves it only in that sentence and owning chunk to the exact stable GLiNER mention ID.
- Given sentence partitions for a chunk, when their text is concatenated in order, then the result equals the original chunk character-for-character and every mention span maps to exactly one sentence.
- Given a fact returns a sentence ID and two mention aliases, when either mention belongs to another sentence, then the application rejects the candidate before parser/reviewer stages.
- Given a fact returns a valid sentence ID, when the application builds its source quote, then the quote and offsets come from that sentence and are not accepted from model-authored quote text.
- Given multiple facts share a cohort synset, when the resolver response is built, then that synset and its hypernym proposals appear once and all applicable fact slots reference the same synset key.
- Given a fact slot abstains, when the resolver response is validated, then that slot has an explicit null outcome while other slots and facts remain eligible for persistence.
- Given a cohort response repeats the same normalized label and sense under different keys, when validation runs, then the application keeps one definition and remaps every slot to its key.
- Given a cohort fact slot references an unknown key, when validation runs, then the cohort fails before persistence.
- Given duplicate definitions for one synset propose different hypernyms, when definitions are collapsed, then the system omits that hypernym without dropping the fact slots.
- Given a cohort response assigns one response-local key to multiple definitions, when validation runs, then the cohort fails before persistence.
- Given a fact has a source-supported binary relation but one slot synset names only a broader or related concept, when slot review runs, then the system keeps the fact and abstains that slot.
- Given a predicate slot resolves to a relation label, when independent slot review runs, then it checks the predicate as an event/relation meaning rather than as an entity class.
- Given no new ontology data, when normal retrieval or RELATE runs, then current behavior remains unchanged.
