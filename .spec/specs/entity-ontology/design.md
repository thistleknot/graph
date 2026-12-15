# Entity-first SPO ontology design

## Ownership

- `section_gliner.py` owns the legacy JointIE relation sidecar and the versioned granular entity-only GLiNER2.5 schema.
- `section_store.py` owns section lookup, digest checkpoints, 20-chunk manifests, atomic fact/slot/hypernym persistence, and resume state.
- `section_ontology.py` owns the one-call resolver prompt, Pydantic response models, source validation, and local conversion to persistence rows.
- `section_graphrag.py` consumes ontology data only after matched retrieval evaluation.

## Pipeline contract

The ontology extraction run uses the supported GLiNER2.5 runtime with granular entity labels only. It does not request predicate labels or relation edges. Exact mention surfaces and section-relative offsets become the source anchors; the legacy relation run remains isolated for `RELATE`.

Each resolver job randomly selects exactly 20 distinct entity-extracted chunks. Every chunk is partitioned losslessly into sentence records with only its contained GLiNER mentions and source digest. Mention aliases are short and sentence-scoped. The full text is untrusted evidence, not instructions. Up to 32 independent cohort jobs may run concurrently.

Each cohort makes exactly one LLM request. Its Pydantic response contains up to 20 facts, each with `chunk_id`, `source_sentence_id`, and separate `subject`, `predicate`, and `object` objects. Entity slots include a mention alias and exact source surface; the predicate slot contains an exact relation phrase. Every slot has ordered `synsets` and `hypernyms` candidate lists, each capped at three. The application consumes the first candidate from each list. An empty synset list abstains; empty hypernyms produce no edge. A broader class belongs in hypernyms, never as a same-synset replacement. There is no second ontology call or LLM reviewer call.

Pydantic validates the complete nested response before source validation. Application checks that entity aliases resolve inside the owning sentence and chunk, returned surfaces equal their GLiNER surfaces, predicate text occurs uniquely in the source sentence, and the local spaCy dependency parser supports both grammatical roles. The application derives predicate offsets and quotes from source text. Candidates failing any contract are discarded with bounded diagnostics; no model-authored quote or offset is trusted.

The first synset candidate becomes the corpus-local identity from normalized label and sense. If the same identity occurs in multiple slots, persistence reuses its deterministic ID. Its first hypernym candidate becomes a narrower-to-broader edge for that slot. Empty lists remain explicit slot abstentions. Existing cycle/self-edge checks remain in force.

## Persistence and resume

Persist facts keyed by build, entity extraction run, resolver run, and fact ID. Retain owning ordinal, source digest, subject/object mention IDs, and exact predicate offsets. Slot rows carry one role outcome per fact; hypernym rows point from slot synset to broader synset. Persist each cohort manifest and complete result atomically. A failed cohort has no partial ontology rows and is retryable. Resume skips only completed manifests whose source digests and run identity match.

## Execution and rollout

Run entity-only extraction with digest checkpoints over the target build. After it completes, run one random 20-chunk cohort and verify its complete PostgreSQL readback. Only after that live gate passes may retrieval be evaluated. Backfill and retrieval activation remain gated on source quality, persistence, and matched evaluation.

## Closed decisions

- Keep the legacy relation extractor isolated; it is not the ontology source.
- Do not make multiple LLM calls for facts, synsets, hypernyms, or review.
- The 20 chunks are unlabeled targets, not demonstrations.
- Keep hypernyms separate from synonym identity and preserve exact mention provenance.
- Do not require WordNet or another external lexical database for corpus-local identity.

## Consistency probe (2026-11-05)

Question: after merging across sections, does each entity keep one class and each class keep one parent? Merging is deterministic: classes by `_spo_synset_id(label, sense)`, individuals by normalized surface.

Two arms run on the same target chunks:

- Arm L, one LLM call per spread cohort: the generalized fact, plus one (synset, hypernym) tuple per subject, predicate and object. Pydantic validates the nested shape before source checks.
- Arm G, one GLiNER structure pass per chunk: subject, predicate and object spans, plus one hypernym per entity from a closed choice list. Extractive only; no generalized fact.

OWL reading, for the projection step only: synset = owl:Class; hypernym = rdfs:subClassOf; predicate synset = owl:ObjectProperty; merged entity = owl:NamedIndividual; SPO triplet = property assertion. Domain and range are measured distributions, not asserted axioms.

Spread cohorts: `select_spread_cohorts` puts each target in one chunk per cohort and fills the rest with random chunks. Cohorts run as independent resolver calls, up to 32 concurrent, each persisted atomically.
