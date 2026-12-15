# Entity Ontology Design

## Components

- `section_gliner.py` remains the GLiNER extraction owner. Extend it with a versioned entity-only schema and extraction identity while retaining the existing typed relation schema and run ID for RELATE compatibility.
- `section_ontology.py` owns few-shot prompt construction, resolver JSON validation, stable corpus-local concept IDs, candidate-result validation, a second structured hierarchy adjudication pass, and hypernym-cycle checks. This is a separate module because it coordinates a global concept registry and remote LLM calls, unlike section-local GLiNER inference.
- `section_store.py` owns PostgreSQL schema, source-linked mention reads, bounded candidate lookup, resumable ontology writes, and the explicit operator command.
- `section_graphrag.py` may consume ontology links only after the matched retrieval gate passes; its existing graph and RELATE path remain available.

## Data model

- Existing `sect_gliner_entity` and `sect_gliner_mention` rows under a new entity-only GLiNER run retain raw typed surface identities and source offsets. The section ordinal joins to `sect_node.text`; source text is not copied into ontology tables.
- `sect_ontology_section` records per-section source digest and completion for a resolver run.
- `sect_ontology_concept` records stable concept ID, canonical label, and searchable label terms. Concept ID is SHA-256 of NFKC-normalized, case-folded canonical label; entity type remains mention metadata so equivalent concepts can converge across extractor labels.
- A persisted concept ID is immutable with respect to its normalized label. Broad `concept_kind` is compatibility metadata rather than identity: the first persisted kind remains canonical when later evidence proposes another kind, while source entity labels remain on mention/alias provenance. A normalized-label conflict still fails the batch.
- Repeated normalized labels in one provider concept array are allowed when their kinds agree. Their assignments converge through the deterministic concept ID, while hierarchy proposals remain associated with the original group members so evidence quotes cannot migrate between mentions. Same-label groups with different kinds remain a validation error.
- Resolver section batch size is a maximum. If a multi-section call fails specifically because its provider response hit the output-token cap, split the sections in half and recursively retry; persist every successful subset in its own transaction so resume markers protect completed work. Other provider/schema failures propagate unchanged, and a truncated singleton fails without a marker. Include the adaptive policy version in the ontology run ID.
- A persisted concept ID is immutable with respect to canonical label, normalized label, and broad concept kind. If a later batch proposes the same key with a different identity or kind, its transaction fails before completion markers; the error reports proposed and stored values so the resolver policy can be corrected without silently splitting or overwriting identity.
- `sect_ontology_mention` maps each raw GLiNER mention key and span to one concept ID or an explicit unresolved state.
- `sect_ontology_alias` stores observed mention surfaces as many-to-many aliases; an alias can map to multiple concepts when context is ambiguous.
- Each accepted alias row also stores its owning mention ID, source ordinal, and exact source quote that establishes equivalence to its canonical label. Exact normalized matches use the mention surface as evidence; non-identical forms require an explicit local alias, acronym-expansion, or parenthetical pairing.
- `sect_ontology_hypernym` stores directed child-to-parent evidence rows, confidence, source ordinal, exact evidence mention ID, verbatim evidence quote, and `evidence_mode` (`direct`, `inferred_context`, or `legacy_unverified`). Its key includes the evidence mention so multiple citations in one section remain independently auditable; migrations label pre-existing rows `legacy_unverified`.

## Resolver contract

### Call separation

Identity resolution owns mention-to-concept grouping and alias evidence. A separate hierarchy proposal call receives only validated concept groups and bounded source excerpts linked to their member mentions; it returns optional parent candidates and cannot modify the identity result. The existing independent adjudicator remains the final edge gate. Exact eligible target mentions matching an accepted parent label are bound after adjudication, subject to existing deterministic exclusions. Each call is bounded to the same target section set and has a versioned prompt identity.

An eligible source-valid mention that the identity model leaves unresolved is retained as a singleton concept using its exact surface and a deterministic kind mapping from its GLiNER label. This is identity preservation only: no synonym, alias, or hierarchy is inferred. Deterministic generic, count-only, bare-citation, malformed-span, and table-header guards take precedence. This fallback prevents model abstention from deleting extracted entities while keeping cross-mention identity decisions conservative.

The hierarchy proposer prefers the minimal right-headed class already expressed in a child label (for example, a feedforward language model may propose `language model`). A longer co-occurring concept is not preferred unless its class relation is independently supported; the separate reviewer remains authoritative.

The reviewer treats a representation or implementation relationship as relatedness, even when the source defines how the child represents or implements another concept. A definition is taxonomy evidence only when it states class membership, not a role or mechanism.

An exact right-headed parent class is only a candidate, even when the child mention occurs in the quote: suffix shape and mention ownership do not prove class membership. Every candidate passes independent LLM adjudication, which must distinguish subtype wording from formal method names, attributes, components, and related phrases. A method name does not inherit a class solely because its name ends with that phrase. When the excerpt only lists a method, model, or algorithm among others, reject suffix-derived inheritance unless the excerpt independently states the class relation.

To avoid losing these structures when the model proposer abstains, the application generates at most one candidate from the final two alphabetic, non-stopword tokens of an eligible concept label with at least three tokens. It supplies the candidate when the model omitted a parent and prefers it over a longer, nonminimal model parent. Named individuals and noisy suffixes are excluded. Every candidate still passes independent LLM adjudication over the child label, parent label, and exact child-owned excerpt; lexical shape and source-span presence alone never accept an edge.

### Input

Input: up to 20 pending section records, each with section ordinal, source text fetched from `sect_node`, and all GLiNER mention IDs, labels, surfaces, offsets, and confidence.

Uses: `interpret._via_openrouter(system, user, timeout, retries=1, max_tokens=...)`, returning JSON text and provider/model identity. The resolver prompt and model are included in the ontology run identity.

Candidate lookup: exact normalized alias matches first; multiword surfaces also query exact initialisms against verified aliases, then a bounded PostgreSQL full-text shortlist over canonical labels, observed aliases, and linked headings. Initialism lookup only retrieves candidates; resolver and identity validation still choose/verify the concept. Never serialize the full concept registry into a request.

### Output

The resolver requests provider-enforced JSON Schema structured output through the shared OpenRouter transport's optional `response_format`; all incumbent callers retain the default JSON-object format. The response defines canonical concept groups once, with a canonical label, broad kind, and at most one model-proposed broader-class relation per group. When the source uses a child compound ending in an exact right-headed parent class phrase, the resolver should propose that parent for review; a bare acronym/expansion identity is not hierarchy, while an additional source-used subtype descriptor remains a hierarchy candidate even when the child label includes an acronym alias. When both the child and broader class appear as source-grounded target mentions, assign them to separate concepts and propose the broader-class edge instead of merging the child into its parent. Assign a target mention of the broader class to that parent concept; an unmentioned parent created only as an edge endpoint needs no assignment. The relation is an ontology inference from entity labels and chunk context, not a claim extracted from the paper. The resolver supplies only parent label, kind, and confidence. The application chooses a non-table member mention from the child group deterministically and derives an exact source excerpt centered on that mention's span; it does not ask the model to select evidence. If every child-group mention is in a Markdown table row, the optional edge is rejected while valid identity assignments remain. Each candidate edge then passes a separate strict-schema adjudication over the child label, parent label, and exact child excerpt. Only `is_a` with a taxonomic or definitional basis survives; an exact right-headed class phrase in a source-used compound can support a subtype edge without literal “is a type of” wording. A bare acronym-expansion pair is identity evidence and cannot become a hierarchy edge; additional source-used subtype detail takes precedence over that alias. Related, unsupported, usage, metric, and comparison proposals are dropped without losing assignments. Malformed or incomplete adjudication fails the batch before completion markers. The persisted evidence mode distinguishes direct source taxonomy from context-inferred hierarchy, and a contextual excerpt is not proof that the source asserts the edge. Related task, component, property, or example mentions do not establish class inheritance. A separate assignment object has one required property for every target mention ID; each value contains a zero-based concept-array index and confidence, or nulls for both fields when unresolved. The application expands valid indexes to their group's canonical label; malformed or out-of-range indexes become explicit unresolved rows and cannot create a concept assignment. Request-specific schema properties prevent missing or invented mention keys. Before an assignment creates a resolved mention or alias, deterministic validation requires exact normalized identity or an explicit source-local alias, acronym-expansion, or parenthetical definition pairing between the surface and canonical label. Otherwise that mention becomes unresolved without changing other valid assignments. Defined groups with no assigned mentions are counted and discarded before concept creation. Candidate shortlists expose canonical labels and stored kinds, not database IDs; labels map to deterministic concept IDs in application code. Duplicate JSON keys are rejected during decoding, and validation enforces identity specificity, same-kind hierarchy edges, evidence ownership, and acyclicity. Canonical labels preserve mention specificity and cannot collapse an instance to its generic entity type. External lexical synset IDs are optional metadata; the corpus-local synonym set is the graph identity.

### Validation and persistence

- Reject malformed JSON, unknown mention IDs, duplicate assignments, aliases absent from the batch, invalid confidence values, same-type-only canonical labels, self-hypernyms, and hierarchy cycles.
- Treat source-defined acronyms and their full forms as identity aliases; an acronym-to-expansion equivalence must not be persisted as a hierarchy edge.
- Enrich each concept's lexical candidate vector with titles from its linked source sections. Titles are candidate-recall evidence only; the resolver must still decide identity, and titles are not persisted as aliases.
- Before persistence, mark generic plural references and Markdown table-header mentions unresolved based on their exact source spans; exclude them from aliases, concepts, and hypernyms even if the resolver assigns an identity.
- Treat count-only collection labels as non-identities unless the mention includes a source-supported proper name; version this eligibility rule independently from the resolver prompt.
- The resolver prompt explicitly checks all proposed child-to-parent edges as one directed graph and omits any edge that would close a cycle; deterministic cycle validation remains the final gate.
- Ontology kinds are persisted on concepts and included in bounded candidate context. Application validation requires identical child and parent kinds for every persisted hypernym; a cross-kind optional edge is omitted and returned as a rejected-edge diagnostic, while malformed identities and hierarchy cycles still fail the batch.
- For every accepted hypernym evidence mention, persist a separate row containing the exact mention ID and quote after verifying the quote is an exact substring of the owning section. Existing rows from earlier run identities may have null provenance; new prompt/run identities SHALL write complete provenance.
- Persist `evidence_mode` with each hypernym row; classify an explicit direct-taxonomy cue as `direct`, other model-proposed context inferences as `inferred_context`, and migrated legacy rows as `legacy_unverified`.
- For every resolved surface that differs from its canonical label, persist source mention ID, source ordinal, and exact identity quote on the alias row. Require explicit source-local identity syntax; do not infer equivalence from similarity, topical proximity, or shared context.
- Rejected hierarchy diagnostics SHALL retain the proposed quote so a live rejection can be checked against its source before changing taxonomy rules.
- Identity resolution must distinguish synonymy from topical or taxonomic relatedness; sharing a section, candidate kind, or broad topic is insufficient to merge mentions. Ambiguous identity remains separate or unresolved.
- Person, organization, and place concepts represent named individuals in this ontology layer and do not receive is-a edges; their identity variants are handled by synonym resolution.
- Resolver prompts show both sides of hierarchy judgment: a valid same-kind class edge and rejected named-individual/identity edges, so the filter does not imply hierarchy should always be empty.
- Mentions using one canonical synonym label must also share one kind, including surface-form variants.
- Hypernym proposals must preserve ontological category: an agent or tool cannot inherit from an activity or method merely because the terms are related in the source. When category or direction is uncertain, omit the edge.
- Resolve new and existing concept IDs deterministically from canonical labels. Insert concept, alias, mention, hypernym, and section completion rows in one transaction for the entire resolver batch.
- An empty candidate list permits a new canonical identity whenever chunk context supports it; candidate absence alone is not an abstention reason. Generic plurals and table headings do not identify specific concepts without explicit contextual linkage.
- A batch failure writes no completion marker. Re-running the same ontology run is idempotent.
- Candidate lookup and IDs are build- and ontology-run-scoped. Changes to GLiNER labels, prompt examples, resolver model, output schema, or candidate policy create a new run ID.
- Candidate source-heading policy is versioned into the ontology run identity so a resumed run cannot mix candidate-generation conditions.

## Ordered behavior

1. Select one published section build and its entity-only GLiNER run; optionally bind the pilot to an explicit ordinal allowlist.
2. Extract pending entity mentions in the same bounded GLiNER window batches already used by the incumbent extractor; keep local source-span checks.
3. Read up to 20 sections with extracted mentions and no compatible ontology completion marker.
4. Fetch each section's original text, construct stable mention IDs, and retrieve bounded existing concept candidates.
5. Call the few-shot JSON resolver once for the section batch (no more than 20 sections; default 5 until the compact response passes the live 20-section gate).
6. Validate exactly-once membership across canonical groups and unresolved outcomes, attach child-span excerpts, and enforce same-kind and cycle checks.
7. Adjudicate all proposed hierarchy edges in one strict-schema call; preserve assignments and keep only accepted `is_a` edges.
8. Persist the ontology result, every mention-level hierarchy excerpt, and all per-section completion markers atomically.
9. Repeat until no pending sections remain or the explicit limit is reached.
10. Keep ontology-derived retrieval opt-in until a matched retrieval evaluation closes.

## Failure modes

- Missing GLiNER output, invalid source span, missing OpenRouter credentials, provider failure, truncated/invalid JSON, unknown mention IDs, candidate ambiguity, concept conflict, or hierarchy cycle aborts the current batch without marking its sections complete.
- Missing, malformed, or out-of-scope hierarchy adjudication aborts the current batch without a completion marker; a valid `related` or `unsupported` verdict rejects only that optional edge.
- The application derives each hypernym excerpt from the selected child mention's source span; accepted rows retain that exact excerpt, evidence mode, and owning mention ID. The provider cannot choose a parent-group quote.
- Completed GLiNER relation rows are not rewritten by the ontology run. Normal retrieval does not require ontology tables.

## Rejected choices

- Reusing or broadening the current relation schema as the ontology identity key would preserve its fixed labels and typed-surface hashes, which do not merge aliases.
- Sending all canonical concepts to every prompt grows input size with the corpus; use bounded candidate lookup.
- Storing section text again in ontology rows duplicates source ownership; join by section ordinal instead.
- Using hypernym ancestry as identity would collapse distinct concepts; retain hierarchy edges separately.
