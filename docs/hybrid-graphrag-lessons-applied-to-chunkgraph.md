<!-- Spec: none. NO GOVERNING SPEC. Basis: operator instruction 2026-11-24 (apply the Hybrid GraphRAG reference and the graph skills to this repo). Promote the open items below to REQ entries before any is depended on. -->

# Hybrid GraphRAG lessons applied to chunkgraph

Source reference: `C:\Users\user\.harness\docs\references\Hybrid GraphRAG & Knowledge Retrieval.md`.
Skills read: `parallel-rrf-graph-rag-hybrid-cascade-mmr-late-retriever`, `gist-retriever`, `kg_ontology`, `agentic_kg_memory`, `context-graph`, `unsupervised-entity-relations`, `agent-long-term-memory` (R2, R14). Not applied: `codebase-knowledge-graph`, `graphify` (code graphs, not corpus graphs).

Tags: `[observed]` = read in a file or the README; `[inferred]` = derived, not run; `[empirical:cited]` / `[empirical:uncited]` per the grounding protocol.

## Verdict

- **Yes, the graph earns its place for thematic questions only.** `[observed]` The walk lost to a same-size hybrid list on known-item lookup: 0.48 vs 0.67 (Stage B, 3 searches, hops 2). The parallel-RRF skill reports the same split on its own corpus: lookup goes to hybrid, thematic goes to the community lane (+25% relative). Two corpora agree on the routing rule.
- **No, the graph does not yet beat hybrid on multi-hop bridging.** `[observed]` No bridging gold set exists in this repo. That claim is NOT TESTED.
- **One observed defect breaks a rule the skills state.** `[observed]` Negation tokens are stripped at tokenization (see row 8). `kg_ontology` says polarity must survive.
- **One cheap test should run before anything else.** `[observed]` Hop 1, 2 and 3 scored 0.445 to 0.450 on 200 queries (`README.md`, stage A). Per the partition-variance rule, identical cells can mean the hop axis never reaches the output. Hypothesis to test, not a finding.

## Lesson-by-lesson map

| # | Lesson (source) | chunkgraph status | Evidence class | Action |
|---|---|---|---|---|
| 1 | Local anchor: hybrid BM25 + dense seeds, 1–2 hop expansion (reference §1) | HAVE. Sparse + dense anchors, H-hop walk (`agentic-graph-walk`, `README.md` §How a question is answered). | `[observed]` | Keep hybrid as default for lookup. Use the walk only for thematic routing. |
| 2 | Global community search with summaries and map-reduce (reference §1) | HAVE. Louvain communities, per-community summaries, partials then reducer, `global_aggregate.py`. | `[observed]` | See row 2b. |
| 2b | Leiden over Louvain for community quality | GAP, UNMEASURED. `chunkgraph.py:1015`, `graph3d.py:168`, `entities.py:554` use Louvain. `entity_derive.py:822` and `hnsw_communities.py:99` use Leiden. | `[empirical:cited]` Traag, Waltman & van Eck 2019 (Sci Rep 9:5233): Louvain can return communities that are internally disconnected; Leiden guarantees connected communities. | Audit the live partition: count communities whose induced subgraph is disconnected. Switch to Leiden only if the count is non-zero. |
| 3 | Typed predicates and bi-temporal validity (reference §1) | PARTIAL. Bitemporal edges (`valid_from` / `valid_to`, supersede-never-delete, `architecture` in `structure.md`). Predicates are template-keyed, not ontology-typed. | `[observed]` | Claim-level supersession does not exist; only run-level does. Defer until a question needs it. |
| 4 | Hub damping: `γ·log(1+deg)` (reference §3) | HAVE in another form. DWPC degree-damps paths (`graph_tools.py:87–89`); PPR is additive (`graph_tools.py:128`, W20). | `[observed]` | No change. The reference's score formula is already covered by DWPC. |
| 4b | PCST pruning under a token budget (reference §1, §5) | ABSENT. The walk caps per hop (15 per hop, `README.md`) and samples by Boltzmann. No budget-optimal pruning. | `[observed]` absence; no measured overflow | Not needed until a result overflows its context budget. |
| 5 | Ontology-guided LLM triple extraction (reference §2) | CONFLICT with the steering ban (`.spec/steering/product.md`: no LLM in construction). | `[observed]` | Do not port. A steering amendment would be needed first, and the project's thesis is determinism. |
| 6 | Two-stage canonicalization: cosine > 0.92 + edit distance, then LLM merge verifier (reference §2) | PARTIAL. NPMI + closed-class entity rules (`entity_derive.py`); no alias merge. | `[observed]` | Deterministic half is usable: a cosine + edit-distance gate with no LLM verifier. Needs a gold alias set to measure. Not started. |
| 7 | Bidirectional vector-graph linking (reference §2) | HAVE. `sect_mention`, `doc_id` on every node, provenance `{sparse,dense,both}` on edges. | `[observed]` | No change. |
| 8 | Polarity preservation: negation stays in the index (`kg_ontology`, Polarity rule) | DEFECT. `stoplist.py` `_STOP_EXTRA` contains `not` and `no`. `chunkgraph.py` R18 says the stoplist is NLTK's English list plus extras. | `[observed]` for `not`/`no` in `_STOP_EXTRA`. `[inferred]` that NLTK's list also holds `does`, `did`, `nor`, `never`. | "the method does not improve accuracy" and "the method does improve accuracy" should tokenize differently. Under the current list both reduce to `method improve accuracy`. See test T2. |
| 9 | Fusion by RRF, not score averaging (gist, parallel-RRF) | OPEN. `arxiv_rag_api.py:134` uses RRF. `chunkgraph.py` fuses with Box-Cox z (R21) and a rank-blend fallback. | `[observed]` both exist. | A/B on the same eval set. Do not switch on the skill's say-so. See T5. |
| 10 | Routing by measured sweep, lookup→hybrid, thematic→community (parallel-RRF) | PARTIAL. The walk and the hybrid are both built. Routing is by hand. | `[observed]` | Route thematic questions to the community lane. Hold the lookup default. |
| 11 | Admission needs control-vs-treatment or 3 independent recurrences; recall counts are not evidence (agent-long-term-memory R14, R2) | GAP for answer quality. The 4-arm blind comparison (`README.md`) used one small model as both writer and judge, and no human read the answers. | `[observed]` | Answer-quality claims are NOT TESTED under R2. Require a different judge model before any "the subgraph helps" claim. See T6. |
| 12 | Corrections become rules only after human review (context-graph) | PLANNED. `community-labelling` spec: SME confirms, rejects, or renames communities. Carry-forward by member-set overlap is in `structure.md`. | `[observed]` | Store each SME decision as a delta with reviewer id and timestamp. Do not let a model's name become a join key (`structure.md` determinism boundary). |
| 13 | Citations only from the selected evidence set (global_aggregate R-guards) | HAVE. Citations restricted to the evidence set, out-of-set citations removed. | `[observed]` | No change. |
| 14 | Incremental freshness: delta index, batch re-cluster (reference §5) | ABSENT, no measured pain. Each run rebuilds whole (supersede, never delete). | `[observed]` | Defer. |

## Added lessons: Naive RAG, GraphRAG, Agentic RAG (operator image, 2026-11-24)

The operator's comparison chart lists the key concepts of each pattern. Each concept maps to chunkgraph as follows. Tags as above.

| Concept (chart) | chunkgraph status | Evidence | Action |
|---|---|---|---|
| Document chunking, chunk overlap | PARTIAL. Documents are the unit; split only above a per-source Box-Cox hi, at paragraph bounds (R17, R19). No overlap. | `[observed]` | Overlap not tested. Test only if a question's answer spans a split. |
| Embeddings, vector search, cosine, top-k | HAVE. Dense arm (model2vec 256d, centred), exact cosine. | `[observed]` | No change. |
| Metadata filtering | HAVE. `source` prefix on `doc_id`; per-source fits; global aggregate filters by community. | `[observed]` | No change. |
| Prompt augmentation, grounded answers | HAVE. Citations limited to evidence set (`global_aggregate`). | `[observed]` | No change. |
| Entity extraction, S-P-O triples | PARTIAL. Deterministic entities (`entity_derive.py`); triples only as connector templates. LLM extraction banned. | `[observed]` | Row 5 applies. |
| Leiden clustering | GAP, see row 2b. | `[empirical:cited]` Traag 2019 | T3. |
| Local vs global search | HAVE. Walk (local), community aggregation (global). | `[observed]` | Route by question type; see routing row below. |
| Multi-hop reasoning | NOT TESTED. Walk exists; no bridging gold set. | `[observed]` absence | T4. |
| Query routing, adaptive RAG | PARTIAL. Routing is manual (hybrid for lookup, walk for thematic). `answer_kind` dispatch exists in the API but is explicit-phrase only (`global_aggregate` R-guards). | `[observed]` | Build a router only from measured rules (lesson 10). No learned router without an eval. |
| Query rewriting | ABSENT. Anchors are the raw query's lexical tokens. | `[observed]` | Candidate arm. Rewrite can drift from the question; gate it on T7. |
| Tool selection | HAVE. Closed set of named traversal primitives (`agentic-graph-walk` R1). | `[observed]` | No change. |
| Relevance grading | HAVE, with measured weakness. Cross-encoder CE_TAU 0.0 rejects 7 of 60 in-corpus questions and accepts 2 of 8 off-topic. | `[observed]` (`README.md`) | Score alone does not separate broad survey from off-topic. Keep as is; do not tune to the eval. |
| Corrective RAG (retry on bad grade) | ABSENT. Policy is reject: "there is no fallback" when no section passes. | `[observed]` | Rejected questions get no answer. Test T7: rewrite-and-retry on rejects. |
| Self-RAG (reflection tokens) | ABSENT. Requires a trained or prompted critic; the only judge is the same small model as the writer. | `[observed]` | Blocked by row 11 (R2 gate). |
| Iterative retrieval, ReAct loop | MEASURED NEGATIVE for routing. Router run: 14 steps, 26 chunks, `finish` never called, saturation flat from step 8. Replaced by Boltzmann sampling. | `[observed]` (`agentic-graph-walk/design.md` §1) | Do not reintroduce a model-driven ReAct loop for route choice. Iterative search capped at 3 is measured not better than hybrid. |
| Multi-source retrieval | HAVE. Brown, quotes, and wikitext in one graph, each tagged by source (R19–R21). | `[observed]` | No change. |
| Answer reflection | GAP. No critic separate from the writer. | `[observed]` | Row 11 applies. |
| Agent memory | ABSENT in chunkgraph. Memory lives in `agentic_kg_memory` / `context-graph` skills. | `[observed]` | Only the SME label-delta store (row 12) is planned here. |
| Graph DB (Neo4j) | Different engine. Postgres + Apache AGE for expansion only (`README.md`, AGE path). | `[observed]` | Engine choice is closed for shallow depth (`chunkgraph.py` CLOSED). |

Reading: the chart presents agentic patterns as additive. Here the one agentic loop that was built (ReAct-style routing) was measured to fail, and the failure was the stop signal, not model size. The next agentic candidates are corrective retry (T7) and query rewrite, both to be gated on measured reject recovery, not added by default.

## Open tests, in run order

**Status, 2026-11-24:** no test run yet. Operator is training an LLM on the GPU; no GPU work until training finishes. T1 is blocked: `section_graphrag.py:696` asserts the live BM25 build (`xpa`) was built from the current section graph, and it is not. Rebuild needed first (`ingest_arxiv_sparsevec.py`, GPU use unverified). T2, T3, T5 are CPU-only and not started. T4, T6, T7 need a generation or judge model and wait for the GPU.

The top item is the next work item. Each test is bounded to under 15 minutes. Each has a kill condition.

**T1. Hop axis is live (partition-variance rule 6b). Run first.**
- Method: on the live `xpa` build, take 20 queries. For each, compute the walked node set at hop 1 and at hop 3 with the same seed and anchors.
- Observation that separates the readings: `|set(hop1) XOR set(hop3)|` per query.
- Reading A, axis dead: difference is 0 on every query. Then the hop grid is measuring nothing. Fix the wiring before any sweep.
- Reading B, axis live but unhelpful: sets differ, scores match. Hops just do not add known items.
- Kill condition for the current claim "hops don't matter": a non-zero set difference that changes the top-k.

**T2. Polarity battery.**
- Method: 3 varied sentence pairs, each a positive and a negated form (e.g. "improves" / "does not improve", "reduces" / "does not reduce", "is effective" / "is never effective"). Tokenize each with `stoplist.tokenize`. Also count how many corpus tokens are negation tokens removed.
- Observation: identical token lists for any pair = defect confirmed on that pair.
- Kill condition: pairs differ after tokenization = no defect on that form.

**T3. Community connectivity audit.**
- Method: on the live partition, count communities whose induced subgraph is disconnected (networkx `is_connected` per community).
- Non-zero count = Leiden switch is justified (row 2b). Zero = Louvain stays.

**T4. Bridging gold set (multi-hop).**
- Method: a small set of questions whose answer needs two linked sections, with gold sections fixed by hand. Build it before any multi-hop claim.
- Until T4 exists, the multi-hop claim is NOT TESTED.

**T5. RRF vs Box-Cox z fusion.**
- Method: same queries, same candidate pools, both fusions, rank on known-item recall.
- Kill condition: one fusion wins on all three query types. Mixed result = keep both as routed arms.

**T6. Answer quality under R2.**
- Method: re-judge the 25 answered questions with a judge model different from the writer. Matched reader, judge, k across arms.
- Until then, "the subgraph adds nothing to answers" and "the subgraph helps answers" are both NOT TESTED.

**T7. Corrective retry on relevance rejects.**
- Method: the 60 in-corpus questions the cross-encoder rejects at CE_TAU 0.0 (7 of them). For each, rewrite the query once (same model, fixed prompt), re-run the global view, and count how many pass.
- Observation: recovered count out of 7, and whether the rewritten query's passing sections include the gold source section.
- Kill condition: zero recovered, or recovered sections that are not the gold source. Either way the policy stays reject.
- Warning: a rewrite that passes the gate by changing the question is a false recovery. Check against the gold section, not the pass flag.

## Not started, and why

- **LLM triple extraction (row 5).** Conflicts with the steering ban. Needs an amendment first.
- **Leiden switch.** Waits on T3.
- **PCST pruning, claim-level supersession, incremental re-cluster.** No observed failure in this repo. Build when one appears.

## Skill-side changes, not made in this pass

These need the tests above first. Editing a skill now would copy an unmeasured claim into the library.

- `kg_ontology`: already states the polarity rule. The rule is correct and this repo violates it (row 8). Add a pointer to the defect, not a new rule.
- `parallel-rrf-graph-rag-…`: add the lookup-vs-thematic split from the chunkgraph walk as a second corpus that agrees (0.48 vs 0.67). Cite the README stage B line.
- `gist-retriever`: mark the RRF-over-score-averaging rule as OPEN for chunkgraph until T5 runs.
- `agent-long-term-memory`: cite the R2 gap in row 11 as a worked example of a claim that fails its gate.

## Operator decisions needed

None blocking. T1 through T3 are under 15 minutes each and need no decision. T4 needs the operator to supply or approve the bridging questions, because the gold answers are judgments. Steering amendment for LLM extraction (row 5) is a separate decision and is not recommended now.
