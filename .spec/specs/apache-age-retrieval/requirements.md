---
description: "Build-scoped Apache AGE traversal for arXiv section retrieval"
import: []
---

## Current PostgreSQL statement budget — 2026-11-01

Behavioral layer: allow slow PostgreSQL statements to complete under GPU or database contention while preserving the request's overall deadline.

- Each `/agent` PostgreSQL statement SHALL have a timeout of `min(300 seconds, remaining request time)` on both graph and BM25 connections.
- Statement timeout SHALL be refreshed at existing request checkpoints; the monotonic request deadline remains authoritative.
- No per-statement timeout SHALL be shorter than 300 seconds solely because of the former 15-second cap.
- The Open WebUI Filter's API timeout and the API's overall request-timeout range SHALL remain unchanged by this change.
- **Observed:** the API currently applies `min(15 seconds, remaining request time)`; a PostgreSQL cancellation is returned to Open WebUI as HTTP 504. The Filter already permits an API budget up to 480 seconds and gives the HTTP request 10 additional seconds.
- **Acceptance:** source and rendered contract agree on the 300-second cap and request-deadline bound. Runtime verification remains pending because the configured API host was unreachable from the development session.

This supersedes the 15-second statement cap recorded in the 2026-10-26 serving contract and 2026-10-25 AGE latency repair; those historical measurements remain relevant to traversal performance, not the chosen statement timeout.

## Current truncated-synthesis recovery — 2026-10-28

Behavioral layer: complete final answers when one OpenRouter provider truncates despite the requested output allowance.

- Final synthesis SHALL continue to request 4,096 completion tokens and SHALL never accept partial content.
- WHEN final synthesis returns `finish_reason=length` and identifies its provider, THEN retry the same prompt and image once with that provider excluded from OpenRouter routing.
- IF the alternate provider also truncates or cannot complete, THEN fail visibly with the model/provider failure; partial text SHALL NOT be returned as a completed answer.
- Agent actions and community summaries SHALL keep their current retry behavior.
- **Observed:** the failed Qwen 3.6 27B synthesis stopped at 1,024 completion tokens on an OpenRouter provider; a bounded 4,096-token control on the same model completed 1,772 tokens through DeepInfra.
- **Passed:** the exact live question reached final synthesis with AGE, 20 evidence sections, and the image enabled. Reka stopped at 4,096 tokens; the same prompt and image retried with Reka excluded, then DeepInfra returned `finish_reason=stop` at 2,269 tokens. `/agent` returned HTTP 200 with `graph_backend=age`, `community_map_available=true`, and `community_map_included=true` in 320.42 seconds.
- **Open:** the real Open WebUI browser at `192.168.3.18:8080` displays its sign-in page in the available browser session, so final chat rendering at that host is not yet verified.

## Current API deployment correction — 2026-10-28

Behavioral layer: serve the current unified Open WebUI Filter contract from its configured API address.

- The Filter's documented default API address SHALL remain `http://192.168.3.122:8780`.
- The API source SHALL expose `AgentRequest.include_community_map`, the static base route `GET /community-map.png`, and the request-specific `GET /community-map/{token}.png` route.
- A stale API process SHALL NOT be treated as a successful deployment merely because `/openapi.json` or `/health` responds; verify the map request field and image route contract.
- **Historical, 2026-10-28:** `/health` returned HTTP 200 and `/community-map.png` returned `image/png` (4,621,966 bytes); that deployment predates request-specific map tokens.
- **Open:** a full image-enabled chat remains gated by successful model synthesis. The preceding request reached AGE retrieval but OpenRouter returned HTTP 429.

## Current final-synthesis source bound — 2026-10-27

Behavioral layer: keep source passages visible in Open WebUI while bounding each passage sent to final model synthesis.

- **Observed:** the live AGE Filter produced `finish_reason=length` with 6,000-character source blocks at both 4,096 and 8,192 completion tokens. Synthetic controls completed with 2 sources at 6,000 characters each, 7 sources at 1,200 and 2,000 characters each, 20 sources at 1,200 characters, and 56 sources at 1,200 characters; 7 sources at 6,000 and 56 sources at 2,000 characters were truncated.
- Final synthesis SHALL share a 14,000-character source budget across its sections, with a 1,200-character floor and 6,000-character ceiling per section, and SHALL mark every cut in the prompt. Agent READ context retains its 6,000-character limit.
- The API report and Open WebUI passage rendering SHALL retain the full retrieved text up to the configured `max_chars`; the synthesis source budget applies only to the final model prompt.
- Final synthesis SHALL retain its 4,096-token completion allowance; agent actions and community summaries SHALL retain their existing 1,024-token allowance and shared monotonic request deadline.
- Acceptance requires a live AGE Filter request to return HTTP 200, report `graph_backend=age`, include evidence and a nonempty final answer, and render synchronized source passages in Open WebUI output. Synthetic prompts at 2 sources/6,000 characters, 7 sources/2,000 characters, and 56 sources/1,200 characters SHALL complete within 15 seconds each.

Supersedes the attempted 8,192-token increase; identical truncation at the larger cap showed output tokens were not the root cause. The source-size controls identify long per-section prompt blocks as the discriminating input.

## Current serving integrity and request contracts — 2026-10-26

Behavioral layer: make the graph/BM25 release, request resources, database budget, and `/agent` response variants explicit and verifiable.

- Every reused section vector, sparse matrix, edge list, and map state SHALL identify the ordered source section keys and text plus the build/model/tokenizer settings that produced it; matching row counts alone SHALL NOT establish cache identity.
- The graph database SHALL own one serving-release record that pins a complete section/AGE build and a complete BM25 generation. A candidate release SHALL replace the current release only after all referenced artifacts are ready and source IDs match.
- A failed or interrupted candidate build SHALL leave the prior serving-release record and both referenced generations available to requests.
- Each `/agent` request SHALL resolve one serving-release record and use its explicit graph and BM25 IDs for the full request.
- Immutable retrieval resources MAY be cached by serving-release and model identity; database connections and all question-specific or mutable search state SHALL remain request-local.
- Each `/agent` database connection SHALL apply a request-scoped PostgreSQL statement timeout bounded by the request budget; the monotonic deadline SHALL also be checked between retrieval stages.
- `/agent` SHALL declare and validate distinct graph-retrieval and aggregate-job response variants. Only graph-retrieval responses require `graph_backend` and evidence records.
- A three-question matched comparison SHALL compare graph-assisted retrieval with plain hybrid retrieval on one pinned release and equal model/evidence budgets before any retrieval simplification is adopted; answer quality and source-section recall SHALL be reported separately.

The current compatibility boundary retains existing graph and BM25 `live` flags for build tooling. The serving-release record is the sole API routing authority.

## Current Open WebUI deployment — 2026-10-28

Behavioral layer: add AGE retrieval to the active Open WebUI Function while preserving its deployment identity and SQL option.

- The existing `raxiv_graphrag` Function remains active and model-specific.
- One unified Filter SHALL support `graph_backend=age` and `graph_backend=sql`; AGE is the default and SQL remains an explicit operator-selected option.
- The unified Filter SHALL retain AGE deadline propagation, aggregate-job handling, response checks, evidence rendering, and synchronized client output.
- When `include_community_map` is enabled, the Filter SHALL request a request-specific UMAP with the submitted question, accepted global communities, retrieved sections, and actual global community summary above the three preserved example panels; final synthesis and the visible response SHALL receive the identical image.
- If conversation history changes the retrieval wording, the image SHALL label the submitted and resolved queries separately.
- The answer prompt SHALL identify the top panel as the active query's global result, the lower panels as examples, and retrieved source sections as the only factual evidence.
- If the map is enabled but unavailable or rejected by the selected model, `/agent` SHALL fail visibly instead of reporting image-grounded synthesis.
- The AGE deployment SHALL be validated through the active Dockerized Open WebUI Function and PostgreSQL/AGE-backed API before being reported as live.

This supersedes the 2026-10-26 deployment-identity uncertainty: the live OWUI database shows active Function ID `raxiv_graphrag`; the separate AGE Function was temporarily imported for a test and removed afterward.

## Current request-specific community-map context — 2026-10-29

Behavioral layer: show the live question's global community result and graph footprint in the same image sent to final synthesis and displayed in Open WebUI.

- `src/section_query_panel.py` renders a per-request top panel over the pinned build's UMAP coordinates and community labels, then appends the unchanged three-example map.
- The top panel carries the submitted question, accepted global communities, scored sections, retrieved seeds/neighbours, and the actual `global_answer`; a rewritten retrieval query is labeled separately.
- `src/section_graphrag.py` sends that exact generated PNG only to final synthesis; the prompt identifies the live panel and limits factual claims to retrieved source sections.
- `/agent` returns an opaque image token. The unified Filter uses it to embed the same PNG from the API; tokens expire after two hours and the API retains at most 100 request maps.
- A rejected question is labeled and has no global-community highlights. `include_community_map=false` creates and sends no request map.
- Validation must cover varied accepted/rejected results, identical synthesis/display image identity, token expiry/path bounds, and a live Open WebUI request before deployment is reported complete.

The former static-only behavior and its orientation-only prompt are superseded by the user's 2026-10-29 requirement; prior wording is preserved in [superseded_2026-10-29.md](superseded_2026-10-29.md).

## Current architecture documentation — 2026-10-26

Behavioral layer: document the source-backed Markdown build path and AGE-backed Open WebUI retrieval path in a buildable Sphinx-Needs view.

- The Sphinx page SHALL show the Markdown-to-section-build steps, the relational PostgreSQL and AGE graph boundary, the unified Open WebUI Filter, and the `/agent` API handoffs.
- The diagram SHALL distinguish AGE neighbor traversal from dense/BM25 ranking, relational metadata, and model synthesis.
- The deployment SHALL retain active Function ID `raxiv_graphrag` while adding AGE selection and preserving SQL selection in the same Function.
- The Sphinx documentation SHALL build with the repository's documented docs dependencies into `docs/diagrams/` and SHALL be linked from the README.

## Current AGE latency repair — 2026-10-25

Behavioral layer: preserve Cypher neighbor semantics while repairing AGE traversal latency on the active graph.

- Observed on live build 1163: `Section` and `SIMILAR_TO` AGE label tables had no `last_analyze` timestamp.
- Observed on the same Docker-backed `/agent` request: AGE retrieval took 57.19 seconds; SQL retrieval took 5.36 seconds. The SQL control returned HTTP 200 with four evidence records and a nonempty answer in 97.3 seconds.
- Rejected hypothesis: missing planner statistics were the whole cause. After `ANALYZE`, AGE retrieval still took 49.11 seconds and the 120-second request still timed out. `pg_stat_user_indexes` showed zero scans on `section_ord_idx` and one `SIMILAR_TO_start_id_idx` scan reading 1,613,828 tuples.
- Rejected hypothesis: ID anchoring alone avoids the relationship scan. The ID-anchored undirected Cypher probe still exceeded a 15-second statement timeout.
- Confirmed repair: separate outgoing and incoming ID-anchored Cypher branches preserve SQL results; the live three-seed query took 7.766 seconds after `ANALYZE`, below the 15-second gate. The existing three varied graph parity cases pass (3 passed, 29 deselected).
- When AGE bulk loading finishes, the builder SHALL analyze the `Section` and `SIMILAR_TO` label tables before publishing the graph completion marker.
- Existing AGE graphs SHALL be analyzed once before they are accepted for the latency regression.
- AGE neighbor expansion SHALL anchor requested seeds by AGE graph ID and split outgoing/incoming Cypher traversal so the endpoint indexes can bound relationship reads.
- The same three-seed AGE neighbor query SHALL match SQL fields and ordering and complete within 15 seconds on build 1163. **Passed:** 7.766 seconds for seeds 0, 100, and 50000, five neighbors each.
- The system SHALL analyze the `Section` and `SIMILAR_TO` labels before writing the graph completion marker. **Implemented; live labels analyzed.**
- **Passed:** the patched current source is live on port 8780; a Docker `/agent` request using the full AGE Function limits returned HTTP 200 in 155.38 seconds with `graph_backend=age`, 75 evidence sections, and a 10,523-character final answer.
- The AGE Function SHALL pass its configured timeout to the API, capped at the API's supported 480 seconds, and its HTTP client budget SHALL exceed the API budget by 10 seconds.
- **Passed:** the full AGE Function retrieval limits returned HTTP 200 with AGE reported, evidence, and a nonempty final answer under the propagated 480-second API deadline.
- Observed full-limit Docker run: the 180-second API deadline expired during the third agent search round; with 480 seconds, traversal completed in 206.86 seconds and 75 sections, but final synthesis returned `finish_reason=length` at 2,048 tokens and the API correctly returned HTTP 502.
- **Implemented and verified:** propagate the configured API deadline through the AGE Function and honor the rendered G22 contract's 4,096-token final synthesis allowance; retrieval breadth and section evidence stayed unchanged.

The directional traversal repair closes the neighbor latency gate. The full-limit end-to-end gate is closed by the Docker-backed HTTP 200 result above; retrieval breadth and evidence caps were preserved.

***definitions***

- :SectionBuild: is one published arXiv section snapshot with stable ordinal IDs and typed relational source rows.
- :AgeGraph: is the AGE representation of one SectionBuild's similarity edges and graph metadata.
- :SqlTraversal: is the existing relational neighbor expansion and default retrieval backend.
- :AgeTraversal: is Cypher neighbor expansion selected explicitly by the request.
- :UnifiedFunction: is the active Open WebUI Function that selects SQL or AGE traversal through one backend setting.
- :PayloadJsonb: is non-topological data used by existing consumers for terms, lengths, sources, diagnostics, or payloads.

***implementation reqs***

- The PostgreSQL image must retain PostgreSQL 18 and pgvector 0.8.1 and add pinned Apache AGE 1.7.0.
- Each :AgeGraph: must be named from its positive SectionBuild ID and contain one Section vertex per ordinal plus each undirected SIMILAR_TO edge.
- Graph names and internal Cypher source must be SQL constants; Cypher values must use the third `cypher` argument as an AGE parameter map. Bulk graph snapshots must export relational rows with server-side `COPY` and use AGE's CSV loader rather than per-edge endpoint matching in Cypher.
- AGE setup must restore the caller transaction's `search_path` after each successful operation and roll back its setup on failure.
- Exact dense/sparse ranking, BM25, section text, communities, and response synthesis remain relational.
- Existing :PayloadJsonb: fields remain until active callers are proven obsolete; this feature moves section graph expansion into AGE.
- The API must report the backend actually used; explicit AGE selection must fail closed when the matching graph is unavailable.
- The source build and its new :AgeGraph: must commit together before the live pointer changes.
- Backfill must export relational edges with server-side COPY and must not materialize the live edge table in client memory.
- Staged CSV input must be written under the PostgreSQL server's `/tmp/age` directory, use positive stable IDs (`ordinal + 1`), preserve nullable edge scores, and be removed after the graph transaction ends.

***test reqs***

- A disposable container must expose vector 0.8.1 and AGE 1.7.0 and complete parameterized Cypher create, match, and traversal operations.
- On a disposable graph with 81,473 vertices, AGE's file loader must load a 10,000-edge batch within the 15-minute test bound; loaded counts and nullable scores must match the source rows. Traversal semantics are checked on three small varied graphs so scale loading and retrieval behavior remain separate gates.
- At least three varied graphs must compare SQL and AGE neighbors, ties, exclusions, scores, ordering, and per-seed caps.
- API tests must cover SQL default, explicit AGE, missing graph failure, and reported backend.
- The unified Function must preserve its renderer contract and require confirmation of the selected backend.
- Request-map validation must include multiple accepted communities, an empty global summary, and a rejected query; synthesis and Open WebUI must resolve the same PNG token, while unknown/expired tokens return 404.
- Live backfill is a production migration and must follow all synthetic gates plus a verified independent database backup.

***functional specs***

- When a :SectionBuild: is persisted, the system must create its :AgeGraph: transactionally before publishing the live pointer.
  - Given graph creation fails, then the prior live relational build and its graph remain queryable.
- When a request selects :SqlTraversal:, the API must use relational neighbors and report `sql`.
  - Given no backend is supplied, then `sql` remains the default.
- When a request selects :AgeTraversal:, the API must use the matching :AgeGraph: and report `age`.
  - Given the graph is missing or mismatched, then the request fails explicitly without SQL fallback.
- When an existing :SectionBuild: is backfilled, the system must build its :AgeGraph: without changing the live pointer.
- When either Open WebUI Function runs, it must call the same API and keep the selected model and response renderer contract.
  - Given the unified Function receives a report for a different backend than requested, then it raises before model generation.
- When the legacy Function is used, it must remain an unchanged SQL-path reference; it does not itself query JSONB.
- When a field in :PayloadJsonb: has no graph-traversal role, the AGE migration must leave that field and its current consumers intact.
