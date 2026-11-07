# Apache AGE Retrieval Design

## Current PostgreSQL statement budget — 2026-11-01

Behavioral layer: permit up to 300 seconds for one PostgreSQL statement when request workload contention slows database execution, without extending the caller's request deadline.

- Both request connections set `statement_timeout` to `min(300000 ms, remaining monotonic request budget)` at the existing checkpoints.
- The API overall deadline continues to bound all retrieval and synthesis work. The Filter continues to pass its configured deadline (maximum 480 seconds) and allow 10 seconds for HTTP delivery.
- No change is made to the API or Filter overall timeout defaults, ranges, or delivery allowance.
- **Observed:** the previous 15-second statement cap canceled a graph request with PostgreSQL `canceling statement due to statement timeout`; the available runtime log is dated 2026-10-31 and does not identify the specific SQL statement.
- **Validation boundary:** source/spec consistency is locally checkable; live confirmation requires the API process at `192.168.3.122:8780`, which was unreachable during diagnosis.

This supersedes only the 15-second per-statement cap; historical AGE traversal measurements and SQL semantics remain in force.

## Current Open WebUI integration — 2026-10-28

Behavioral layer: deliver AGE and SQL traversal through the active Open WebUI Function without replacing its ID or duplicating the renderer.

- `src/owui_filter.py` is the sole source of the active `raxiv_graphrag` Function.
- The Filter's standard API endpoint remains port 8780; the deployed API must match the current source contract, including the image request field and PNG route.
- Final synthesis may retry once after `finish_reason=length`, excluding the provider that truncated; this fallback is limited to final synthesis and never accepts partial output.
- Live API check passed for the reported query: AGE, 20 evidence sections, image included, and HTTP 200 after a Reka-to-DeepInfra synthesis retry. The browser check on `192.168.3.18:8080` remains open because the available session is at sign-in.
- Its backend Valve defaults to AGE; SQL remains an explicit setting for matched operation and recovery.
- The Function sends and validates the selected backend, propagates the bounded API deadline, and retains aggregate handling and the shared evidence renderer.
- Deployment updates the existing Function row and preserves its activation, model association, user valves, and ID.
- Acceptance requires one AGE request through Dockerized Open WebUI and the AGE-backed API, with non-empty evidence, final answer, and synchronized visible output; a SQL-selected request must still validate SQL.

The earlier test cleanup removed the temporary AGE Function from Open WebUI and restored SQL-only behavior. This is the current corrective integration; the former identity uncertainty is closed by the live database record `raxiv_graphrag`.

## Current query-specific visual context — 2026-10-29

Behavioral layer: build one request-bound image that lets the model see the current question's live global community result and retrieval footprint in corpus context.

- `src/section_query_panel.py` owns UMAP panel rendering and the three stable example panels.
- The API renders the active question, relevance-scored accepted communities, seed and traversal sections, and the actual `global_answer` over the pinned release's stored UMAP coordinates and community labels.
- When history resolution changes the retrieval wording, the top panel displays both the user's submitted wording and the resolved retrieval wording.
- The request panel appears above the unchanged base UMAP and three example-query panels; no example panel is reused as a current-query result.
- `section_graphrag.agent_answer` sends this exact generated PNG to final synthesis only. The final prompt distinguishes live query context from the illustrative examples and keeps source sections as the only factual evidence.
- The API stores the request image under an unpredictable token with bounded expiry and returns that token. Open WebUI uses it to display the same PNG; expired tokens return 404.
- If the relevance gate rejects the query, the image labels that result without highlighting any community as an answer.
- The default image toggle remains on; text-only requests create no image, while an enabled request fails visibly if map generation or multimodal synthesis fails.

The 2026-10-28 static-only handoff was disproved by source inspection: the image was always `.tmp/sections_xpa_queries_community_map.png`, and its synthesis prompt explicitly said it did not show the active question. That decision is superseded; the static map remains only the global context and bottom examples.

## Current serving integrity and request contracts — 2026-10-26

Behavioral layer: protect artifact identity first, then publish one compatible graph/BM25 release, reuse immutable request resources, bound database statements, validate response variants, and compare retrieval quality on the pinned release.

- Existing precedent: `arxiv_community_map.fingerprint` hashes ordered source text; extend it or its caller so section artifacts bind ordered `(doc_id, section_idx, text)` keys and build parameters. Do not accept row count as cache identity.
- The graph database is the release authority because the graph and BM25 databases cannot share a transaction. Keep candidate rows addressable by explicit build ID, publish BM25 completeness first, then switch one graph-database release record in a transaction. API handlers resolve that record once and pass both IDs through retrieval.
- Keep the prior release available until the candidate is complete. Existing `live` flags remain for builders and reconciliation; API code must not independently select each database's newest live generation.
- Split immutable model/tokenizer/vocabulary/section-key resources from `SectionGraph` request state. Cache immutable resources by release and model identity; never cache connections, selected terms, embedding column, or question data.
- Set session-local statement timeout on both request connections and check the existing monotonic deadline at stage boundaries. A PostgreSQL timeout only bounds one statement; CPU work still needs boundary checks.
- Give `/agent` an explicit validated response shape for both graph retrieval and durable aggregate handling, preserving `graph_backend` requirements for retrieval only.
- Reuse current blind-comparison artifacts/tools for a three-question, two-arm matched comparison. Pin source release, model, prompt, and evidence budget; report source-section recall apart from judged answer quality and keep the experiment within 15 minutes.

Implemented: `sect_serving_release` in the graph database is the serving commit point. The BM25 worker validates its candidate generation, rechecks the source graph, then advances the release pointer; `/search`, `/section`, and `/agent` resolve and pass explicit build IDs. Existing local `live` flags remain available to build tooling.

Superseded 2026-11-01: the 15-second per-statement cap is replaced by the 300-second cap documented at the top of this design. The remaining request deadline still bounds each statement. Immutable model and tokenizer objects remain cached; connections, ranking state, and community-term state remain request-local.

Open verification: database-backed publish/race cases, query-timeout classification, both response variants through the Open WebUI Filter, resource-cache concurrency, and the three-question matched retrieval/answer comparison. The release pointer covers the primary search, section, and agent endpoints; community listing routes still use their existing live-build reads.

## Sphinx-Needs architecture view — 2026-10-26

Sphinx sources live in the isolated `docs/sphinx/` project because the repository had no Sphinx entrypoint; the linked HTML site is rendered to `docs/diagrams/`. Sphinx-Needs components and `needflow` express build-time and request-time handoffs; the companion class-style view names each component's data and operations. Keep the relational store, BM25 store, AGE traversal, visual context handoff, and synthesis as distinct responsibilities. The unified Filter is `src/owui_filter.py` and selects the traversal backend through one Valve.

## Current timeout repair — 2026-10-25

Behavioral layer: retain AGE Cypher and retrieval breadth; align indexed traversal, request deadlines, and final synthesis with measured workload needs.

- The API process on port 8780 started 2026-10-23 and its OpenAPI schema lacks `graph_backend` and `answer_kind`; it is stale relative to the committed source.
- A fresh instance of the current source on port 8782 reports both request fields and serves build 1163 / BM25 build 3.
- Docker matched-control request, same question/model/k/hops/queries: AGE retrieval stage was 57.19 seconds and exhausted a 120-second request before the agent call; SQL retrieval was 5.36 seconds and returned HTTP 200 with four evidence records and a nonempty answer in 97.3 seconds.
- `ANALYZE` completed for both labels in 6.6 seconds but did not close the issue: AGE retrieval remained 49.11 seconds and the same 120-second request returned 504. The analyzed run still scanned 1,613,828 relationship tuples and did not use `section_ord_idx`.
- Property-only and ID-anchored undirected Cypher exceeded the 15-second query gate. The directional Cypher fix now matches SQL for three live seeds in 7.766 seconds; the patched function rerun completed in 7.766 seconds, and the varied parity test passes all three fixtures.
- Full AGE Function limits (k=3, hops=3, queries=3, per_query=18): Docker request expired at 180 seconds in agent search; the same request completed traversal in 206.86 seconds under the supported 480-second deadline, then failed synthesis because the source still capped output at 2,048 tokens while the rendered G22 contract allows 4,096.
- **Passed:** AGE Function deadline propagation plus the 4,096-token G22 synthesis limit returned Docker `/agent` HTTP 200 in 155.38 seconds at full Function limits, with 75 evidence sections and a 10,523-character final answer.
- The stats-only, ID-anchor-only, and undirected-traversal hypotheses are superseded by measured failures. Do not ship SQL fallback or silently lower retrieval coverage.

Sprawl review: nothing to collapse.

Earlier status and the three-seed parity result are preserved in [superseded_2026-10-25.md](superseded_2026-10-25.md); the 2026-10-25 timeout evidence supersedes the earlier claim that latency was only an operational risk.

## Pipeline

`PG18 + pgvector image -> AGE extension -> server-side CSV staging -> AGE COPY-based graph loader -> API backend selection -> SQL or Cypher neighbors -> unchanged ranking/evidence/synthesis -> matching Open WebUI Function`

## Owned data and boundaries

- `sect_build`, `sect_node`, and `sect_edge` are the authoritative relational build and remain the source of truth.
- `arxiv_section_<build_id>` stores Section vertices keyed by build ID and ordinal, undirected SIMILAR_TO relationships, and a GraphBuild completion marker.
- AGE handles neighbor expansion only; exact pgvector scans, BM25, section metadata, community records, and answer generation keep their current owners.
- The `node.attrs` JSONB fields in the general ChunkGraph schema feed term-frequency and metadata consumers; they are not the active `/agent` section adjacency representation. Do not migrate them in this feature.
- `src/owui_filter.py` calls `/agent`, selects SQL or AGE, and verifies the reported backend; it does not query JSONB.

## Structure

- `Dockerfile.pg-age` installs AGE 1.7.0 into the PostgreSQL 18 pgvector 0.8.1 base.
- `sql/002_age.sql` handles empty-volume initialization; runtime initialization handles the existing database.
- `age_graph.py` owns graph creation, server-side CSV staging/loading, Cypher execution, graph marker validation, bounded backfill, and neighbors. The image provides a PostgreSQL-writable `/tmp/age` directory; server-side `COPY` reads authoritative relational rows there, and a fixed `rm` command removes only internally named staging files.
- `section_store.py` creates the graph in the same transaction as the source snapshot and exposes an explicit backfill command.
- `SectionGraph` routes only neighbors by `graph_backend`; `AgentRequest` defaults to `sql` and reports the selected backend.

## Behavioral decisions

- Build IDs are the graph identity and are converted only into a fixed-prefix identifier after positive-integer validation.
- The graph name and dollar-quoted Cypher source are internal SQL constants; Cypher data values use the third argument as an AGE parameter map. Snapshot data uses AGE's `load_labels_from_file` and `load_edges_from_file` COPY-based loader.
- AGE setup runs inside a savepoint, restores the caller's `search_path` on success, and rolls back its setup on failure.
- SQL remains the default and a parity/reference route; AGE errors never select SQL implicitly.
- Build and backfill export positive vertex IDs (`ordinal + 1`) and edge CSV rows from the authoritative relational rows with server-side `COPY`, then invoke AGE's file loader inside the source transaction. Remove staged files after use and publish the completion marker only after loaded counts match.
- Server-side `COPY` and AGE's loader keep the full edge table out of client memory; do not restore a whole-build `fetchall()` path or per-edge endpoint matching during snapshot creation.
- Runtime checks compare the graph marker with the live relational build. A full graph cardinality scan must not run on each retrieval; one-time backfill validation compares stored counts before use.

## Gate order

1. Build the pinned image and inspect extensions in a disposable container.
2. Exercise parameterized Cypher and property/index syntax there.
3. Run three small parity shapes and API/Function contract checks. **Passed**; 32 section-store tests and 78 API/Function tests passed on disposable PostgreSQL.
4. Verify bulk-loader scaling and nullable scores. **Passed**; 81,473 vertices plus 10,000 edges loaded with exact counts, null scores preserved, and staging files removed in 4.25 seconds. Per-edge Cypher matching exceeded three minutes for the same 10,000-edge shape and was stopped.
5. Save the complete independent database archive on H: and restore the AGE source tables. **Passed for feature scope**; archive is 39 files / 7.35 GB and build 1163 counts match. A full restore of unrelated tables remains unverified because index recreation exceeded the 15-minute test bound.
6. Recreate PostgreSQL on the existing volume, then backfill live build 1163 with the AGE bulk loader. **Passed**; image healthy, `/tmp/age` is postgres-owned, and the live pointer stayed on build 1163.
7. Verify live graph counts, SQL parity, and API/Function contracts. **Passed**; graph has 81,473 vertices, 1,613,828 relationships, one matching completion marker, and empty staging directory. Three live seeds returned identical SQL and AGE neighbors (10 each). API backend selection/error and both Function contracts passed. Hosted Open WebUI execution was not part of this source-code task.

Production backfill is complete. Full restore of unrelated tables remains unverified; the tested archive and focused section-table restore cover the AGE source data.
