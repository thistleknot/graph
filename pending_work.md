<!-- NO GOVERNING SPEC. Basis: operator instruction 2026-12-01 ("mark the embedding update as a todo for another time ... I just don't want to lose track of the task. I think we should have a pending_work.md"). Not a spec: the working list of deferred items. No incumbent found for a deferred-work list (checked handoff.md, playbook.md, plan.md, .todo/todos.db). -->

# Pending work

Current disposition (2026-12-01): three items are parked, two of them on the GPU, and two lists with no GPU need follow them: the open ends of the certified-definitions feature built the same day, and the harness loose ends. Nothing in the parked items is started. New items go on top. A finished item moves to CLOSED with its evidence and is never deleted.

An item leaves this list only when its resume check passes. Each item gives: the intent in the operator's words, why it is parked, what is known and where that came from, the order of the bounded steps, and what a changed definition invalidates.

## PARKED (item 1 needs the GPU; item 3 does not)

### 1. Move the graph's dense embeddings from MiniLM to embeddinggemma-2:270m

- **Intent (operator, 2026-12-01):** "update our embeddings to use embeddinggemma-2:270m".
- **Order (operator, 2026-12-01: "defer the embedding switch until the very end. I will have that gpu vram available for you then."):** do this LAST, after every other item in this file. The operator frees the GPU VRAM at that point; until then it stays parked.
- **Today:** the graph's dense space is all-MiniLM-L6-v2, 384 dimensions. Encoder `encode_minilm` is in `src/arxiv_community_map.py`; the query side is `src/arxiv_rag_api.py`; ingest is `src/arxiv_graph_service.py`; sections use `src/section_embed.py` and `src/section_store.py`. The auto-ontology layer in `.tmp/auto-ontology` already uses embeddinggemma-2:270m at 768 dimensions in its own database, so nothing changes there.
- **Measured 2026-12-01** (one session, GPU shared with another consumer, so read these as pessimistic):

  ```
  embeddinggemma-2:270m through Ollama /api/embed, warm
    1,300-char texts, batch 16     0.40 s per text
    real chunks, batch 8           did not finish in 12 s (more than 1.5 s per chunk)
    num_ctx=8192 override          still timed out at 20 s
    residency                      362 MB, fully in VRAM, context 49,152 (CPU offload ruled out)
  real chunk length, 56,310 cached chunks: p50 2,579  mean 3,928  p99 19,314 characters
  ```

  Lower bounds from those: 20,000 chunks at least 8.3 h; 56,310 chunks at least 23 h. The cause of the slowness is unresolved.
- **Baseline to beat** (`src/arxiv_community_map.py` notes A1 and A10; harness `src/diag_dense_arms.py`). rec@50 is the share of 200 one-sentence queries whose true chunk ranks in the top 50 of 20,000 chunks under exact cosine:

  ```
  MiniLM windowed (live)        0.720
  MiniLM first 256 tokens       0.590
  MiniLM 512 tokens             0.685   (not separated from windowed)
  jina via model2vec            0.240
  embeddinggemma                NOT TESTED
  ```

- **Open questions:** (a) does the model need its task prefixes for query and document, untested; (b) does Ollama cut long chunks at the loaded context, untested; (c) would in-process encoding instead of Ollama fix the speed, untested; (d) the one-model argument: a single embedding model across the graph and auto-ontology retrieval, which would justify the switch without a recall win if the operator accepts it.
- **Steps, each under 15 minutes:**
  1. **DONE (2026-12-14):** Throughput on idle GPU resolved (`.tmp/bench_embeddinggemma.py`). Overriding `options.num_ctx` (`8192` / `2048`) caused `9.09s–9.83s` for 8 real chunks (`1.14–1.23s/chunk`), whereas leaving `num_ctx=None` (default `49,152` ctx) ran 8 chunks in `1.08s` (`0.13s/chunk`).
  2. **DONE (2026-12-14):** Paired smoke on 1,000 chunks (`200` true + `800` distractors, `200` queries, `num_ctx=None`):
     - `MiniLM-windowed` (`67.8s`): `rec@1=0.655`, `rec@10=0.835`, `rec@50=0.910`, `mean_rank=24.05`, `median_rank=1.0`
     - `embeddinggemma-2:270m` raw (`188.1s`): `rec@1=0.685`, `rec@10=0.840`, `rec@50=0.935`, `mean_rank=15.895`, `median_rank=1.0`
     - `embeddinggemma-2:270m` prefixed (`title: none | text: ` / `task: search result | query: `, `229.5s`): `rec@1=0.735`, `rec@10=0.885`, `rec@50=0.940`, `mean_rank=13.30`, `median_rank=1.0`
     `embeddinggemma-2:270m` (prefixed) beats `MiniLM-windowed` on every metric (`+0.080` rec@1, `+0.050` rec@10, `+0.030` rec@50, `45%` lower mean rank). Model unloaded after run.
  3. **DONE (2026-12-14, operator pivoted to `nomic-embed-text:latest` 192d):** Built SQLite-checkpointed encoder (`src/embed_chunks.py`) + 0-token deterministic watchdog (`src/embed_watchdog.py`), embedded all `81,473` sections to `.tmp/arxiv_emb_nomic192.npy`, rebuilt the section map (`src/section_map.py`, `983,132` dense edges, `980,170` sparse edges, `1,832,371` fused edges, `481` communities, `seed-ARI 0.918` PASS), and persisted live build `3949` (`xpa`, `nomic-embed-text:latest`, `dim=192`, AGE graph) to Postgres (`src/section_store.py`).
  4. **OPEN (cutover to build `3949`):** `sect_serving_release` still points to build `1163` (`arxiv_sect_bpe`, `2`) so the live API stays consistent until BM25 `arxiv_sect_bpe`, community summaries/Dunning terms, and entities (`--entities`) are refreshed for build `3949` and `sect_serving_release` is published.
- **If the definition changes (it will):** dense edges, fusion, communities, UMAP and the query encoder were all built on the MiniLM space. Restart at the dense stage, mark everything after it NOT TESTED, and invalidate the embedding, state and kNN caches (they are keyed by row count and a `_win` suffix, not by model). Pause the community work in progress (Leiden over the fused edges) until the space is settled.

### 3. Answer a question with a certified domain term through a live model

- **Intent (operator, 2026-12-01):** persistence plus one read-only call in `section_graphrag.py`, so a human-certified term definition reaches the answer.
- **Parked because:** it is the end-to-end run and nobody has done it: it needs a certified *domain* term, an API instance with `AUTO_ONTOLOGY_DSN` set and the flag on, and OpenRouter spend. The final answer model is hosted (`google/gemini-2.5-flash-lite` by default, key from `OPENROUTER_API_KEY`), so the model call does not need the GPU; I said it did on 2026-12-01 and had not checked. Whether the API's own startup models (cross-encoder, MiniLM) want the GPU is unknown. The live API at `192.168.3.122:8780` returned nothing on `/health` within 6 s on 2026-12-01. The code path is built and unit-tested; no live answer has used it.
- **Known:** the store holds 10 terms, all about the database schema ("Section Community", "Section Entity Mention", ...), and none is certified. A question about arXiv content matches none of them, so the stage returns an empty block until someone certifies a domain term. Answer quality with the stage on is NOT TESTED.
- **Steps:** certify one real domain term through the auto-ontology service; ask a question that uses it with `certified_terms=True`; compare the answer with and without the block, and check the model used the certified meaning.
- **2026-12-14 check:** Temporarily certified `Agent memory` (`b1a0c575-9ef2-4482-aaa5-5757103bd265`), launched API on `127.0.0.1:8781` with `AUTO_ONTOLOGY_DSN` (`/health` OK), and tested `/agent` end-to-end:
  - Hosted OpenRouter run (6/6 calls): retrieval succeeded, synthesis returned HTTP `502` (`401: Unauthorized`, no `OPENROUTER_API_KEY`).
  - Local Ollama `ollama/gemma-4-e4b-it-128k:latest` run: completed Q1 (`flag=off` `200`, `186.2s`, `rows=None`, `phrase=False`; `flag=on` `200`, `178.2s`, `rows=[{'id': 'b1a0c575-9ef2-4482-aaa5-5757103bd265', 'name': 'Agent memory'}]`, `phrase=False`), then stopped before exceeding the 15-min test bound (~18 min ETA for all 6 calls). A 17s 1-call `answer_prompt` probe on Q2 confirmed `RAW_HAS_PHRASE=False`, `FILTERED_HAS_PHRASE=False`, and `REPORT={'kept_claims': 3, 'dropped_uncited': 0, 'dropped_foreign': 0, 'dropped_unentailed': 0, 'verifier_errors': 0}` — ruling out grounding-filter stripping and showing `gemma-4-e4b-it-128k` itself omitted `"process restart"` in favor of cited paper wording (findings recorded in `.spec/specs/certified-term-definitions/design.md`). Stopped `8781`, reverted `Agent memory` to `description_certified=false`, and unloaded Ollama model.

## NO GPU NEEDED: open ends of the certified-definitions feature (spec `.spec/specs/certified-term-definitions`)

- Built 2026-12-01: store grant, persistence proof, matching, prompt block, the flag on `answer` and `agent_answer`, the `/agent` request field and report rows, and the Open WebUI `certified_terms` Valve; 11 new tests. Off by default everywhere.
- **Not deployed:** it takes effect only after the live API process (`192.168.3.122:8780`) is restarted with `AUTO_ONTOLOGY_DSN` set and the hosted Function is re-synced from `src/owui_filter.py`. Neither was done. `src/uploaded.py`, the older copy of the Function, was left unchanged.
- Fixed 2026-12-14: `tests/test_owui_filter.py` (`68 passed, 3 skipped in 0.68s`) and `tests/test_arxiv_rag_api.py` (`40 passed in 30.88s` on `F:\Python\mcp\graph\Scripts\python.exe` after installing `ollama==0.6.5`, clearing `sect_serving_release` in the fixture, updating `FakeConnection`/`Connection` mocks with `fetchone()`, updating monkeypatch arity and OpenAPI route expectations, hardening `src/arxiv_rag_api.py` (`section_ep` `RuntimeError -> 503`, `agent_ep` map check before DB connects, `search_ep` forwarding `exc` in 503 detail), and adding tests for `section_ep`/mismatch 503s and `has_new_arxiv_store=True`).
- `AUTO_ONTOLOGY_DSN` must name the `auto_ontology` database through the read-only role `auto_ontology_ro` (which now holds `SELECT` on `public.term`). The password lives in `.tmp/auto-ontology/.env`; it is not written anywhere in this repo.
- The auto-ontology service is stopped. It was started only for the persistence proof. Running it long-lived (the plan says `W:\venvs\auto-ontology`, never `py310`) is a separate decision.
- Community labels are not covered: `community.cid` is run-local, so a human's label for a community would be lost on the next rebuild unless it is carried forward by member overlap.
- `tests/test_section_graphrag.py::test_the_cross_encoder_scores_the_section_that_answers_the_question_above_an_unrelated_one_and_in_order_G15` loads a model in a subprocess and exits 143. It fails the same way against the last-commit source, so it predates this feature. NOT TESTED; look at it when the GPU is free.
- `tests/test_arxiv_rag_api.py`: 6 tests passed on 2026-12-01, then the 26-second bound cut the run, so the rest are NOT TESTED. The new parameters are keyword-only additions with defaults, so callers are compatible [inferred]; run it unbounded in the background to confirm.

## NO GPU NEEDED: harness loose ends from the model change

- The live `~/.claude/agents/oracle.md` now says Opus 5.5 at medium. That was confirmed only through an Agent call with a model override (the subagent reported `claude-opus-5-5`). A fresh session that loads the file without an override has not been checked.
- `~/.harness/tiers.toml`: `resolved` for the anthropic binding is still 2026-08-24, past the 90-day stale limit. Move it after the fresh-session check.
- `~/.harness/specs/test_render_party.py` has several failing tests. The OpenAI doer test was failing before my change (the last commit renders no `doer-openai.toml`); the ollama model-name mismatches were not attributed.
- The vault `~/.harness/claude/` rules and agent bodies (2026-11-22) are newer than the live `~/.claude/` ones (2026-10-17). The sync was not run, on purpose.
- Opus low against Sonnet high on the same stuck tasks (the comparison arm), and the jev router, both wait on the 20-request labeled gate.

## CLOSED

### Auto-ontology Stage 3B agent battery on `qwen3.5-oc:0.8b` (2026-12-14)

- **Result:** **0/3 real pass** (script reported `1/3` due to a loose substring match on Q2). Ran `wave3_stage3b_agent.py` from `.tmp/auto-ontology` with `qwen3.5-oc:0.8b` (`reasoning_effort: "none"`, `LLM_INVOKE_TIMEOUT_S=120`) in `3m49s` wall-clock; prior `2b` results preserved in `.tmp/auto_ontology_battery_result.2b.json`, new results in `.tmp/auto_ontology_battery_result.json`.
  - **Q1 (`Q1_top_entities_live`, 23.6s):** `sql_code=''`, `matched_top1_in_answer=False`. Agent claimed the live section build entities table did not exist in the catalog. **LOST.**
  - **Q2 (`Q2_community_global_qa`, 16.3s):** `sql_code=''`, `matched_top1_in_answer=True` (false positive: ground-truth `cid='5'` matched inside `retrieve` sample values `[1, 2, 3, 4, 5]`; no SQL was generated or executed, and agent reported `cid=0` with `n_docs=1`). **LOST.**
  - **Q3 (`Q3_paper_section_mentions`, 99.23s):** `sql_code=''`, `matched_top1_in_answer=False`. Agent failed to produce a query. **LOST.**
- **Conclusion:** Stage 3A deterministic `retrieve` + `run_sql` passed `3/3`, while `ReactSQLAgent` NL-to-SQL failed `0/3` on both `qwen3.5-oc:2b` and `qwen3.5-oc:0.8b`. Ollama models (`qwen3.5-oc:0.8b`, `embeddinggemma-2:270m`) unloaded after the run.
