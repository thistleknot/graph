<!-- Spec: .spec/specs/hybrid-term-clouds/requirements.md R1-R8. Operator approval 2026-12-25. -->

# Hybrid Term Clouds design

## Motivation (verified 2026-12-25 on `build_id = 1163`)

In `.tmp/term_clouds_report_20261225.md` (`83` ML terms, `3,113/3,114` ModernBERT spans):
- **Paradigmatic families (B1):** 2nd-order PPMI wins decisively (`ppmi_bpe_s075 MRR=0.8822, R@10=1.0000`; `ppmi_lit_s075 MRR=0.8264, R@10=0.9483`) vs ModernBERT `span_mean_top4` (`0.6877`) and `[CLS]` (`0.5712`).
- **Bare `"kernel"` sense split (B2a):** Contextual token spans hit `0.9900` LOO 1-NN accuracy (`sil=0.1688–0.1760`) vs `[CLS]` `0.6700` (`sil=0.0017`) and static PPMI `0.0000`.
- **Polysemous sense-anchor recovery (B2b):** `cloud_wot_proto_k3` wins (`macro MRR=0.4864`, `R@10=1.0000` on `kernel` and `head`) vs `ppmi_lit_s075` (`0.3793`, `kernel R@10=0.4000`, worst `#78`) and `[CLS]` (`0.0540`).
- **Inflection-trap ablation (B3):** `span_mean_top4` margin `0.3378` (`5.1×` wider than `suffix_only_top4` `0.0664` and `14.4×` wider than `[CLS]` `0.0235`).
- **Unpaired `wIGW_bar` (B4):** Passes all 4 structural gates (`r=0.8923 / 0.9206`, `coverage=1.0`), but unpaired self-sense mass is only `0.0768` vs `0.0500` chance -> deferred from node-to-own-sense identity linking.

## Ownership

- `src/term_clouds.py` — shared pure primitives, `match_question_entities`, `ModernBertSpanEncoder`, and CLI builders (`backfill-entities`, `ppmi`, `senses`, `validate`).
- `src/diag_term_clouds.py` — imports shared primitives from `src/term_clouds.py` (no duplicate implementations).
- `src/section_store.py` (`D16`) — `sect_entity_sense` DDL + build-scoped persistence & query helpers.
- `src/section_graphrag.py` (`G28`) — `expand_query_terms` + opt-in `term_expansion: bool = False`.
- `src/arxiv_rag_api.py` (`A6`) — `AgentRequest.term_expansion: bool = False` + conditional `"term_expansion"` report field.

## Structural contract

### `src/section_store.py` (`D16`)

```sql
CREATE TABLE IF NOT EXISTS sect_entity_sense (
    build_id bigint NOT NULL REFERENCES sect_build ON DELETE CASCADE,
    ent_id int NOT NULL,
    sense_id smallint NOT NULL,
    weight real NOT NULL,
    n_occ int NOT NULL,
    exemplar_ords int[] NOT NULL,
    emb vector(768) NOT NULL,
    PRIMARY KEY (build_id, ent_id, sense_id),
    FOREIGN KEY (build_id, ent_id) REFERENCES sect_entity (build_id, ent_id) ON DELETE CASCADE)
```

- `copy_entities_between_builds(conn, src_build: int, dst_build: int) -> tuple[int, int, int]`
- `persist_entity_edges_kind(conn, build: int, kind: str, edges: list[tuple[int, int, int, float]]) -> int`
- `persist_entity_senses(conn, build: int, senses: list[tuple[int, int, float, int, list[int], np.ndarray]], corpus_mean: np.ndarray | None = None) -> int`
- `entity_inventory(conn, build: int, max_df: int = 2500) -> list[tuple[int, str, int]]`
- `entity_neighbors(conn, build: int, ent_ids: list[int], kinds: tuple[str, ...] = ("ppmi_2nd",), top_k: int = 5, min_score: float = 0.20) -> dict[int, list[dict]]`
- `entity_senses(conn, build: int, ent_ids: list[int]) -> dict[int, list[dict]]`

### `src/term_clouds.py`

- Shared helpers: `MODEL_ID`, `SCHEDULER`, `_norm_tok`, `_l2_rows`, `_l2_csr`, `compute_ppmi_csr`, `align_char_span_to_tokens`, `spherical_kmeans_modes`, `_compile_combined_pattern`.
- `match_question_entities(question: str, entities: list[tuple[int, str, int]], cap: int = 6, max_df: int = 2500) -> list[dict]`
  - Non-overlapping whole-word/phrase spans; longest surface first, then case-folded surface, then `ent_id`.
- `ModernBertSpanEncoder(device: str = "cpu", model_id: str = MODEL_ID)`
  - Lazy-loads `answerdotai/ModernBERT-base` with `local_files_only=True`.
  - `encode_span(text, char_start, char_end, corpus_mean=None) -> np.ndarray | None` returns L2-normalized 768d mean of `layers -4..-1` over aligned subwords.

### `src/section_graphrag.py` (`G28`)

- `expand_query_terms(conn, build, question, *, params=None, span_encoder=None, max_entities=6, per_term=3, max_expansions=8, min_score=0.25) -> dict`
  - Fail-fast `RuntimeError` if `sect_entity` or `sect_entity_edge (kind='ppmi_2nd')` is empty for `build`.
  - Returns `{"matched_entities", "ppmi_expansions", "expanded_terms", "sense_disambiguations", "sense_boost_ords"}`.
- `reranked_chunk_sections(question, selected_terms, include_references=False, *, extra_sparse_terms=None)`
  - Appends `extra_sparse_terms` strictly to sparse query tokens + adjacency scoring; never touches `selected_terms` / `ignored_terms` Dunning reweighting (`G16`).
- `SectionGraph.ranked / retrieve`, `Explorer`, `answer`, `agent_answer` accept `term_expansion: bool = False` (and `span_encoder=None` on retrieval/explorer helpers).
  - When `term_expansion=True`, boosts `adjusted_score *= 1.15` for any candidate in `sense_boost_ords` and attaches `"term_expansion"` to the returned dict.
  - When `term_expansion=False`, zero DB reads, zero encoder loads, no `"term_expansion"` key.

### `src/arxiv_rag_api.py` (`A6`)

- `AgentRequest.term_expansion: bool = False`.
- Forwarded to `agent_answer(..., term_expansion=request.term_expansion)`; `"term_expansion"` included in `report` only when requested; warning emitted if set on `retrieval_only_new_arxiv_store`.

## Observed live validation (`build_id = 3949`, 2026-12-25)

- **Populated counts (`src/term_clouds.py`):**
  - `sect_entity`: `39,265` (copied from `build_id=1163` with 100% `81,473/81,473` exact `(ord, doc_id, section_idx, text)` match)
  - `sect_mention`: `1,074,890`
  - `sect_community.entities`: `287` communities populated (`min_in=3`)
  - `sect_entity_edge`: `ppmi_2nd = 74,007` (`480.7s`, `alpha=0.75`, `9.50M` PPMI nnz, `df>=5`, `top_k=15`, `min_score=0.20`), `cloud_wot = 1,742` (`min_score=0.45`, `top_k=15`)
  - `sect_entity_sense`: `1,383` rows across `509` entities (`12,059/12,059` valid ModernBERT-base `span_mean_top4` passages encoded on `rtx5000` in `168.5s`, lease `term-clouds-1798249901` released cleanly)
- **Live 4-query validation (`src/term_clouds.py validate --build-id 3949` -> `VALIDATE_BUILD_OK`, exit 0):**
  - **Q1 (`LoRA`):** expanded `['DoRA', 'PEFT', 'Low-Rank Adaptation']`.
  - **Q2 (`LayerNorm`):** expanded `['RMSNorm', 'layer normalization', 'activation function']`.
  - **Q3-systems (fused `kernel` in CUDA/Triton/FlashAttention):** `kernel` selected **`sense_id=1`** (`n_senses=3, sim=0.2506`; exemplars: `arxiv/2404_14619#9 (4. Benchmarking)`, `arxiv/2406_02528#1 (Abstract)`, `arxiv/2410_21465#18 (A.1 System Implementation.)`).
  - **Q4-math (positive definite `kernel` in RKHS/Gaussian process/ridge regression):** `kernel` selected **`sense_id=2`** (`n_senses=3, sim=0.1846`; exemplars: `arxiv/2311_00502#3 (2 Approach)`, `arxiv/2312_17172#30 (B.2. 2D Rotary Embedding)`, `arxiv/2404_03900#40 (E.5 Computational Efficiency)`).
- **Observed data-quality notes:**
  - `backfill-entities` took `1886.9s` because Postgres lacked fresh planner statistics before `community_entities` (consider running `ANALYZE` after bulk copy in future rebuilds).
  - Pre-existing `sect_entity` row `"How does"` (inherited from `build_id=1163`) matched on question phrasing; harmless here but worth filtering stop-phrases during future entity derivation.
