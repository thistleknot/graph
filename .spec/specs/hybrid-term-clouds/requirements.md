---
description: "Wire hybrid term clouds (2nd-order PPMI expansion + ModernBERT-base span_mean_top4 sense clouds) into section_store, section_graphrag, arxiv_rag_api, and live build 3949"
import: []
---

<!-- Spec: operator approval 2026-12-25 ("word"), following the verified build_id=1163 benchmark (.tmp/term_clouds_report_20261225.md). Governs section_store.py D16, section_graphrag.py G28, and arxiv_rag_api.py A6. -->

## Hybrid Term Clouds (`ppmi_2nd` + `ModernBERT-base` `sect_entity_sense` / `cloud_wot`)

Requirements layer (observable behavior). The live `build_id=3949` section graph receives entity mentions, zero-GPU second-order PPMI neighbor edges (`ppmi_2nd`), and contextual `ModernBERT-base` `span_mean_top4` (`layers -4..-1`) sense prototypes (`sect_entity_sense` + `cloud_wot` edges). Retrieval consumes them only when `term_expansion=True` (default off).

- R1 `section_store.py` (guard `D16`) shall add build-scoped table `sect_entity_sense (build_id, ent_id, sense_id smallint, weight real, n_occ int, exemplar_ords int[], emb vector(768), PRIMARY KEY (build_id, ent_id, sense_id), FOREIGN KEY (build_id, ent_id) REFERENCES sect_entity (build_id, ent_id) ON DELETE CASCADE)` without altering `sect_node`, `sect_edge`, `sect_embedding`, `sect_community`, `sect_entity`, or `sect_mention`.
- R2 `section_store.py` (`D16`) shall store `ppmi_2nd` (2nd-order smoothed literal-token PPMI cosine) and `cloud_wot` (max-mode prototype similarity) inside `sect_entity_edge` using its `kind` column (`a < b`), replacing one `kind` atomically without touching other `kind` rows (e.g., `co_mention`).
- R3 `section_store.py` (`D16`) shall provide `copy_entities_between_builds(conn, src_build, dst_build)` (failing closed unless `sect_node` `(ord, doc_id, section_idx, text)` matches 100%), `persist_entity_edges_kind`, `persist_entity_senses`, `entity_inventory`, `entity_neighbors`, and `entity_senses`.
- R4 Shared pure primitives (`_norm_tok`, `_l2_rows`, `_l2_csr`, `compute_ppmi_csr`, `align_char_span_to_tokens`, `spherical_kmeans_modes`, `_compile_combined_pattern`, `match_question_entities`, `ModernBertSpanEncoder`) shall live in `src/term_clouds.py` and be imported by `src/diag_term_clouds.py` without duplication.
- R5 `section_graphrag.py` (guard `G28`) shall add opt-in `term_expansion: bool = False` (default off) on `SectionGraph.ranked`, `SectionGraph.retrieve`, `Explorer`, `answer`, and `agent_answer`:
  - WHERE `term_expansion` is `False`, retrieval, prompts, and returned dict keys shall be byte-identical to before this feature.
  - WHERE `term_expansion` is `True`, IF the build has zero `sect_entity` rows or zero `sect_entity_edge (kind='ppmi_2nd')` rows, THEN the call shall raise `RuntimeError("term expansion index unavailable for build ...")` with no silent skip.
  - Channel 1 (`ppmi_2nd`) shall match question text against `sect_entity` (`df <= 2500`, longest whole-word/phrase first, deterministic, capped at `6` entities), fetch top `3` neighbors per matched entity (`min_score=0.25`, capped at `8` total, excluding terms already in `question`), and append them **only to the sparse query** (never altering the dense question, `selected_terms`/`ignored_terms`, or synthesis prompt).
  - Channel 2 (`sect_entity_sense`) shall, for each matched entity with at least `2` stored sense prototypes, encode the question's single text at the matched character span (`ModernBERT-base` `span_mean_top4`, centered by `sect_build.params["term_cloud_mean"]` when present, L2-normalized), select the highest-cosine `sense_id`, apply a bounded post-RRF boost `score * (1.0 + 0.15)` to candidates in that sense's `exemplar_ords`, and expose provenance under `result["term_expansion"]`. `span_encoder` shall be injectable for deterministic zero-GPU unit tests.
- R6 `arxiv_rag_api.py` (guard `A6`) shall add `term_expansion: bool = False` to `AgentRequest`, forward it to `agent_answer`, warn if received on `retrieval_only_new_arxiv_store`, and include `"term_expansion"` in `report` only when requested (absent when `False`).
- R7 Live `build_id = 3949` shall be populated with `sect_entity` (`39,265`), `sect_mention` (`1,074,890`), `sect_community.entities`, `sect_entity_edge (kind='ppmi_2nd')`, `sect_entity_sense` (top `500` domain entities `50 <= df <= 2500` plus benchmark ambiguous anchors, `<= 24` distinct-doc occurrences each, `<= 3` prototypes/entity), and `sect_entity_edge (kind='cloud_wot')`.
- R8 A live 4-query validation battery (`src/term_clouds.py validate --build-id 3949`) shall verify paradigmatic expansion (`LoRA` -> `{DoRA, PEFT, QLoRA, Low-Rank Adaptation, adapter}`, `LayerNorm` -> `RMSNorm`), distinct `sense_id` selection for `"CUDA kernel"` vs `"neural tangent kernel"`, and exact DB row counts.

## Out of scope

- Replacing `ppmi_2nd` with ModernBERT embeddings for paradigmatic synonym discovery (benchmark `B1` proved `ppmi_bpe_s075` `MRR=0.8822` beats ModernBERT `0.6877`).
- Using `[CLS]` or `suffix_only` token pooling (rejected by `B2a`/`B2b`/`B3`).
- Wiring unpaired `wIGW_bar` into term-to-own-sense identity linking (deferred: unpaired self-sense mass was `0.0768` vs `0.0500` chance; reserve for genuinely unpaired cross-ontology alignment).
- Turning `term_expansion` on by default.

## Acceptance

- R1–R4: `tests/test_term_clouds.py` and `tests/test_section_store.py -k "not bulk"` pass, including rolled-back Postgres tests for `sect_entity_sense`, `kind` isolation, `copy_entities_between_builds` pass and text-mismatch failure.
- R5–R6: `tests/test_section_graphrag.py` and `tests/test_arxiv_rag_api.py` (excluding the documented cross-encoder subprocess test) pass, proving byte-identical default, fail-fast without index, sparse-only expansion, sense disambiguation boost, and API forwarding.
- R7–R8: `src/term_clouds.py validate --build-id 3949` exits `0` with all DB counts and 4-query assertions green, and `gpu_schedule.py status` shows `rtx5000` `lease=none`.
