"""| Stage | Mechanism | Tag | Ref |
|---|---|---|---|
| SEED | Rank sections by dense cosine and retrieve top 144 BM25 chunks by exact sparse inner product. | [mandatory] | G1, G18 |
| RERANK | Score token/term adjacency, then collapse chunk hits to section IDs. | [mandatory] | G18 |
| FUSE | Combine dense and sparse section ranks with reciprocal rank fusion. | [mandatory] | G1 |
| REWEIGHT | Apply selected-term community affinity after fusion and before top-k. | [optional] | G16 |
| EXPAND | Walk up to HOPS edges from each seed and rank neighbours by edge weight. | [mandatory] | G2, G13 |
| CANDIDATE | Select eligible summarized communities and score sections with the cross-encoder. | [mandatory] | G3, G15 |
| ANSWER | Compare methods on source-defined axes using retained section evidence. | [mandatory] | G4, G5, G7, G14, G22, G26 |
| VISUAL CONTEXT | Render the active query's UMAP route and live global-community summary above the three preserved example panels; pass and serve the same request image. | [optional] | G25 |
| BOUND | Share the caller's deadline across every internal textual model call. | [contract] | G21 |
| TRAVERSE | Let the ReAct loop request bounded additional searches and reads. | [optional] | G8-G14 |
| STORE | Read graph state from `section_store.py` and lexical state from `sparsevec_store.py`. | [contract] | G17, G19 |
| AGE EXPAND | Use build-matched AGE Cypher for section neighbors only when explicitly selected. | [optional] | G23 |
| RESOURCES | Reuse immutable release-keyed tokenizer, vocabulary, section keys, community sets, and model. | [contract] | G24 |
| DEFINITIONS | Add human-certified term definitions matched in the question to the final answer prompt, read from the auto-ontology store. | [optional] | G27 |
| TERM EXPANSION | Expand the sparse query with `ppmi_2nd` entity neighbors and apply bounded post-RRF boosts from `ModernBERT-base` `sect_entity_sense` disambiguation. | [optional] | G28 |

G1  The dense and BPE BM25 feature spaces are frozen for the live builds. Stored sparse vectors carry saturated term frequency; query weights carry IDF times query frequency. Dense and sparse scores are fused by rank because their scales differ.
G6  WHEN the build holds the genre axes (section_store D7) the dense arm seeds from the vectors with them removed and projects the question the same way: hybrid recall@50 on the known-item
    battery .690 -> .748 (paired 30 against 7). The community-by-summary ranking stays in the original space (not measured with the axes removed).
G2  A neighbour is ranked by the weight of its edge (section_store D5): the significance the communities were built from, not a raw nearest-neighbour rank.
G3  A community of a single section is never a candidate, nor offered to the agent (operator 2026-10-08: "I thought we were going to drop communities that didn't have more than 1"; 408 of the 823
    communities of build 32, 408 of 80,642 sections, and none has a community holding more than half of its edge weight, so none can be folded into a neighbour). A genre-flagged community is a candidate unless `exclude_genre` (default OFF): the flag put "Long-term memory for AI agents" (score .537, bar .533) out and left the
    global answer empty on a question it answers. The map step's own RELEVANT: NO is the filter.
G4  The map step answers in a fixed form: first line `RELEVANT: YES|NO`, then the answer after a YES. A reply without that line is counted as `unparsed` and not used.
    A summary is the model's DRAFT (status 'draft'); a community without one is never a candidate. Nothing is truncated: a prompt that would not fit stops the call.
G7  The evidence is a CENTREPOINT (section_store D8) of each of the top CENTRE_K communities, ranked by how many retrieved + neighbour sections they hold, then the CLOSEST_K subgraph
    sections nearest the question: 8-9 sections instead of 14-18 (15,000 / 38,812 / 27,580 characters against 27,362 / 76,440 / 55,359 on three questions). Not measured: answer quality.
G8  (operator 2026-10-08: "it's not enough to simply retrieve a subgraph; show the subgraph to an llm react agent that can choose to iterate more"; 2026-10-09: "by default branch out 3 hops from
    whatever nodes our initial sub graph lands on ... a tunable parm, same as number of searches the react agent can do ... no more than 3 for either"; "this avoids letting the user specify more
    hops out") HOPS (default 3) bounds each query's vector-edge walk (G13); AGENT_QUERIES (default 3)
    is how many searches the agent may make. Each search round gives it up to MAX_READS reads plus one SEARCH opportunity; a closing round allows READ, then ANSWER. ANSWER at any
    point stops. The loop is pure: the model call and database actions are injected.
G9  A reply that is not an action, a key outside the working set, a read already done or out of reads, a SEARCH with no words, or a round that never searches costs that attempt or chance and is told
    to the agent in its history; it is never corrected or retried for the agent. The final answer is G5's synthesis over the global view and the evidence: every section read first, then the standard evidence.
G11 (operator 2026-10-08: "the react agent decides its searches after seeing its query informed by the community AND seeing the subgraph pulled from its first query ... a few-shot example of what
    input -> query produced in terms of subgraph ... an informed second attempt ... followed by a potential third, each time a fresh proportional sample of communities") A SEARCH returns the whole
    subgraph of its query (G13), every section is tagged with its query, and the prompt groups the sections seen by query, headed with the words and the count, so each earlier query is a worked example
    of words -> subgraph. The community sample is redrawn each search round (G10). The question is query 1; the agent's searches are queries 2 and up.
G13 (operator 2026-10-09: "n+ queries, 1 per mutually exclusive subgraph ... if we do [re-select], we just mask/ignore those and continue to count until we get our magic number (I prefer top 13
    chunks)") A query's subgraph is its unmasked hybrid seeds (SEARCH_N) plus HOPS hops of vector neighbours, each hop at most HOP_CAP sections ranked by edge weight (`hop_pool`); the PER_QUERY (13)
    sections shown are the pool's nearest to the query by dense similarity. Observed 2026-10-09: the survey section arxiv/2605_12357#19 (a hop-1 neighbour) is 18th of the 48-section pool by similarity
    (the 13th is at .379, it is .357) and 16th by edge order, so at 13 sections it is not shown and the answer lost the three categories (externalised text, latent, parametric) the agent had drawn
    from it when the old subgraph showed 28 sections; at 18 sections either order shows it, so PER_QUERY is 18 (operator 2026-10-09: yesterday's answer "was sufficient"; its evidence held that section).
    18 is set from this one case and sits at its edge: not tuned. Two ways to keep a query's subgraph apart from earlier ones (Explorer.mode): 'topup' (default; operator 2026-10-09:
    "count how many nodes and vectors overlap with existing query, and simply gain that many more to 'hop' from ... Repeat for the 3rd query"): the query's own natural subgraph, minus what an
    earlier query showed, plus k more, k = the overlap, hopped out along vector edges from the whole natural subgraph (`top_up`); and 'mask': a section any earlier query showed is skipped at the
    seeds and at every hop, and the walk goes on past it. Neither is measured against the other. A pool that runs out gives fewer than PER_QUERY and says so; it is never padded. Not measured: whether hops beat the same-length hybrid list (the old edge-neighbour test, 255 against 197 of 400, could
    not see them: its truth was the source paper and edges exclude same-paper pairs).
G10 (operator 2026-10-08: "the global communities help inform the react agent ... randomly sample a few examples based on their box-cox relative proportions as ratios (weighted sum to 1) ... resample
    in between each opportunity ... and they have access to prior communities") Each round shows CATALOGUE_K community titles with sizes, drawn without replacement by weight Box-Cox(size) / sum
    (lambda fitted once on every size; a singleton weighs 0 and is never shown), or the largest in order when mode is 'top'. The earlier rounds' communities stay in the prompt, the new ones marked.
    The seed is the question's checksum and the round number, so a run is reproducible. Measured on build 32: the 12 largest communities hold 19.5% of the sections and 4.1% of the weight.
G14 (operator 2026-10-09: "the global summarized answer (over partials) is input to the subgraph interpretation for the final response") WHEN the agent ran, the final response interprets the WHOLE
    subgraph the traversal saw, in the light of the global answer: every section the agent read, the centrepoint of each top community, then every section of every query's subgraph nearest the
    question first (`subgraph_order`). A section any query showed is never left out; each prompt section gets max(1200, min(6000, 14000 // section_count)) characters and every cut says so (G5). The API response and visible source cards retain the full retrieved text. Before this the evidence came from the question's first retrieval alone, so a search of the agent's could not change the answer unless it read what it found.
G5  The final prompt carries each section whole up to `section_chars` and says so when it cuts; a cut is never silent. Sections are keyed doc_id#section_idx and the
    section header carries NO community number: with "community 12" in the header the model cited [c12] for sections (observed 2026-10-07, three times in three questions).
G15 (operator 2026-10-13: "I now officially regret JEV ... just use query + section with minilm cross-encoder"; it replaces the 2026-10-12 Jev-Style community-summary gate, which at 0.50 rejected
    the agent-memory question (best c10 .449, c21 .182) and 29 of 60 in-corpus gold questions) The gate scores SECTIONS, not summaries: the cross-encoder cross-encoder/ms-marco-MiniLM-L-6-v2
    (CE_DIR) scores (question, section) for the CE_POOL best sections of the hybrid ranking; a section at/above CE_TAU = 0.0 is a pass: logit 0 is the model's own relevant/irrelevant boundary. Measured 2026-10-13 (docs/experiments/ce_gate_probe_result.txt):
    on the 60 gold sentence questions the 25th percentile of the gold sections' scores (5.116, the stage-B precision cut) rejects 23 and 2.0 rejects 11; on the panel's three long survey questions the best
    section scores 2.64 / 2.38 / 1.66, so 2.0 rejected two of the three (memory taxonomy, safety) and no score cut separates them from an off-topic question (a football question scored 4.36).
    0.0 rejects 7 of 60 and accepts 2 of 8 off-topic questions; the partial's own RELEVANT check still follows. The communities holding a passing section (candidates only) are the ones summarised: only after all scores are collected are
    partial answers generated for them, best section score first; each partial is given the community summary AND that community's PARTIAL_SECTIONS best passing sections (a summary is a topical abstract and cannot hold the detail a question asks for: observed 2026-10-13, the memory question's community c21 answered NO from its summary alone and the question got no global view); it opens RELEVANT: YES|NO, a NO is kept in `partials_rejected` and never reduced.
    NO FALLBACK (operator 2026-10-12: "fallback = failure ... if no community came back, I would reject the question"): when no section passes, the question is REJECTED (`question_rejected`):
    no global view, no agent, no evidence, no answer. Amended 2026-10-13: a question with a passing section is not rejected because the partials said NO; with the Jev gate removed the cross-encoder is
    the judge of relevance, and in the first run the memory question's six passing sections (all c21) were rejected by c21's summary-level NO. The global view is then empty, never substituted.
G16 (operator 2026-10-21): selected community Dunning terms steer retrieval. Keep the user's question unchanged for dense embedding and answer generation; append selected terms only to the sparse query. After RRF, map every fused candidate to its stored community and compute mean per-term affinity `G2(c,t) / max_c G2(c,t)`. Multiply the fused score by `1 + 0.25 * affinity`, sort, then truncate to `k`. No selected terms means the exact existing RRF order. The 0.25 multiplier is an initial design value, not a measured optimum.
G17 Chat retrieval's sparse arm SHALL use the live `arxiv_sect_bpe` generation, its frozen BPE tokenizer and build-scoped IDF. It exact-scans the record_id-only sparse vector bridge joined to chunk metadata; `tsvector` and ANN are not fallbacks. Startup requires matching vocabulary and tokenizer metadata.
G18 (operator 2026-10-21): retrieve the top 144 chunks by BM25 sparsevec; rerank their text by within-word BPE position (offset at most one), within-word adjacent BPE pairs, and directed adjacent word pairs, with repeated matches capped by query multiplicity. Average available ratios, preserve sparse BM25 score as the tie-break, collapse repeated chunk hits to their containing section, then fuse that order with dense section results. Community Dunning reweighting remains after fusion and before top-k. Full section text is used for graph reads after candidate ranking.
G19 The graph connection owns section metadata, communities, and record_id-only `sect_embedding` rows; the BM25 connection owns the lexical build, record_id-only sparse vectors, metadata, sample, tokenizer, and IDF. Every graph section key must be represented in the pinned BM25 metadata before the API serves retrieval; unmatched BM25 keys are excluded and counted.
G20 Dense and sparse bridge record_id values are globally unique within their owning database. Build membership and business keys are resolved only through the metadata row; ord remains the section/chunk-local ID returned to retrieval callers.
G21 WHEN a request supplies a monotonic deadline, all partial, reduction, action, and final model calls SHALL share it; empty or unfinished model replies SHALL fail before agent parsing. Internal reasoning is disabled by the textual task client.
G22 WHEN sources supply comparison criteria, final synthesis SHALL preserve those axes as criteria, actual methods as alternatives, distinct change targets, and proposals versus demonstrated findings. The canonical-paper inventory requires additional approaches outside the principal table; unsupported table cells say not reported. Final synthesis allows 4096 completion tokens; action and summary calls retain their 1024-token default. The agent SHALL seek comparison sections and methods crossing category boundaries.
G23 WHERE `graph_backend=age`, section-neighbor expansion SHALL use the matching AGE build graph; the default `sql` backend remains unchanged and AGE errors never fall back.
G24 Cache keys include explicit graph/BM25 build IDs or immutable model/tokenizer identity; database connections, ranking columns, and query/community-term state remain request-local.
G25 WHEN `community_map_image` is supplied, the image SHALL show the submitted question, its scored global communities and retrieved sections on the corpus UMAP, its actual global community summary, and the unchanged three example-query panels; only final synthesis SHALL receive the image. If history resolution changed the retrieval wording, the image SHALL label both wordings. The prompt SHALL identify the live panel as derived from this query and its summary, and the example panels as corpus context; factual claims SHALL remain grounded in retrieved source sections. IF the relevance gate rejects the query, THEN the image SHALL label the rejection and SHALL not imply that any community answered it.
G26 WHEN final synthesis returns `finish_reason=length` and identifies its OpenRouter provider, retry that same prompt and optional image once with that provider excluded. IF the retry is unfinished, THEN fail without returning partial content. Agent actions, community summaries, and non-agent answers SHALL not use this retry.
G27 (operator 2026-12-01, spec .spec/specs/certified-term-definitions R1-R10) WHERE `certified_terms` is true, WHEN the question contains the name or a synonym of a term whose description a human certified in the auto-ontology store (`AUTO_ONTOLOGY_DSN`, table `public.term`, read-only session), as a whole word or phrase in any case with an optional plural, the final answer prompt SHALL carry that term's certified description in a block labelled human-certified directly after the question: at most MAX_DEFINITIONS, longest matched name first, then name. The default is off and a question with no match leaves the prompt byte-identical. IF the store cannot be read the request FAILS with one error that names the certified term store and carries the cause (HTTP 503 on `/agent`); nothing falls back and nothing skips quietly. The matched ids and names come back as `certified_terms`. No certified term and no model call takes part in retrieval, communities, or the agent loop. Not measured: answer quality with a certified domain term (needs a live model run). `/agent` accepts `certified_terms` and returns the matched rows; the API host needs `AUTO_ONTOLOGY_DSN`.
G28 (operator 2026-12-25, spec .spec/specs/hybrid-term-clouds R5) WHERE `term_expansion` is true (default off), WHEN the question matches `sect_entity` rows (`df <= 2500`, longest whole-word/phrase first, cap `6`), `expand_query_terms` fetches top `3` `ppmi_2nd` neighbors per matched entity (`min_score=0.25`, cap `8`, excluding terms already in `question`) and appends them strictly to the sparse query (never altering dense embeddings, `selected_terms`/`ignored_terms`, or synthesis prompts). For matched entities with `>= 2` stored `sect_entity_sense` prototypes, the matched question span is encoded via `ModernBERT-base` `span_mean_top4` (`layers -4..-1`, centered by `params["term_cloud_mean"]` when present) and sections in the winning sense's `exemplar_ords` receive a bounded post-RRF boost (`* 1.15`). Missing `sect_entity` or `ppmi_2nd` rows fail fast with `RuntimeError("term expansion index unavailable for build ...")`. Provenance returns under `result["term_expansion"]` only when enabled; default off is byte-identical.

CLOSED: Selected terms are not LLM-rewritten query text and do not hard-filter communities. Their lexical effect enters the sparse arm; their Dunning effect reweights fused candidates before top-k.
Preconditions: selected terms come from the active build's Dunning inventory; unknown or legacy terms without G² contribute no community affinity.
Failure modes: legacy string-only term rows cannot reweight until refreshed. Missing BPE chunk rows, vocabulary/IDF, or frozen tokenizer metadata stop API startup; there is no `tsvector` fallback.
"""
from __future__ import annotations

import os
import logging
import re
import sys
import threading
import time
from functools import lru_cache
from collections import defaultdict

import numpy as np
import psycopg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

import section_store as st
import age_graph
import grounding
import section_sparse as sparse
import sparsevec_store as sparsevec

_RESOURCE_CACHE: dict[tuple, object] = {}
_RESOURCE_CACHE_LOCK = threading.RLock()


def _cached_release_resource(key: tuple, load):
    """Cache one immutable database-derived retrieval value by release identity.

    Require: `key` contains all source build IDs and configuration affecting `load`.
    Guarantee: repeated access returns the same cached object until bounded eviction.
    Maintain: the cache stores no connections or query-local ranking state.
    Assert: `load` returns data safe for concurrent read-only use.
    """
    with _RESOURCE_CACHE_LOCK:
        if key in _RESOURCE_CACHE:
            return _RESOURCE_CACHE[key]
        value = load()
        _RESOURCE_CACHE[key] = value
        while len(_RESOURCE_CACHE) > 12:
            _RESOURCE_CACHE.pop(next(iter(_RESOURCE_CACHE)))
        return value


@lru_cache(maxsize=2)
def _static_model(model_dir: str):
    """Load the shared dense encoder.

    Require: `model_dir` identifies available model assets.
    Guarantee: one cached encoder is returned per path.
    Maintain: the encoder is read-only during retrieval.
    Assert: model loading errors propagate to startup/request handling.
    """
    from model2vec import StaticModel
    return StaticModel.from_pretrained(model_dir)


@lru_cache(maxsize=2)
def _chunk_tokenizer(tokenizer_json: str):
    """Parse the shared frozen tokenizer.

    Require: `tokenizer_json` is the serialized tokenizer from a ready BM25 release.
    Guarantee: return the cached tokenizer for the same definition.
    Maintain: tokenizer state is read-only during retrieval.
    Assert: invalid serialization propagates as a build/API error.
    """
    return sparse.Tokenizer.from_str(tokenizer_json)
from ingest_arxiv_sparsevec import query_terms

LOG = logging.getLogger(__name__)

SEARCH_N, SNIPPET_CHARS, READ_CHARS, MAX_READS = 3, 160, 6000, 2                                    # G8, G13: seeds per query
HOPS, AGENT_QUERIES, PER_QUERY, HOP_CAP, HOP_NEIGHBOURS = 3, 3, 18, 15, 10                           # G8, G13: the two tunable depths (tried at 1, 2, 3), the sections shown per query (18: 13 dropped the survey section, see G13), the cap per hop
CATALOGUE_K = 12                                                                                     # G10
ANSWER_BUDGET_CHARS, MIN_SECTION_CHARS = 14000, 1200                                                # G14: bound each final-prompt section while preserving a floor for broad subgraphs
MAX_DEFINITIONS, DSN_ENV = 5, "AUTO_ONTOLOGY_DSN"                                                # G27: most certified definitions in one prompt; the environment variable naming the read-only auto_ontology connection
ANSWER_TOKENS = 4096                                                                              # G22: retain the validated completion allowance; live truncation traced to oversized source blocks
ACTIONS, KEY_ACTIONS = ("READ", "SEARCH", "ANSWER"), ("READ",)
RRF_K, POOL, SPARSE_POOL, PER_SEED, MAX_CANDIDATES = 60, 100, 144, 5, 12
CENTRE_K, CLOSEST_K, MIN_MEMBERS = 3, 6, 2      # G7: typical sections of the top 3 communities holding >= 2 subgraph sections, then the 6 subgraph sections nearest the question
CE_DIR, CE_TAU, CE_POOL, CE_CHARS = os.path.expanduser("~/models/ce-ms-marco-minilm-l6"), 0.0, 50, 2500   # G15: the cross-encoder, the pass score, sections scored, characters of a section it is given
MAP_PROMPT = """You answer ONE question using ONLY the summary of one cluster of sections from research papers.
Question: {question}

Cluster {cid} ({size} sections) - {title}
{summary}

Reply in exactly this form. The first line is RELEVANT: YES or RELEVANT: NO.
YES only when the summary itself states something that answers the question. NO when the summary is about something else, or says it does not cover the question.
After a YES, write 2-4 sentences answering the question from this summary only, with no outside knowledge. After a NO, write nothing more."""
REDUCE_PROMPT = """Question: {question}

Below are partial answers, each drawn from one cluster of sections of research papers. Write one answer to the question that combines them.
Keep the cluster tag, e.g. [c12], after each claim it supports. Mention an unanswered point only when it is an explicit part of the question and the partial answers do not address it. Do not add generic caveats about unrelated topics the summaries do not cover. Use nothing but the partial answers.

{partials}"""
PARTIAL_PROMPT = """Answer the question using only this already-selected community of research-paper sections: its summary, then the sections of it that a relevance model scored highest against the question.
Question: {question}

Community {cid} ({size} sections) — {title}
{summary}

Highest-scoring sections of this community:
{sections}

Reply in exactly this form. The first line is RELEVANT: YES or RELEVANT: NO. YES when the summary or these sections state something that answers the question, even in part; NO only when none of them touch the question. After a NO write nothing more.
After a YES write a concise partial answer of 2–4 sentences containing only information the summary and these sections support, including useful distinctions or categories when present. Do not add outside knowledge or generic caveats."""
PARTIAL_SECTIONS, PARTIAL_CHARS = 3, 1200      # G15: sections of a community shown to its partial, characters of each
ANSWER_PROMPT = """Answer the question from two kinds of context. The GLOBAL view is a synthesis across communities of related sections and gives the framing.
The SUBGRAPH view is the evidence. It opens with the TYPICAL section of each of the communities that hold most of the retrieved subgraph (what that community is generally like; use it
as evidence only where it speaks to the question), then the sections of the subgraph NEAREST the question, nearest first.

Question: {question}{definitions}

GLOBAL view:
{global_answer}

Canonical source inventory (each relevant paper needs a contribution in the answer):
{paper_inventory}

SUBGRAPH view (each section has a key in square brackets; after every claim you take from it, cite that key exactly as printed, the document id AND the # and section number, in square brackets, in the form [<document id>#<section number>]):
{sections}

Write one answer using only supported evidence.
- Before drafting, map the question's requested dimensions to evidence; distinguish what the approaches do from how sources classify their variants. A taxonomy is an organizing view of the methods, not a replacement for describing them. Preserve useful hierarchies and separate independent classification axes.
- When a term has different meanings across fields, keep the relevant source's definition tied to its field.
- Every bracketed citation must exactly match a section key printed in the SUBGRAPH. Never cite GLOBAL cluster tags or replace them with labels such as [GLOBAL view]. Omit global claims without subgraph support.
- Preserve distinct change targets, including changes to an executor, its workflow, its improvement procedure, or its parameters. Include boundary-crossing methods such as distillation when supported.
- Separate demonstrated results from proposals and future work; attribute recommendations to their source. Never infer a table value from a proposed extension; write "not reported" for an unsupported value.
- Mention an evidence gap only when it concerns an explicit part of the question. Do not add generic caveats about unrelated topics. Do not describe the views or add a preamble.

OUTPUT CONTRACT: If a source explicitly names comparison criteria, START with a Markdown table whose columns are Method, those criteria USING THEIR EXACT SOURCE NAMES, and Evidence. Put actual named methods in the rows, never the criterion names. Cite the supporting section key in EVERY row's Evidence cell. Then check the canonical source inventory: for EACH relevant paper not represented in that main table, include a row in an Additional retrieved approaches table with Paper/method, Distinct contribution, and Evidence. Include methods outside the principal source's classification, particularly changes to learned parameters rather than only a surrounding workflow, even if just one sentence describes them. The principal table does not define the scope of the other papers. Finish with a short interpretation distinguishing demonstrated results and proposals. Check all supplied papers before asserting that all methods share a restriction. Otherwise answer in concise cited prose using the source's structure. End after answering."""
AGENT_PROMPT = """You search a graph of sections from research papers to answer a question. You choose the words of each new search, and you may stop as soon as you have enough.
Sections are nodes. A VECTOR edge joins two sections that read alike. Every search returns a subgraph: the sections best matching its words plus their neighbours out to hop {hops}, {per_query} in all. A section an earlier search already showed is never shown again, so a new search always returns new sections.

Question: {question}

Framing, a synthesis over summaries of related sections (it can miss the answer):
{global_answer}

Topics the corpus holds, a sample of its communities of sections: size, title, and the entities most characteristic of it with the number of its sections that mention each. Each round adds a new sample and the earlier ones stay. Use them to choose where to look next:
{communities}

Sections seen so far, grouped by the query that found them (query 1 is the question; a SEARCH of yours is the next query), one per line: [key] hop | topic of its community | similarity to that query | how it was reached | the first words. A * marks a section you have read in full. Each query shows what its words returned: use what an earlier query returned to word a better next one, and use the entities in the topics to choose words.
{working}

Sections you have read in full:
{read}

What you have done so far:
{history}

{round_text}
Reply in one of these forms.
  ACTION: READ <key>
  WHY: one sentence.
or
  ACTION: SEARCH <the words of a new search>
  WHY: one sentence.
or
  ACTION: ANSWER
  WHY: one sentence.
Choose reads and searches to cover the information dimensions the question asks for. For a methods or approaches question, track both what the approaches do (operations, workflows, mechanisms) and how sources classify their variants (named families, taxonomies, other organizing axes); also track any additional dimensions explicit in the question. A classification is one view of the methods, not a replacement for the methods themselves. If labels refer to different axes, such as function versus storage form, keep those axes separate and look for evidence that explains how they combine. When a term has different meanings across fields, read a relevant source that defines it and keep that meaning tied to its field. Search for a meaningful uncovered dimension rather than another example of one already covered. Where sources give a hierarchy, check whether useful subtypes are represented before treating a broad category as complete. Prefer systematic accounts when available. Read sections that state explicit comparison criteria and relevant methods that cross an apparent category boundary, such as changing parameters instead of only surrounding workflow, before declaring those dimensions covered. Before answering, compare the evidence across dimensions and preserve distinct classifications and levels. The first words of a section are clues, not evidence; read it before relying on its claims. Replies left this round: {left}."""
ROUND_SEARCH = "You are in search round {round} of {queries}. You may READ up to {reads} sections first, then SEARCH once; the search runs and you see its sections next round. If what you have is already enough, ANSWER."
ROUND_CLOSE = "No more searches. You may READ up to {reads} more sections, then ANSWER."


def rrf(rank_lists: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """G1. Guarantee: [(item, score)] by descending reciprocal-rank-fusion score, ties by item (arxiv_rag_api.rrf, kept here so the pure parts need no service import)."""
    score: dict[int, float] = defaultdict(float)
    for lst in rank_lists:
        for r, item in enumerate(lst):
            score[item] += 1.0 / (k + r + 1)
    return sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))


def expand(seeds: list[int], neigh: dict[int, list[dict]]) -> list[dict]:
    """G2. Require: neigh = section_store.neighbours' output, each seed's list strongest first and free of seeds. Guarantee: [{ord, score, weight, via}], best first:
    the neighbours ranked by RRF over the per-seed lists, `weight` the strongest edge to any seed, `via` the seeds that reach it in seed order."""
    weight, via = {}, defaultdict(list)
    for s in seeds:
        for n in neigh.get(s, []):
            weight[n["ord"]] = max(weight.get(n["ord"], -1.0), n["weight"])
            via[n["ord"]].append(s)
    return [{"ord": o, "score": sc, "weight": weight[o], "via": via[o]} for o, sc in rrf([[n["ord"] for n in neigh.get(s, [])] for s in seeds])]


def candidate_communities(lab_of: dict[int, int], genre: set, seeds: list[int], sub: list[int], by_summary: list[int], cap: int = MAX_CANDIDATES) -> list[int]:
    """G3. Guarantee: up to `cap` distinct communities, never one in `genre` (empty unless the caller excludes them): those of the seeds in seed order, then of the subgraph
    in rank order, then `by_summary`."""
    out = []
    for c in [lab_of[s] for s in seeds] + [lab_of[s] for s in sub] + by_summary:
        c = int(c)
        if c not in genre and c not in out:
            out.append(c)
    return out[:cap]


def top_communities(lab_of: dict[int, int], seeds: list[int], sub: list[int], k: int = CENTRE_K, min_members: int = MIN_MEMBERS) -> list[tuple[int, int]]:
    """G7. Guarantee: up to k (community, members in the subgraph) pairs, the communities holding the most of the retrieved sections plus their neighbours first; a tie goes to the community
    seen first in seed order, then in neighbour order. A community holding fewer than `min_members` of them is left out: its typical section is framing for a topic the question barely
    touched (observed 2026-10-07: a third slot went to a community with 1 of 14 sections), and when nothing reaches the minimum the single best community is kept."""
    count, first = defaultdict(int), {}
    for o in list(seeds) + list(sub):
        c = int(lab_of[o])
        count[c] += 1
        first.setdefault(c, len(first))
    ranked = sorted(count.items(), key=lambda kv: (-kv[1], first[kv[0]]))
    return ([kv for kv in ranked if kv[1] >= min_members] or ranked[:1])[:k]


def choose_sections(got_seeds: list[int], sub: list[dict], centre: dict[int, int], top: list[tuple[int, int]], sim: dict[int, float], closest_k: int = CLOSEST_K) -> list[dict]:
    """G7. Require: centre = {community: its centrepoint ord}, top = top_communities' output, sim = {ord: similarity to the question} for every subgraph section. Guarantee: the evidence list:
    first the centrepoint of each top community (role 'centre', with how many subgraph sections its community holds), then the `closest_k` subgraph sections nearest the question, nearest first,
    each marked 'retrieved' (a seed) or 'neighbour' (via the seeds that reach it), a centrepoint never repeated."""
    out, used = [], set()
    n_sub = len(got_seeds) + len(sub)
    for c, n in top:
        if c in centre and centre[c] not in used:
            used.add(centre[c])
            out.append({"ord": centre[c], "role": "centre", "holds": n, "of": n_sub})
    via = {s["ord"]: s["via"] for s in sub}
    pool = [(o, "retrieved") for o in got_seeds] + [(s["ord"], "neighbour") for s in sub]
    for o, role in sorted((p for p in pool if p[0] not in used), key=lambda p: -sim[p[0]])[:closest_k]:
        out.append({"ord": o, "role": role, "via": via.get(o, []), "sim": sim[o]})
    return out


def map_prompt(question: str, rec: dict) -> str:
    """G4. Guarantee: the map-step prompt for one community's summary record."""
    return MAP_PROMPT.format(question=question, cid=rec["community"], size=rec["size"], title=rec["title"], summary=rec["summary"])


def parse_map(reply: str) -> tuple[bool | None, str]:
    """G4. Guarantee: (relevant, answer text). The reply's FIRST line is read as `RELEVANT: YES` or `RELEVANT: NO` (any case); the answer is what follows a YES, '' after a NO.
    A reply with no such first line is (None, reply): the caller counts it and does not use it. Measured 2026-10-07: when the exit was a reply that STARTED with a phrase, a community
    whose reply opened with content and ended "this summary does not contain information about..." was counted as relevant."""
    first, _, rest = reply.strip().partition("\n")
    m = re.match(r"\s*RELEVANT\s*:\s*(YES|NO)\b", first, re.I)
    if not m:
        return None, reply
    return (True, rest.strip()) if m.group(1).upper() == "YES" else (False, "")


def reduce_prompt(question: str, partials: list[tuple[int, str]]) -> str:
    """G4. Guarantee: the reduce-step prompt; every partial answer carries its cluster tag [c<id>]."""
    return REDUCE_PROMPT.format(question=question, partials="\n\n".join("[c%d] %s" % (c, t.strip()) for c, t in partials))


def sections_block(items: list[dict], section_chars: int, query: str = "") -> str:
    """G5. Guarantee: the subgraph view as text, one block per section headed by its key; a cut section ends with a visible marker naming how much was left out."""
    blocks = []
    for it in items:
        t = it["text"]
        if len(t) > section_chars:
            if query:
                spans = grounding.select_relevant_spans(
                    query, t, source_id=it["key"], max_chars=section_chars
                )
                shown = grounding.render_spans_text(spans) or t[:section_chars]
            else:
                shown = t[:section_chars]
            t = shown + "\n[... cut: %d of %d characters shown]" % (len(shown), len(t))
        blocks.append("[%s] (%s)\n%s" % (it["key"], it["role"], t))
    return "\n\n".join(blocks)


def strip_cluster_tags(text: str) -> str:
    """G5. Guarantee: `text` without its cluster tags ([c12], [c12, c40]). The reduce step keeps them so a partial answer is traceable; the answer prompt must not show them, because a model
    shown a tag cites it (observed 2026-10-08: [c643], [c21], [c44] in 3 of 4 final answers, after telling it not to)."""
    return re.sub(r"[ \t]*\[c\d+(?:\s*,\s*c\d+)*\]", "", text)


def fetch_certified_terms(dsn: str) -> list[dict]:
    """Read every human-certified term definition from the auto-ontology store (G27).

    Args:
        dsn: Connection string for the `auto_ontology` database, normally the read-only role.

    Returns:
        Dictionaries with id, name, description, and synonyms for each term whose description is certified.

    Raises:
        psycopg.Error: The store cannot be reached or `public.term` cannot be read; nothing falls back.

    Require: the role holds SELECT on `public.term`.
    Guarantee: the session is read-only, so this call writes nothing to the store or to any graph table.
    Called by: `certified_definitions`.
    """
    with psycopg.connect(dsn, options="-c default_transaction_read_only=on") as conn:
        rows = conn.execute("SELECT id, name, description, synonyms FROM public.term "
                            "WHERE description_certified AND coalesce(btrim(description), '') <> ''").fetchall()
    return [{"id": r[0], "name": r[1], "description": r[2], "synonyms": r[3]} for r in rows]


def match_certified_terms(question: str, terms: list[dict], cap: int = MAX_DEFINITIONS) -> list[dict]:
    """Pick the certified terms the question uses, the same way every time (G27).

    Args:
        question: User question, unchanged.
        terms: Store rows carrying id, name, and optional synonyms.
        cap: Most terms returned.

    Returns:
        Matched terms, longest matched name or synonym first, then name, then id, at most `cap`. A name matches as a
        whole word or phrase in any case with an optional plural; it never matches inside a longer word.
    """
    found = []
    for term in terms:
        best = ""
        for text in [term["name"], *(term.get("synonyms") or [])]:
            text = (text or "").strip()
            if len(text) > len(best) and re.search(r"(?<![A-Za-z0-9])%s(?:s|es)?(?![A-Za-z0-9])" % re.escape(text), question, re.IGNORECASE):
                best = text
        if best:
            found.append((-len(best), term["name"].lower(), term["id"], term))
    found.sort(key=lambda row: row[:3])
    return [row[3] for row in found[:cap]]


def definitions_block(matched: list[dict]) -> str:
    """Format matched terms as the labelled block that follows the question in the answer prompt (G27).

    Args:
        matched: Terms from `match_certified_terms`, each with name and description.

    Returns:
        An empty string for no terms; otherwise a block headed as human-certified with one line per term.
    """
    if not matched:
        return ""
    lines = "\n".join("- %s: %s" % (t["name"], " ".join(t["description"].split())) for t in matched)
    return "Definitions certified by a human reviewer (human-certified; where the question uses one of these terms, use this meaning):\n" + lines


def certified_definitions(question: str) -> tuple[str, list[dict]]:
    """Read the store, match the question, and return the prompt block with the rows behind it (G27).

    Args:
        question: User question, unchanged.

    Returns:
        The block ("" when nothing matches) and the matched store ids and names, in block order.

    Raises:
        RuntimeError: The environment variable named by DSN_ENV is unset, or the store cannot be read; the message
            names the certified term store and the original driver error stays attached as the cause. `agent_ep`
            reports it as HTTP 503. Nothing falls back.

    Called by: `answer` and `agent_answer` when `certified_terms` is true.
    """
    dsn = os.environ.get(DSN_ENV)
    if not dsn:
        raise RuntimeError(f"certified term store unavailable: {DSN_ENV} is not set")
    try:
        terms = fetch_certified_terms(dsn)
    except psycopg.Error as exc:
        raise RuntimeError(f"certified term store unavailable: {exc}") from exc
    matched = match_certified_terms(question, terms)
    return definitions_block(matched), [{"id": t["id"], "name": t["name"]} for t in matched]


def answer_prompt(question: str, global_answer: str, items: list[dict], section_chars: int = 6000, definitions: str = "") -> str:
    """Build the final evidence comparison prompt for answer and agent_answer.

    Args:
        question: User question whose requested dimensions govern the comparison.
        global_answer: Draft community synthesis; cluster tags are removed.
        items: Evidence dictionaries carrying key, role, and source text.
        section_chars: Per-source character allowance; cuts receive a visible marker.
        definitions: G27 block from `definitions_block`, placed directly after the question; "" leaves the prompt unchanged.

    Returns:
        The G5/G22 prompt with exact citation keys and the source-defined comparison contract.

    Raises:
        KeyError: A required evidence field is absent.
    """
    inventory = dict.fromkeys(item["key"].split("#", 1)[0].removesuffix("_methods") for item in items)
    return ANSWER_PROMPT.format(question=question, definitions="\n\n" + definitions if definitions else "",
                                global_answer=strip_cluster_tags(global_answer).strip() or "(no community summary bore on the question)",
                                paper_inventory="\n".join(f"- {paper}" for paper in inventory),
                                sections=sections_block(items, section_chars, query=question))


def keep_grounded_sentences(
    text: str,
    items: list[dict],
    *,
    verifier=None,
    require_citations: bool = True,
    abstention_text: str = "",
    report_out: dict | None = None,
) -> str:
    """Drop uncited claims, foreign citations, and (when verifier is given) unentailed claims."""
    evidence_by_id = {item["key"]: item.get("text", "") for item in items}
    filtered, report = grounding.filter_grounded_answer(
        text,
        evidence_by_id,
        verifier=verifier,
        require_citations=require_citations,
        abstention_text=abstention_text,
    )
    if report_out is not None:
        report_out.update(report)
    return filtered


def parse_action(reply: str) -> tuple[str | None, str, str]:
    """G8, G9. Guarantee: (action, argument, why). The FIRST line must be `ACTION: <one of ACTIONS> [argument]` (any case); a key argument loses the brackets and quotes it was given in.
    `WHY:` is read from any later line, '' when absent. A reply whose first line is not an action is (None, reply, ''): the loop counts it as a lost step."""
    lines = [ln for ln in reply.strip().splitlines() if ln.strip()]
    m = re.match(r"\s*ACTION\s*:\s*([A-Za-z]+)\s*(.*)$", lines[0], re.I) if lines else None
    if not m or m.group(1).upper() not in ACTIONS:
        return None, reply, ""
    action, arg = m.group(1).upper(), m.group(2).strip()
    if action in KEY_ACTIONS:
        arg = arg.strip("[]<>`'\" ")
    why = next((re.sub(r"^\s*WHY\s*:\s*", "", ln, flags=re.I).strip() for ln in lines[1:] if re.match(r"\s*WHY\s*:", ln, re.I)), "")
    return action, arg, why


def working_block(nodes: dict[str, dict], read: dict[str, str]) -> str:
    """G8, G11. Guarantee: the sections seen, grouped by the query that found them (query 1 is the question), each group headed `QUERY n: "words" -> k sections` and each section one line in the
    order seen: `*` when read, [key], hop, community topic, similarity, how it was reached, the first words. A node without a `query` belongs to query 1."""
    groups: dict[int, list[tuple[str, dict]]] = {}
    for k, n in nodes.items():
        groups.setdefault(n.get("query", 1), []).append((k, n))
    out = []
    for q in sorted(groups):
        out.append('QUERY %d: "%s" -> %d sections' % (q, groups[q][0][1].get("query_text", ""), len(groups[q])))
        out += ["%s[%s]%s hop %d | %s | similarity %.2f | %s | %s" % ("*" if k in read else " ", k, ' "%s"' % n["paper"] if n.get("paper") else "", n["hop"], n["topic"], n["sim"], n["via"],
                                                                    n["snippet"]) for k, n in groups[q]]
    return "\n".join(out)


def read_block(read: dict[str, str]) -> str:
    """G8. Guarantee: each section read, whole up to READ_CHARS, a longer one ending with a visible marker naming how much was left out; '(none yet)' when nothing was read."""
    out = []
    for k, t in read.items():
        if len(t) > READ_CHARS:
            t = t[:READ_CHARS] + "\n[... cut: %d of %d characters shown]" % (READ_CHARS, len(t))
        out.append("[%s]\n%s" % (k, t))
    return "\n\n".join(out) or "(none yet)"


def hop_pool(seeds: list[int], neigh, hops: int, cap: int, masked: set[int]) -> tuple[list[dict], int]:
    """G13. Require: neigh(ords) -> {ord: [{ord, weight}]} strongest first (section_store.neighbours with room for the masked ones). Guarantee: ([{ord, hop, weight}], skipped): the sections
    within `hops` hops of `seeds` that are not seeds and not in `masked`, hop by hop, each hop at most `cap` of them ranked by `expand` (RRF over the per-section edge lists, strongest edge as the
    weight); the next hop spreads from the sections the last hop kept; a section is in the pool once, at the first hop that reached it. `skipped` counts the masked sections the walk met."""
    seen, frontier, pool, skipped = set(seeds), list(seeds), [], 0
    for hop in range(1, hops + 1):
        if not frontier:
            break
        neighbours = neigh(frontier)
        skipped += len({n["ord"] for lst in neighbours.values() for n in lst if n["ord"] in masked and n["ord"] not in seen})
        live = {s: [n for n in lst if n["ord"] not in masked and n["ord"] not in seen] for s, lst in neighbours.items()}
        kept = [e for e in expand(frontier, live) if e["ord"] not in seen][:cap]
        pool += [{"ord": e["ord"], "hop": hop, "weight": e["weight"]} for e in kept]
        seen |= {e["ord"] for e in kept}
        frontier = [e["ord"] for e in kept]
    return pool, skipped


def top_up(natural: list[int], occupied: set[int], neigh, size: int) -> tuple[list[int], dict[int, int], int]:
    """G13. Require: natural = a query's own unmasked subgraph, nearest first; neigh(ords) -> {ord: [{ord, weight}]} strongest first. Guarantee: (chosen, depth, k): `chosen` the sections of
    `natural` not in `occupied`, in order, then enough more to reach `size`, hopping out from the WHOLE natural subgraph (occupied sections included, so a query that overlaps entirely still
    has somewhere to hop from) along vector edges, `expand`'s order (RRF over the per-section edge lists), going deeper only while more are needed; `depth` = {added ord: hops it took}; `k` =
    how many of `natural` were occupied, the only number the rule needs (operator 2026-10-09: "count how many ... overlap ... and simply gain that many more to hop from")."""
    chosen = [o for o in natural if o not in occupied]
    k = len(natural) - len(chosen)
    taken, depth, frontier, d = set(natural) | set(occupied) | set(chosen), {}, list(natural), 0
    while len(chosen) < size and frontier:
        d += 1
        live = {s: [n for n in lst if n["ord"] not in taken] for s, lst in neigh(frontier).items()}
        got = [e["ord"] for e in expand(frontier, live) if e["ord"] not in taken][:size - len(chosen)]
        chosen += got
        depth |= {o: d for o in got}
        taken |= set(got)
        frontier = got
    return chosen, depth, k


def boxcox_weights(sizes: list[int]) -> np.ndarray:
    """G10. Guarantee: one weight per size, Box-Cox(size) / sum, summing to 1 (lambda fitted by maximum likelihood over all of `sizes`); a size of 1 weighs 0. All sizes equal: uniform."""
    from scipy.stats import boxcox
    n = np.asarray(sizes, float)
    if np.ptp(n) == 0:
        return np.full(len(n), 1.0 / len(n))
    y = boxcox(n)[0]
    return y / y.sum()


def sample_communities(catalogue: list[tuple[int, int, str]], k: int, seed: int, shown: set[int], mode: str = "sample") -> list[tuple[int, int, str]]:
    """G10. Require: catalogue = [(community, size, title)] largest first. Guarantee: up to k communities not in `shown`: mode 'sample' draws without replacement by Box-Cox weight (the weights
    are fitted on the WHOLE catalogue and renormalised over what is left; a community of weight 0 is never drawn; fewer than k left means all of them), seeded by `seed`; mode 'top' takes the
    largest. Shown in descending size."""
    w = boxcox_weights([c[1] for c in catalogue])
    left = [i for i, c in enumerate(catalogue) if c[0] not in shown and (mode == "top" or w[i] > 0)]
    if mode == "top":
        pick = left[:k]
    else:
        p = w[left] / w[left].sum() if left else w[left]
        pick = list(np.random.default_rng(seed).choice(left, size=min(k, len(left)), replace=False, p=p)) if left else []
    return sorted((catalogue[i] for i in pick), key=lambda c: -c[1])


def communities_block(batches: list[list[tuple[int, int, str]]], facts: dict[int, str] | None = None) -> str:
    """G10. Guarantee: the communities shown so far, earlier rounds first and the last round's marked (new); no community number is printed (the model cites what it is shown). A community
    with an entry in `facts` {community: 'entity sections . entity sections'} ends its line with it: the entities most characteristic of the community and how many of its sections mention each."""
    facts = facts or {}
    return "\n".join("%s%d sections | %s%s" % ("(new) " if b is batches[-1] and len(batches) > 1 else "      ", size, title, " | " + facts[cid] if cid in facts else "")
                     for b in batches for cid, size, title in b) or "(none)"


def agent_prompt(question: str, global_answer: str, nodes: dict[str, dict], read: dict[str, str], history: list[str], round_no: int, searching: bool, left: int,
                 batches: list | None = None, facts: dict[int, str] | None = None, queries: int = AGENT_QUERIES, hops: int = HOPS, per_query: int = PER_QUERY) -> str:
    """G8, G10, G13. Guarantee: the prompt of one agent turn. A search round (`searching`) lets the agent READ and then SEARCH; the closing round only READ and ANSWER."""
    round_text = ROUND_SEARCH.format(round=round_no, queries=queries, reads=MAX_READS) if searching else ROUND_CLOSE.format(reads=MAX_READS)
    if searching and left == 1:                                             # observed 2026-10-08: a third READ used up the round and the search was lost
        round_text += " THIS IS YOUR LAST REPLY THIS ROUND: reply SEARCH or ANSWER now; anything else loses the search for good."
    return AGENT_PROMPT.format(question=question, global_answer=strip_cluster_tags(global_answer).strip() or "(no community summary bore on the question)",
                               communities=communities_block(batches or [], facts), working=working_block(nodes, read), read=read_block(read), history="\n".join(history) or "(nothing yet)",
                               round_text=round_text, hops=hops, per_query=per_query, left=left)


def run_agent(question: str, global_answer: str, initial: list[dict], tools, ask, queries: int = AGENT_QUERIES, catalogue: list | None = None, k: int = CATALOGUE_K, seed: int = 0,
              mode: str = "sample", facts: dict[int, str] | None = None, hops: int = HOPS, per_query: int = PER_QUERY) -> dict:
    """G8, G9, G10, G11. Require: `initial` = node dicts {key, ord, topic, sim, via, snippet, hop, query, query_text} of the question's subgraph; `tools` has read(key) -> text and
    search(words, seen) -> node dicts for sections not in `seen` (a set of keys); `ask(prompt) -> reply text`; `catalogue` = [(community, size, title)] largest first. Guarantee: {nodes, read, trace,
    stop, shown}: every section seen, the text of each section read, one trace record per reply {round, action, arg, why, result, new}, the community batches shown, and stop 'answered' (the agent
    chose ANSWER) or 'done' (every round ended). There are `queries` search rounds and then one closing round; in each the agent has MAX_READS + 1 replies; a search round ends at its SEARCH, a new
    batch of communities is drawn before it (G10), and a round that never searches loses that search."""
    nodes = {n["key"]: dict(n) for n in initial}
    read: dict[str, str] = {}
    history: list[str] = []
    trace: list[dict] = []
    batches: list[list] = []
    shown: set[int] = set()
    for rnd in range(1, queries + 2):
        searching = rnd <= queries
        if catalogue and searching:
            batches.append(sample_communities(catalogue, k, seed + rnd, shown, mode))
            shown |= {c[0] for c in batches[-1]}
        searched, reads = False, 0
        for left in range(MAX_READS + 1, 0, -1):
            reply = ask(agent_prompt(question, global_answer, nodes, read, history, rnd, searching, left, batches, facts, queries, hops, per_query))
            action, arg, why = parse_action(reply)
            new: list[str] = []
            if action == "ANSWER":
                trace.append({"round": rnd, "action": action, "arg": "", "why": why, "result": "stopped", "new": []})
                return {"nodes": nodes, "read": read, "trace": trace, "stop": "answered", "shown": batches}
            if action is None:
                result = "your reply was not in one of the ACTION forms; nothing was done"
            elif action == "READ" and arg not in nodes:
                result = "[%s] is not one of the sections seen; nothing was done" % arg
            elif action == "READ" and arg in read:
                result = "you have already read [%s]; nothing was done" % arg
            elif action == "READ" and reads >= MAX_READS:
                result = "no reads left this round; nothing was done"
            elif action == "READ":
                read[arg] = tools.read(arg)
                reads += 1
                result = "read in full: %d characters" % len(read[arg])
            elif not searching:
                result = "there is no search left; nothing was done"
            elif not arg:
                result = "SEARCH had no words; nothing was done"
            else:
                for n in tools.search(arg, set(nodes)):
                    if n["key"] not in nodes:
                        nodes[n["key"]] = dict(n)
                        new.append(n["key"])
                result = ("search %d: added %d: %s" % (rnd + 1, len(new), ", ".join("[%s]" % x for x in new))) if new else "search %d: nothing new" % (rnd + 1)
                searched = True
            trace.append({"round": rnd, "action": action, "arg": arg if action in ("READ", "SEARCH") else "", "why": why, "result": result, "new": new})
            history.append("round %d: %s%s -> %s" % (rnd, action or "(no action)", " " + arg if action in ("READ", "SEARCH") else "", result))
            if searched:
                break
        if searching and not searched:
            history.append("round %d: no search was made" % rnd)
            trace.append({"round": rnd, "action": None, "arg": "", "why": "", "result": "no search: this round's search was lost", "new": []})
    return {"nodes": nodes, "read": read, "trace": trace, "stop": "done", "shown": batches}


class Explorer:
    """G8, G13. The agent's database actions over one retrieval `got` of a SectionGraph: it turns section ords into node dicts, remembers which key is which ord, and runs each query's masked walk."""

    def __init__(self, sg: "SectionGraph", got: dict, hops: int = HOPS, per_query: int = PER_QUERY, mode: str = "topup", selected_terms: list[str] | None = None, *, use_graph_hops: bool = True, term_expansion: bool = False, span_encoder=None):
        self.sg, self.got, self.ord, self.queries, self.hops, self.per_query, self.mode, self.stats = sg, got, {}, 1, hops, per_query, mode, {}
        self.selected_terms = selected_terms or []
        self.last_query_text = got["question"]
        self.use_graph_hops = use_graph_hops
        self.term_expansion = term_expansion
        self.span_encoder = span_encoder

    def tag(self, nodes: list[dict], query: int, text: str) -> list[dict]:
        """G11. Guarantee: `nodes` each tagged with the query number and words that led to it."""
        return [{**n, "query": query, "query_text": text} for n in nodes]

    def nodes(self, ords: list[int], via: dict[int, str], qd=None, col: str | None = None) -> list[dict]:
        """Guarantee: a node dict per ord, in order: {key, ord, topic, sim, via, snippet}, `sim` the similarity to the query vector `qd` in `col` (the question's, unless given); the first words are cut at SNIPPET_CHARS with an ellipsis."""
        conn, build = self.sg.conn, self.sg.build
        rows = st.sections(conn, build, ords)
        sim = st.similarity(conn, build, ords, self.got["qd"] if qd is None else qd, col or self.got["col"])
        topics = st.summaries(conn, build, sorted({r["community"] for r in rows.values()}))
        papers = st.paper_titles(conn, sorted({r["doc_id"] for r in rows.values()}))                   # G12: the paper's title, so 'Conclusion' is a conclusion OF something
        out = []
        for o in ords:
            r = rows[o]
            key = "%s#%s" % (r["doc_id"], r["section_idx"])
            self.ord[key] = o
            body = " ".join(r["text"].split())
            out.append({"key": key, "ord": o, "topic": topics[r["community"]]["title"] if r["community"] in topics else "(no summary)", "sim": sim[o],
                        "via": via[o], "snippet": body[:SNIPPET_CHARS] + ("..." if len(body) > SNIPPET_CHARS else "")} | ({"paper": papers[r["doc_id"]]} if r["doc_id"] in papers else {}))
        return out

    def pick(self, words: str, masked: set[int], mode: str | None = None) -> tuple[list[int], dict[int, int], dict, dict]:
        """G13. Guarantee: (chosen, hop, stats, arms): up to `per_query` section ords not in `masked`; {ord: hop} (0 = a hybrid seed); {held, pool, masked}; SectionGraph.ranked's output. Mode
        'mask': the nearest to `words` by dense similarity among the SEARCH_N unmasked hybrid seeds and their neighbours out to `hops` hops (`hop_pool`), nearest first; `masked` in the stats counts
        the shown sections the walk met. Mode 'topup' (the default, operator 2026-10-09): the query's own natural subgraph (the 'mask' walk with nothing masked), minus what is shown, plus as many
        more as were shown, hopped out along vector edges (`top_up`); `masked` in the stats is that count, k."""
        conn, build = self.sg.conn, self.sg.build
        arms = self.sg.ranked(words, self.selected_terms, term_expansion=self.term_expansion, span_encoder=self.span_encoder) if self.term_expansion else self.sg.ranked(words, self.selected_terms)
        if not self.use_graph_hops:
            unmasked = [o for o in arms["ranked"] if o not in masked]
            chosen = unmasked[:self.per_query]
            hop = {o: 0 for o in chosen}
            return chosen, hop, {"held": len(chosen), "pool": len(unmasked), "masked": len(masked)}, arms
        room = HOP_NEIGHBOURS + len(masked)
        if (mode or self.mode) == "topup":
            chosen, hop, stats, _ = self.pick(words, set(), "mask")
            chosen, depth, k = top_up(chosen, masked, lambda ords: self.sg.neighbours(ords, room), self.per_query)
            return chosen, hop | depth, {"held": len(chosen), "pool": stats["pool"], "masked": k}, arms
        seeds = [o for o in arms["ranked"] if o not in masked][:SEARCH_N]
        pool, skipped = hop_pool(seeds, lambda ords: self.sg.neighbours(ords, room), self.hops, HOP_CAP, masked)
        hop = {o: 0 for o in seeds} | {p["ord"]: p["hop"] for p in pool}
        sim = st.similarity(conn, build, list(hop), arms["qd"], arms["col"]) if hop else {}
        chosen = sorted(hop, key=lambda o: -sim[o])[:self.per_query]
        return chosen, hop, {"held": len(chosen), "pool": len(hop), "masked": skipped}, arms

    def walk(self, words: str, query: int, masked: set[int]) -> list[dict]:
        """G13. Guarantee: the subgraph of query number `query` as nodes (`pick`'s ords, each tagged with the query and its hop). self.stats[query] = {words, held, pool, masked}."""
        chosen, hop, stats, arms = self.pick(words, masked)
        self.last_query_text = words
        via = {o: "found by searching '%s'" % words if hop[o] == 0 else "vector edge, hop %d from a section found by '%s'" % (hop[o], words) for o in chosen}
        self.stats[query] = {"words": words} | stats
        return self.tag([{**n, "hop": hop[n["ord"]]} for n in self.nodes(chosen, via, arms["qd"], arms["col"])], query, words)

    def initial(self) -> list[dict]:
        """G13. Guarantee: the question's own subgraph, query 1, nothing masked."""
        return self.walk(self.got["question"], 1, set())

    def read(self, key: str) -> str:
        return st.sections(self.sg.conn, self.sg.build, [self.ord[key]])[self.ord[key]]["text"]

    def search(self, words: str, seen: set[str]) -> list[dict]:
        """G11, G13. Guarantee: the subgraph of the agent's next query (the question is query 1), every section in `seen` masked."""
        self.queries += 1
        return self.walk(words, self.queries, {self.ord[k] for k in seen})


@lru_cache(maxsize=1)
def _modernbert_span_encoder():
    """Lazy-cached CPU ModernBERT-base span encoder for query-time sense disambiguation (G28)."""
    import term_clouds as tc
    return tc.ModernBertSpanEncoder(device="cpu")


def expand_query_terms(
    conn,
    build: int,
    question: str,
    *,
    params: dict | None = None,
    span_encoder=None,
    max_entities: int = 6,
    per_term: int = 3,
    max_expansions: int = 8,
    min_score: float = 0.25,
) -> dict:
    """G28. Expand a question using build-scoped `ppmi_2nd` neighbors and `sect_entity_sense` disambiguation.

    Raises RuntimeError if the build lacks `sect_entity` or `sect_entity_edge (kind='ppmi_2nd')` rows.
    """
    import term_clouds as tc

    has_ent = conn.execute("SELECT EXISTS(SELECT 1 FROM sect_entity WHERE build_id = %s)", (int(build),)).fetchone()[0]
    has_ppmi = conn.execute(
        "SELECT EXISTS(SELECT 1 FROM sect_entity_edge WHERE build_id = %s AND kind = 'ppmi_2nd')", (int(build),)
    ).fetchone()[0]
    if not has_ent or not has_ppmi:
        raise RuntimeError(f"term expansion index unavailable for build {build}")

    inventory = _cached_release_resource(
        ("entity-inventory", int(build)),
        lambda: st.entity_inventory(conn, int(build), max_df=2500),
    )
    matched = tc.match_question_entities(question, inventory, cap=max_entities, max_df=2500)
    if not matched:
        return {
            "matched_entities": [],
            "ppmi_expansions": [],
            "expanded_terms": [],
            "sense_disambiguations": [],
            "sense_boost_ords": [],
        }

    matched_ids = [m["ent_id"] for m in matched]
    nbrs_by_ent = st.entity_neighbors(conn, int(build), matched_ids, kinds=("ppmi_2nd",), top_k=per_term, min_score=min_score)

    q_low = question.lower()
    raw_exps: list[dict] = []
    seen_lower: set[str] = set()
    for m in matched:
        for nb in nbrs_by_ent.get(m["ent_id"], []):
            surf = nb["surface"]
            sl = surf.casefold()
            if sl in seen_lower:
                continue
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(surf)}(?![A-Za-z0-9_])", q_low, re.IGNORECASE):
                continue
            seen_lower.add(sl)
            raw_exps.append({
                "source_ent_id": m["ent_id"],
                "source_surface": m["surface"],
                "ent_id": nb["ent_id"],
                "surface": surf,
                "score": round(float(nb["score"]), 4),
            })
    raw_exps.sort(key=lambda r: (-r["score"], r["surface"].casefold()))
    ppmi_exps = raw_exps[:max_expansions]
    expanded_terms = [r["surface"] for r in ppmi_exps]

    senses_by_ent = st.entity_senses(conn, int(build), matched_ids)
    corpus_mean = None
    if params and params.get("term_cloud_mean") is not None:
        corpus_mean = np.asarray(params["term_cloud_mean"], dtype=np.float32)

    sense_disamb: list[dict] = []
    boost_ords: set[int] = set()
    enc_fn = span_encoder
    for m in matched:
        slist = senses_by_ent.get(m["ent_id"], [])
        if len(slist) < 2:
            continue
        if enc_fn is None:
            enc_obj = _modernbert_span_encoder()
            enc_fn = enc_obj.encode_span
        qvec = enc_fn(question, m["char_start"], m["char_end"], corpus_mean)
        if qvec is None:
            continue
        qvec = np.asarray(qvec, dtype=np.float32)
        qn = float(np.linalg.norm(qvec))
        if qn < 1e-12:
            continue
        qvec = qvec / qn
        best = None
        best_sim = -2.0
        for srow in slist:
            svec = np.asarray(srow["emb"], dtype=np.float32)
            sn = float(np.linalg.norm(svec))
            if sn < 1e-12:
                continue
            sim = float(np.dot(qvec, svec / sn))
            if sim > best_sim:
                best_sim = sim
                best = srow
        if best is not None:
            ex_ords = [int(o) for o in best["exemplar_ords"]]
            boost_ords.update(ex_ords)
            sense_disamb.append({
                "ent_id": m["ent_id"],
                "surface": m["surface"],
                "sense_id": int(best["sense_id"]),
                "n_senses": len(slist),
                "sim": round(best_sim, 4),
                "exemplar_ords": ex_ords,
            })

    return {
        "matched_entities": matched,
        "ppmi_expansions": ppmi_exps,
        "expanded_terms": expanded_terms,
        "sense_disambiguations": sense_disamb,
        "sense_boost_ords": sorted(boost_ords),
    }


def community_term_affinities(selected_terms: list[str], terms_by_community: dict[int, list[dict]]) -> dict[int, float]:
    """G16. Require: selected terms and stored `{term, g2}` records. Guarantee: mean per-term G² normalized to each term's corpus maximum, bounded to [0, 1]."""
    normalized = {term.casefold() for term in selected_terms if isinstance(term, str) and term.strip()}
    maxima: dict[str, float] = {}
    for records in terms_by_community.values():
        for record in records:
            term, score = record["term"], float(record["g2"])
            if term in normalized and score > 0:
                maxima[term] = max(maxima.get(term, 0.0), score)
    if not maxima:
        return {}
    return {
        cid: sum(
            float(record["g2"]) / maxima[record["term"]]
            for record in records
            if record["term"] in maxima
        ) / len(maxima)
        for cid, records in terms_by_community.items()
    }


class SectionGraph:
    """Query the section graph with dense section rows and chunk-level BPE BM25 sparsevec rows.

    Require:
        The live graph and BPE chunk builds, tokenizer, vocabulary, IDF, vectors, and metadata are available.
    Guarantee:
        Dense search ranks graph sections; sparse search reranks chunks before mapping them to graph sections.
    Maintain:
        Selected terms enter only the sparse query; the original question remains the dense and generation input.
    Assert:
        The BPE tokenizer, sparse dimension, vocabulary, and IDF values match the live chunk build metadata.
    """

    def __init__(self, conn, tag: str = "xpa", model_dir: str | None = None, exclude_genre: bool = False,
                 chunk_label: str = "arxiv_sect_bpe", bm25_conn=None, graph_backend: str = "sql",
                 graph_build_id: int | None = None, chunk_build_id: int | None = None):
        if graph_backend not in {"sql", "age"}:
            raise ValueError("graph_backend must be 'sql' or 'age'")
        live = ((row[0], row[1]) if (row := conn.execute(
            "SELECT build_id, params FROM sect_build WHERE build_id=%s AND tag=%s",
            (int(graph_build_id), tag),
        ).fetchone()) else None) if graph_build_id is not None else st.live_build(conn, tag)
        assert live is not None, "no live sect_build for tag %r: run python -u src\\section_store.py --tag %s" % (tag, tag)
        self.conn, self.bm25_conn, (self.build, self.params), self.exclude_genre = conn, bm25_conn or conn, live, exclude_genre
        self.graph_backend = graph_backend
        if graph_backend == "age":
            counts = conn.execute("SELECT n_nodes, n_edges FROM sect_build WHERE build_id = %s", (self.build,)).fetchone()
            if counts is None:
                raise RuntimeError(f"section build {self.build} disappeared during AGE initialization")
            age_graph.require_graph(conn, self.build, int(counts[0]), int(counts[1]))
        if chunk_build_id is None and self.bm25_conn.execute(
            "SELECT to_regclass('public.arxiv_sections') IS NOT NULL AND to_regclass('public.lex_build') IS NULL"
        ).fetchone()[0]:
            self._use_arxiv_sections = True
            self.chunk_build = self.build
            self.chunk_count = int(self.bm25_conn.execute("SELECT count(*) FROM public.arxiv_sections").fetchone()[0])
            self.chunk_params = {"source_graph_build": self.build}
            self.chunk_label = chunk_label
            tok_json = self.bm25_conn.execute("SELECT value FROM public.arxiv_meta WHERE key='tokenizer'").fetchone()[0]
            self.chunk_tokenizer = _chunk_tokenizer(tok_json)
            self.chunk_dim = 26340
            self.chunk_idf_map = dict(self.bm25_conn.execute("SELECT id, idf FROM public.arxiv_terms").fetchall())
            self.chunk_vocab = {}
            self.chunk_col = {}
            self.chunk_idf = np.asarray([self.chunk_idf_map.get(i, 0.0) for i in range(self.chunk_dim)], np.float32)
            self.chunk_section_ord = _cached_release_resource(
                ("section-keys", self.build),
                lambda: {(doc_id, section_idx): ord_ for ord_, doc_id, section_idx in conn.execute(
                    "SELECT ord, doc_id, section_idx FROM sect_node WHERE build_id = %s", (self.build,)).fetchall()},
            )
            self.bm25_coverage = {"graph_sections": len(self.chunk_section_ord), "bm25_sections": self.chunk_count,
                                  "missing_graph_sections": 0, "unmatched_bm25_sections": 0}
        else:
            self._use_arxiv_sections = False
            if chunk_build_id is None:
                chunk_live = sparsevec.live_build(self.bm25_conn, chunk_label)
            else:
                row = self.bm25_conn.execute(
                    "SELECT build_id, n_chunks, params FROM lex_build WHERE label=%s AND build_id=%s AND ready",
                    (chunk_label, int(chunk_build_id)),
                ).fetchone()
                chunk_live = None if row is None else (row[0], row[1], row[2])
            assert chunk_live is not None, "no live BPE chunk build for %r: rebuild it with --label %s --bpe 10000" % (chunk_label, chunk_label)
            self.chunk_build, self.chunk_count, self.chunk_params = chunk_live
            assert self.chunk_params.get("source_graph_build") == self.build, \
                "BM25 generation was built from a different section graph; rebuild the lexical index"
            chunk_tokenizer = self.chunk_params.get("tokenizer", {})
            assert chunk_tokenizer.get("kind") == "bpe" and chunk_tokenizer.get("json"), \
                "live %s build has no frozen BPE tokenizer; rebuild it with the current ingest script" % chunk_label
            self.chunk_label = chunk_label
            self.chunk_tokenizer = _chunk_tokenizer(chunk_tokenizer["json"])
            self.chunk_dim = int(self.chunk_params["bm25"]["dim"])
            # PostgreSQL vocabulary columns are 1-based; query_terms and _literal use zero-based Python columns.
            self.chunk_vocab = _cached_release_resource(
                ("vocab", chunk_label, self.chunk_build),
                lambda: {piece: (col - 1, float(idf)) for col, piece, idf in self.bm25_conn.execute(
                    "SELECT col, piece, idf FROM lex_build_vocab WHERE build_id = %s ORDER BY col",
                    (self.chunk_build,)).fetchall()},
            )
            chunk_cols = {col for col, _ in self.chunk_vocab.values()}
            assert len(self.chunk_vocab) == self.chunk_dim and chunk_cols == set(range(self.chunk_dim)) \
                and all(np.isfinite(idf) for _, idf in self.chunk_vocab.values()), \
                "live BPE chunk vocabulary or IDF does not match its sparsevec dimension"
            self.chunk_col = {piece: col for piece, (col, _) in self.chunk_vocab.items()}
            self.chunk_idf = np.asarray([idf for _, (_, idf) in
                                        sorted(self.chunk_vocab.items(), key=lambda item: item[1][0])], np.float32)
            self.chunk_section_ord = _cached_release_resource(
                ("section-keys", self.build),
                lambda: {(doc_id, section_idx): ord_ for ord_, doc_id, section_idx in conn.execute(
                    "SELECT ord, doc_id, section_idx FROM sect_node WHERE build_id = %s", (self.build,)).fetchall()},
            )
            bm25_keys = _cached_release_resource(
                ("bm25-keys", chunk_label, self.chunk_build),
                lambda: {(doc_id, section_idx) for doc_id, section_idx in self.bm25_conn.execute(
                    "SELECT DISTINCT doc_id, section_idx FROM lex_chunk_meta WHERE label = %s AND build_id = %s",
                    (chunk_label, self.chunk_build)).fetchall()},
            )
            graph_keys = set(self.chunk_section_ord)
            missing_keys = graph_keys - bm25_keys
            self.bm25_coverage = {"graph_sections": len(graph_keys), "bm25_sections": len(bm25_keys),
                                  "missing_graph_sections": len(missing_keys),
                                  "unmatched_bm25_sections": len(bm25_keys - graph_keys)}
            assert not missing_keys, "BM25 metadata is missing %d active graph sections; rebuild from the live section build" % len(missing_keys)
        self.mu = np.asarray(self.params["mu"], np.float32)
        self.dense_model = self.params.get("model", "m2v-jina-v5-nano-256")
        self.dim = int(self.params.get("dim", len(self.mu)))
        self.model = None if (self.dense_model == "nomic-embed-text:latest" and model_dir is None) else _static_model(os.path.expanduser(model_dir or "~/models/m2v-jina-v5-nano-256"))
        self.genre = (_cached_release_resource(
            ("genre", self.build),
            lambda: frozenset(r[0] for r in conn.execute(
                "SELECT cid FROM sect_community WHERE build_id = %s AND genre_flag", (self.build,)).fetchall()),
        ) if exclude_genre else set())
        self.V = np.asarray(self.params["genre_axes"], np.float64) if self.params.get("genre_axes") else None       # G6: the genre axes the dense arm projects out, when the build holds them
        self.small = _cached_release_resource(
            ("small-communities", self.build),
            lambda: frozenset(r[0] for r in conn.execute(
                "SELECT cid FROM sect_community WHERE build_id = %s AND size < 2", (self.build,)).fetchall()),
        )  # Single-section communities are not retrieval candidates.
        self._community_terms = None

    def neighbours(self, seeds: list[int], per_seed: int) -> dict[int, list[dict]]:
        """Return section neighbors through the configured graph store.

        Require: `seeds` belong to this graph build and `per_seed` is a nonnegative cap.
        Guarantee: SQL ordering and result shape for the selected backend.
        Maintain: AGE selection never falls back to relational adjacency.
        Assert: AGE graph identity was validated during initialization.
        """
        if self.graph_backend == "age":
            return age_graph.neighbours(self.conn, self.build, seeds, per_seed)
        return st.neighbours(self.conn, self.build, seeds, per_seed)

    def embed(self, text: str) -> np.ndarray:
        import section_embed as se
        if self.dense_model == "nomic-embed-text:latest":
            import httpx
            import embed_chunks as ec
            r = httpx.post(
                ec.OLLAMA_EMBED_URL,
                json={"model": ec.MODEL, "input": ["search_query: " + text]},
                timeout=30.0,
            )
            r.raise_for_status()
            raw = ec.l2_normalize(np.asarray(r.json()["embeddings"], dtype=np.float32)[:, :self.dim])
            return se.center(raw, self.mu)[0][0]
        return se.center(se.pool(self.model, [text]), self.mu)[0][0]

    def ranked(self, question: str, selected_terms: list[str] | None = None,
               include_references: bool = False, *, term_expansion: bool = False, span_encoder=None) -> dict:
        """G1, G6, G13, G16, G28. Require: original question and optional live Dunning terms. Guarantee: dense rank from the question, lexical rank from question plus terms (and optional ppmi_2nd expansions), fused and community-reweighted order with score trace."""
        expansion = expand_query_terms(
            self.conn, self.build, question, params=self.params, span_encoder=span_encoder
        ) if term_expansion else None
        extra_sparse = expansion["expanded_terms"] if expansion else None
        boost_set = set(expansion["sense_boost_ords"]) if expansion else set()

        requested_terms = list(dict.fromkeys(term.strip().casefold() for term in (selected_terms or []) if isinstance(term, str) and term.strip()))
        if requested_terms and self._community_terms is None:
            self._community_terms = st.community_dunning_terms(self.conn, self.build)
        known_terms = {record["term"] for records in (self._community_terms or {}).values() for record in records}
        selected_terms = [term for term in requested_terms if term in known_terms]
        ignored_terms = [term for term in requested_terms if term not in known_terms]
        q = self.embed(question)
        if self.V is None:
            qd, self.col = q, "emb"
        else:
            import section_genre as sgn
            qd, self.col = sgn.remove_axes(q[None, :], self.V)[0], "emb_b"
        if extra_sparse:
            sparse_orders, sparse_detail = self.reranked_chunk_sections(
                question, selected_terms, include_references=include_references, extra_sparse_terms=extra_sparse
            )
        else:
            sparse_orders, sparse_detail = self.reranked_chunk_sections(
                question, selected_terms, include_references=include_references
            )
        arms = {"dense": st.seeds_dense(self.conn, self.build, qd, POOL, col=self.col), "sparse": sparse_orders}
        fused = rrf(list(arms.values()))
        affinities, community_by_ord = {}, {}
        if selected_terms:
            affinities = community_term_affinities(selected_terms, self._community_terms)
            community_by_ord = st.community_of(self.conn, self.build, [ord_ for ord_, _ in fused])
        details = []
        for ord_, score in fused:
            cid = community_by_ord.get(ord_)
            affinity = affinities.get(cid, 0.0)
            adjusted = score * (1.0 + 0.25 * affinity)
            if ord_ in boost_set:
                adjusted *= 1.15
            details.append({"ord": ord_, "community": cid, "rrf_score": score,
                            "affinity": affinity, "adjusted_score": adjusted,
                            **sparse_detail.get(ord_, {})})
        details.sort(key=lambda row: (-row["adjusted_score"], row["ord"]))
        out = {"q": q, "qd": qd, "col": self.col, "arms": arms, "ranked": [row["ord"] for row in details],
               "selected_terms": selected_terms, "ignored_terms": ignored_terms, "rank_details": details,
               "bm25_coverage": self.bm25_coverage}
        if term_expansion:
            out["term_expansion"] = expansion
        return out

    def reranked_chunk_sections(self, question: str, selected_terms: list[str],
                                include_references: bool = False, *, extra_sparse_terms: list[str] | None = None) -> tuple[list[int], dict[int, dict]]:
        """Retrieve chunk BM25 candidates, rerank locally, then fold to graph sections.

        Require:
            The live BPE chunk build has matching sparsevec rows, vocabulary IDF, tokenizer JSON, and chunk metadata.
        Guarantee:
            Up to 144 unique containing section ords, ordered by adjacency score then original BM25 score.
        Maintain:
            The initial candidate unit remains a chunk; section text is not used until graph expansion/read.
        Assert:
            Every returned section ord belongs to this graph build.
        """
        sparse_extras = list(selected_terms) + list(extra_sparse_terms or [])
        if getattr(self, "_use_arxiv_sections", False):
            import re as _re
            from collections import Counter as _Counter
            import requests as _req
            sparse_query = " ".join([question, *sparse_extras]) if sparse_extras else question
            counts = _Counter(self.chunk_tokenizer.encode(" ".join(_re.findall(r"[a-z0-9]+", sparse_query.lower()))).ids)
            weights = {tid: self.chunk_idf_map[tid] * cnt for tid, cnt in counts.items()
                       if tid in self.chunk_idf_map and self.chunk_idf_map[tid] > 0}
            self.bm25_conn.execute(f"SET hnsw.ef_search = {max(SPARSE_POOL, 100)}")
            sp_rows = []
            if weights:
                sp_lit = "{" + ",".join(f"{tid + 1}:{w:.8g}" for tid, w in sorted(weights.items())) + "}/26340"
                sp_rows = self.bm25_conn.execute(
                    "SELECT doc_id, section_idx, -(sparse <#> %s::sparsevec) AS score "
                    "FROM public.arxiv_sections ORDER BY sparse <#> %s::sparsevec LIMIT %s",
                    (sp_lit, sp_lit, SPARSE_POOL),
                ).fetchall()
            dn_rows = []
            try:
                resp = _req.post(
                    "http://localhost:11434/api/embed",
                    json={"model": "nomic-embed-text:latest", "input": ["search_query: " + sparse_query],
                          "options": {"num_ctx": 2048}, "truncate": False},
                    timeout=(10, 60),
                )
                if resp.status_code != 200:
                    resp = _req.post(
                        "http://localhost:11434/api/embed",
                        json={"model": "nomic-embed-text:latest", "input": ["search_query: " + sparse_query],
                              "options": {"num_ctx": 2048, "num_gpu": 0}, "truncate": False},
                        timeout=(10, 60),
                    )
                resp.raise_for_status()
                vec = np.asarray(resp.json()["embeddings"][0][:192], dtype=np.float32)
                vec = (vec / np.linalg.norm(vec)).astype(np.float16)
                dn_lit = "[" + ",".join(f"{float(x):.6g}" for x in vec) + "]"
                dn_rows = self.bm25_conn.execute(
                    "SELECT doc_id, section_idx, -(dense <#> %s::halfvec) AS score "
                    "FROM public.arxiv_sections ORDER BY dense <#> %s::halfvec LIMIT %s",
                    (dn_lit, dn_lit, SPARSE_POOL),
                ).fetchall()
            except Exception:
                pass
            rrf_scores: dict[int, float] = {}
            bm25_scores: dict[int, float] = {}
            for r, (doc_id, sec_idx, sc) in enumerate(sp_rows, 1):
                s_ord = self.chunk_section_ord.get((doc_id, sec_idx))
                if s_ord is not None:
                    rrf_scores[s_ord] = rrf_scores.get(s_ord, 0.0) + 0.5 / (60.0 + r)
                    bm25_scores[s_ord] = max(bm25_scores.get(s_ord, 0.0), float(sc))
            for r, (doc_id, sec_idx, sc) in enumerate(dn_rows, 1):
                s_ord = self.chunk_section_ord.get((doc_id, sec_idx))
                if s_ord is not None:
                    rrf_scores[s_ord] = rrf_scores.get(s_ord, 0.0) + 0.5 / (60.0 + r)
            ordered = sorted(rrf_scores.items(), key=lambda item: (-item[1], item[0]))[:SPARSE_POOL]
            section_orders = [s_ord for s_ord, _ in ordered]
            detail = {s_ord: {"score": float(sc), "bm25_score": bm25_scores.get(s_ord, 0.0)} for s_ord, sc in ordered}
            return section_orders, detail

        sparse_query = " ".join([question, *sparse_extras]) if sparse_extras else question
        def bpe_terms(text: str) -> list[str]:
            return [piece for word in sparse.tokenize(text) for piece in self.chunk_tokenizer.encode(word).tokens]

        cols, weights = query_terms(sparse_query, self.chunk_col, self.chunk_idf, bpe_terms)
        if not cols:
            return [], {}
        hits = sparsevec.query_generation(self.bm25_conn, self.chunk_label, self.chunk_build,
                                          self.chunk_dim, cols, SPARSE_POOL, weights=weights)
        ords = [ord_ for ord_, score in hits if score > 0.0]
        if not ords:
            return [], {}
        meta = {row[0]: row for row in self.bm25_conn.execute(
            "SELECT ord, doc_id, section_idx, text, is_reference, is_junk FROM lex_chunk_meta "
            "WHERE label = %s AND build_id = %s AND ord = ANY(%s)",
            (self.chunk_label, self.chunk_build, ords)).fetchall()}
        eligible = [(ord_, score, meta[ord_]) for ord_, score in hits
                    if ord_ in meta and not meta[ord_][5] and (include_references or not meta[ord_][4])
                    and (meta[ord_][1], meta[ord_][2]) in self.chunk_section_ord]
        if not eligible:
            return [], {}
        adj = sparse.adjacency_scores([question, *sparse_extras], [row[2][3] for row in eligible], self.chunk_tokenizer)
        ranked = sorted(zip(eligible, adj), key=lambda item: (-item[1]["score"], -item[0][1], item[0][0]))
        section_orders, detail = [], {}
        for (chunk_ord, bm25_score, row), score in ranked:
            section_ord = self.chunk_section_ord[(row[1], row[2])]
            if section_ord in detail:
                continue
            section_orders.append(section_ord)
            detail[section_ord] = {**score, "bm25_score": float(bm25_score), "matched_chunk_ord": int(chunk_ord)}
            if len(section_orders) == SPARSE_POOL:
                break
        assert all(ord_ in self.chunk_section_ord.values() for ord_ in section_orders)
        return section_orders, detail

    def retrieve(self, question: str, k: int = 3, per_seed: int = PER_SEED, m: int = MAX_CANDIDATES, selected_terms: list[str] | None = None, *, use_graph_hops: bool = True, term_expansion: bool = False, span_encoder=None) -> dict:
        """G15, G28. Return the candidates for global scoring: every multi-section community with a draft summary, largest first. `m` remains accepted for call compatibility but no longer caps this global lens."""
        r = self.ranked(question, selected_terms, term_expansion=term_expansion, span_encoder=span_encoder) if term_expansion else self.ranked(question, selected_terms)
        q, qd, arms = r["q"], r["qd"], r["arms"]
        seeds = r["ranked"][:k]
        sub = expand(seeds, self.neighbours(seeds, per_seed)) if use_graph_hops else []
        lab_of = st.community_of(self.conn, self.build, seeds + [s["ord"] for s in sub])
        candidates = [c for c, _, _ in st.community_catalogue(self.conn, self.build)]
        if self.exclude_genre:
            candidates = [c for c in candidates if c not in self.genre]
        seed_set = set(seeds)
        out = {"question": question, "seeds": seeds, "arms": arms, "subgraph": sub, "lab_of": lab_of, "qd": qd, "col": self.col,
               "candidates": candidates, "ranked": r["ranked"], "selected_terms": r["selected_terms"],
               "ignored_terms": r["ignored_terms"], "bm25_coverage": r["bm25_coverage"],
               "seed_scores": [row for row in r["rank_details"] if row["ord"] in seed_set]}
        if term_expansion:
            out["term_expansion"] = r["term_expansion"]
        return out

    def items(self, got: dict, centre_k: int = CENTRE_K, closest_k: int = CLOSEST_K) -> list[dict]:
        """G5, G7. Guarantee: the evidence list for the final step: the centrepoint of each of the top `centre_k` communities (by how many subgraph sections they hold), then the `closest_k`
        subgraph sections nearest the question, each with its key, community and a role line (the community is kept for display, never printed into the prompt)."""
        sub_ords = [s["ord"] for s in got["subgraph"]]
        top = top_communities(got["lab_of"], got["seeds"], sub_ords, centre_k)
        centre = st.centrepoints(self.conn, self.build, [c for c, _ in top], got["col"])
        sim = st.similarity(self.conn, self.build, got["seeds"] + sub_ords, got["qd"], got["col"])
        chosen = choose_sections(got["seeds"], got["subgraph"], centre, top, sim, closest_k)
        rows = st.sections(self.conn, self.build, [c["ord"] for c in chosen])
        key = lambda o: "%s#%s" % (rows[o]["doc_id"], rows[o]["section_idx"])
        out = []
        for c in chosen:
            if c["role"] == "centre":
                role = "typical section of a community that holds %d of the %d sections retrieved" % (c["holds"], c["of"])
            elif c["role"] == "retrieved":
                role = "retrieved, similarity %.2f" % c["sim"]
            else:
                role = "graph neighbour of a retrieved section, similarity %.2f" % c["sim"]
            out.append({"key": key(c["ord"]), "ord": c["ord"], "community": rows[c["ord"]]["community"], "role": role, "text": rows[c["ord"]]["text"]})
        return out


_CE: dict = {}


def cross_scores(question: str, texts: list[str]) -> list[float]:
    """G15. Guarantee: the cross-encoder's logit for each (question, text), in order, 16 pairs per forward pass; a text is cut to the model's 512 tokens (question kept). Relevant pairs
    score about 1 to 9, an unrelated pair about -11."""
    if not _CE:
        for name in ("torchvision", "torchaudio"):               # this environment's torchvision/torchaudio do not match its torch; transformers only needs torch
            sys.modules[name] = None
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        _CE["tok"], _CE["model"] = AutoTokenizer.from_pretrained(CE_DIR), AutoModelForSequenceClassification.from_pretrained(CE_DIR).eval()
    import torch
    out = []
    for i in range(0, len(texts), 16):
        part = texts[i:i + 16]
        batch = _CE["tok"]([question] * len(part), part, padding=True, truncation="only_second", max_length=512, return_tensors="pt")
        with torch.no_grad():
            out += _CE["model"](**batch).logits.squeeze(-1).tolist()
    return out


def passing_communities(scores: list[dict], threshold: float, candidates: set[int]) -> list[int]:
    """G15. Guarantee: the candidate communities holding a section whose score is at/above `threshold`, the one with the best-scoring section first."""
    best: dict[int, float] = {}
    for s in scores:
        if s["score"] >= threshold and s["community"] in candidates:
            best[s["community"]] = max(best.get(s["community"], s["score"]), s["score"])
    return sorted(best, key=lambda c: -best[c])


def global_view(sg: SectionGraph, got: dict, model: str, *, deadline: float | None = None) -> dict:
    """Score fused sections, then summarize passing communities within the caller's deadline.

    Args:
        sg: Graph with live stores and models.
        got: Ranked retrieval result and original question.
        model: OpenRouter textual task model.
        deadline: Optional shared monotonic deadline, never reset per community.

    Returns:
        Relevance scores, accepted/rejected partials, and the reduced global answer.

    Raises:
        TimeoutError: The shared model budget expired.
        ValueError: A model response was empty or unfinished.
    """
    import summarize_clusters as scz
    pool = got["ranked"][:CE_POOL]
    rows = st.sections(sg.conn, sg.build, pool)
    lab = st.community_of(sg.conn, sg.build, pool)
    marks = cross_scores(
        got["question"],
        [
            " ".join(
                grounding.render_spans_text(
                    grounding.select_relevant_spans(
                        got["question"], rows[o]["text"], source_id=o, max_chars=CE_CHARS
                    )
                ).split()
            )
            for o in pool
        ],
    )
    scores = [{"ord": o, "key": "%s#%s" % (rows[o]["doc_id"], rows[o]["section_idx"]), "community": lab.get(o), "score": s} for o, s in zip(pool, marks)]
    threshold = CE_TAU
    selected = passing_communities(scores, threshold, set(got["candidates"]))
    # Finish scoring before starting generation: the generation model writes partial answers; it does not repeat the gate.
    partials, rejected, unparsed = [], [], 0
    best = {c: [s for s in sorted(scores, key=lambda s: -s["score"]) if s["community"] == c and s["score"] >= threshold][:PARTIAL_SECTIONS] for c in selected}
    for page in st.summary_batches(sg.conn, sg.build, selected, 32):
        for c, rec in page.items():
            shown = "\n\n".join(
                "[%s] %s"
                % (
                    s["key"],
                    " ".join(
                        grounding.render_spans_text(
                            grounding.select_relevant_spans(
                                got["question"],
                                rows[s["ord"]]["text"],
                                source_id=s["key"],
                                max_chars=PARTIAL_CHARS,
                            )
                        ).split()
                    ),
                )
                for s in best[c]
            )
            reply = scz.chat(model, PARTIAL_PROMPT.format(question=got["question"], cid=c, size=rec["size"],
                                                          title=rec["title"], summary=rec["summary"], sections=shown), deadline=deadline)["content"]
            relevant, text = parse_map(reply)
            if relevant:
                partials.append((c, text))
            else:                                    # G15: a refusal is never evidence; it is kept for audit (the score said relevant, the summary's own reader said not)
                rejected.append({"community": c, "verdict": "unparsed" if relevant is None else "NO", "reply": reply})
                unparsed += relevant is None
    partials.sort(key=lambda p: selected.index(p[0]))            # best-scoring section's community first
    return {"partials": partials, "not_relevant": len(scores) - sum(1 for s in scores if s["score"] >= threshold), "unparsed": unparsed, "partials_rejected": rejected,
            "section_scores": scores, "section_threshold": threshold, "question_rejected": rejection_reason(scores, threshold),
            "global_answer": scz.chat(model, reduce_prompt(got["question"], partials), deadline=deadline)["content"] if partials else ""}


def rejection_reason(scores: list[dict], threshold: float) -> str:
    """G15. Guarantee: '' when at least one section passed the cross-encoder cut; else the sentence that rejects the question. Only the cross-encoder rejects: a community whose partial said
    RELEVANT: NO is left out of the global view, and a question whose passing sections had no partial to show goes on with an empty global view (observed 2026-10-13: the memory question's six passing
    sections were all in one community, c21, and its summary's NO rejected the question; nothing is substituted for the missing global view)."""
    if any(s["score"] >= threshold for s in scores):
        return ""
    best = max(scores, key=lambda s: s["score"]) if scores else None
    top = " (best %.2f, %s, pass score %.2f)" % (best["score"], best["key"], threshold) if best else ""
    return "Question rejected: no section passed the cross-encoder relevance check%s." % top


def answer(sg: SectionGraph, question: str, k: int = 3, model: str | None = None, per_seed: int = PER_SEED, m: int = MAX_CANDIDATES, certified_terms: bool = False, *, verifier=None, use_graph_hops: bool = True, term_expansion: bool = False, span_encoder=None) -> dict:
    """Answer directly from the loaded graph and retained evidence.

    Args:
        sg: Matching live graph and lexical generation with its query encoder loaded.
        question: User question.
        k: Hybrid seed count.
        model: Textual OpenRouter model, or the shared client's default.
        per_seed: Neighbours retained per seed.
        m: Candidate community limit.
        certified_terms: G27. True reads the human-certified definitions the question uses and adds them to the final prompt.

    Returns:
        Retrieval, global synthesis, source keys, and the G22 final comparison; a rejection has no evidence. With
        `certified_terms`, the key of the same name lists the store ids and names behind the definitions.

    Raises:
        ValueError: An internal model completion is empty or unfinished.
        urllib.error.HTTPError: The upstream textual model request fails.
        RuntimeError: `certified_terms` is true and the certified term store cannot be read (see `certified_definitions`).
    """
    import summarize_clusters as scz
    model = model or scz.MODEL
    definitions, matched = certified_definitions(question) if certified_terms else ("", [])     # G27: read first so a broken store fails before any retrieval
    extra = {"certified_terms": matched} if certified_terms else {}
    ret_kw = {}
    if not use_graph_hops:
        ret_kw["use_graph_hops"] = False
    if term_expansion:
        ret_kw["term_expansion"] = True
        ret_kw["span_encoder"] = span_encoder
    got = sg.retrieve(question, k, per_seed, m, **ret_kw)
    glob = global_view(sg, got, model)
    if glob["question_rejected"]:
        return {**got, **glob, "final": glob["question_rejected"], "evidence": [], **extra}
    items = sg.items(got)
    grounding_report: dict = {}
    final = keep_grounded_sentences(
        scz.chat(model, answer_prompt(question, glob["global_answer"], items, definitions=definitions), max_tokens=ANSWER_TOKENS)["content"],
        items,
        verifier=verifier,
        abstention_text=grounding.DEFAULT_ABSTENTION if verifier is not None else "",
        report_out=grounding_report,
    )
    return {**got, **glob, "final": final, "grounding_report": grounding_report, "evidence": [{"key": i["key"], "ord": i["ord"], "role": i["role"]} for i in items], **extra}


def traversal_summary(run: dict, entities: list[tuple[str, int]], by_community: list[dict] | None = None, walks: dict[int, dict] | None = None, hops: int = HOPS,
                      per_query: int = PER_QUERY) -> dict:
    """G8, G13. Guarantee: {hops, size, per_hop, read, stop, entities, by_community, queries, walks, per_query}: the hops each query was asked to walk, the number of sections seen, how many each hop
    holds (index = hop; padded to `hops`), the number read, why the traversal ended, the entity composition of the whole subgraph (surface, sections mentioning it) and the same broken out by community
    (section_store.subgraph_entities_by_community), the number of queries run, each query's walk {query, words, held, pool, masked} (Explorer.stats, in query order) and the size asked of each.
    This is what the query strip prints."""
    per_hop = np.bincount([n["hop"] for n in run["nodes"].values()], minlength=hops + 1).tolist()
    return {"hops": hops, "size": len(run["nodes"]), "per_hop": per_hop, "read": len(run["read"]), "stop": run["stop"], "entities": entities, "by_community": by_community or [],
            "queries": len({n.get("query", 1) for n in run["nodes"].values()}), "walks": [{"query": q} | w for q, w in sorted((walks or {}).items())], "per_query": per_query}


def subgraph_order(nodes: dict[str, dict], read: dict[str, str], centre: dict[int, int], top: list[tuple[int, int]], sim: dict[int, float], centre_keys: dict[int, str] | None = None) -> list[dict]:
    """G14. Require: nodes = every section the traversal saw, {key: {ord, query, hop, ...}}; read = {key: text}; centre = {community: centrepoint ord}; top = top_communities' output over all of
    them; sim = {ord: similarity to the QUESTION}; centre_keys = {ord: key} for a centrepoint the traversal did not see. Guarantee: [{key, ord, role}] -- the evidence of the final interpretation, in
    this order: every section the agent read (it chose them), the centrepoint of each top community not already in the list (seen or not: a community's typical section is framing, and
    a centrepoint outside the subgraph was dropped once, 2026-10-09, for 2 of 3 top communities), then every other section of every query's subgraph, nearest the question first (ties by key).
    Nothing the traversal saw is left out."""
    key_of = {n["ord"]: k for k, n in nodes.items()} | (centre_keys or {})
    out = [{"key": k, "ord": nodes[k]["ord"], "role": "read by the agent"} for k in read]
    used = {o["ord"] for o in out}
    for c, n in top:
        if c in centre and centre[c] not in used and centre[c] in key_of:
            used.add(centre[c])
            out.append({"key": key_of[centre[c]], "ord": centre[c], "role": "typical section of a community that holds %d of the %d sections seen" % (n, len(nodes))})
    rest = sorted((k for k, n in nodes.items() if n["ord"] not in used), key=lambda k: (-sim[nodes[k]["ord"]], k))
    return out + [{"key": k, "ord": nodes[k]["ord"], "role": "query %d, hop %d, similarity %.2f" % (nodes[k].get("query", 1), nodes[k]["hop"], sim[nodes[k]["ord"]])} for k in rest]


def answer_chars(n_sections: int, budget: int = ANSWER_BUDGET_CHARS) -> int:
    """Bound each final-prompt source block while retaining the whole traversal inventory.

    Args:
        n_sections: Number of sections included in final synthesis.
        budget: Shared character budget across those section blocks.

    Returns:
        Per-section character cap, bounded by the configured floor and READ_CHARS ceiling.

    Require: `n_sections` is zero or positive and `budget` is positive.
    Guarantee: each source block is cut visibly by `sections_block` when over the cap.
    Maintain: the evidence list retains every section; only prompt text is shortened.
    Assert: invalid section counts or budgets fail at the caller boundary.
    """
    assert n_sections >= 0 and budget > 0
    return max(MIN_SECTION_CHARS, min(READ_CHARS, budget // max(n_sections, 1)))


def render_query_community_map(sg: SectionGraph, result: dict, base_path: str, output_path: str) -> str:
    """Render the current retrieval result on its pinned corpus UMAP.

    Require: result contains retrieval, accepted global communities, traversal, and evidence ordinals.
    Guarantee: return a PNG with this query panel above the unchanged three-example map.
    Maintain: coordinates, labels, summaries, and section rows come from `sg.build`.
    Assert: every ordinal drawn has metadata in the same build snapshot.
    Called by: `agent_answer` after global relevance and traversal are complete.
    Depends on: `section_store`, `section_query_panel`, and the request-local graph connection.

    Args:
        sg: Request-local graph with a pinned build and open database connection.
        result: Query panel contract consumed by `section_query_panel`.
        base_path: Static UMAP and three-example image.
        output_path: Unique image destination owned by this API request.

    Returns:
        Absolute path to the request-specific PNG.

    Raises:
        KeyError: A referenced ordinal or community lacks metadata in the pinned build.
        OSError: The base image cannot be read or the output cannot be written.
    """
    import section_query_panel as panel
    import section_store as store

    ords = set(result["seeds"])
    ords.update(row["ord"] for row in result.get("subgraph", []))
    ords.update(row["ord"] for row in result.get("evidence", []))
    ords.update(node["ord"] for node in result.get("nodes", []))
    rows = {ord_: {"doc_id": doc_id, "section_idx": section_idx, "section_title": title, "community": community}
            for ord_, doc_id, section_idx, title, community in sg.conn.execute(
                "SELECT ord, doc_id, section_idx, section_title, community FROM sect_node "
                "WHERE build_id = %s AND ord = ANY(%s)", (sg.build, sorted(ords))
            ).fetchall()}
    cids = {cid for cid, _ in result.get("partials", [])}
    cids.update(row["cid"] for row in (result.get("traversal") or {}).get("by_community", []))
    summaries = store.summaries(sg.conn, sg.build, sorted(cids)) if cids else {}
    communities = {cid: {"title": row["title"], "size": row["size"]} for cid, row in summaries.items()}
    titles = store.paper_titles(sg.conn, sorted({row["doc_id"] for row in rows.values()}))
    points = np.asarray(sg.conn.execute(
        "SELECT x, y, community FROM sect_node WHERE build_id = %s ORDER BY ord", (sg.build,)
    ).fetchall(), dtype=np.float64)
    assert len(points) > 0 and len(rows) == len(ords)
    return panel.render_request_map(base_path, output_path, result, rows, communities,
                                    points[:, :2], points[:, 2].astype(int), titles=titles)


def agent_answer(sg: SectionGraph, question: str, k: int = 3, model: str | None = None, per_seed: int = PER_SEED, m: int = MAX_CANDIDATES, agent_model: str | None = None,
                 catalogue_mode: str = "sample", hops: int = HOPS, queries: int = AGENT_QUERIES, per_query: int = PER_QUERY, selected_terms: list[str] | None = None,
                 deadline: float | None = None, community_map_image: str | None = None,
                 community_map_output: str | None = None, community_map_question: str | None = None, certified_terms: bool = False, *, verifier=None, use_graph_hops: bool = True, term_expansion: bool = False, span_encoder=None) -> dict:
    """Investigate the question and compare its evidence for the API's agent endpoint.

    Args:
        sg: Matching live graph and lexical generations with query encoding available.
        question: User question, unchanged by selected lexical terms.
        k: Hybrid seed count.
        model: Textual model for community and final synthesis.
        per_seed: Neighbours retained per seed.
        m: Candidate community limit.
        agent_model: Action model; defaults to model.
        catalogue_mode: Sample communities, show top communities, or disable the catalogue.
        hops: Expansion depth for each query's subgraph.
        queries: Additional search allowance.
        per_query: Sections exposed per search.
        selected_terms: Validated community terms used by lexical ranking.
        deadline: Absolute monotonic deadline shared across every model call.
        community_map_image: Optional static UMAP and three-example base image.
        community_map_output: Optional unique output path for the request-specific composite image.
        community_map_question: Optional original user wording when history resolution rewrites retrieval text.
        certified_terms: G27. True reads the human-certified definitions the question uses and adds them to the final prompt only.

    Returns:
        Retrieval and synthesis plus agent trace, traversal, and evidence keys. Agent-read sections
        precede remaining evidence (G9/G14); G22 final synthesis uses its own completion allowance.
        With `certified_terms`, the key of the same name lists the store ids and names behind the definitions.

    Raises:
        TimeoutError: The shared request budget expires.
        ValueError: An internal model returns unusable task text.
        urllib.error.HTTPError: The upstream textual model request fails.
        RuntimeError: `certified_terms` is true and the certified term store cannot be read (see `certified_definitions`).

    Called by: `arxiv_rag_api.agent_ep` and the offline query-panel generator.
    Depends on: `SectionGraph`, the selected generation model, and optional local map assets.
    """
    import zlib
    import summarize_clusters as scz
    model = model or scz.MODEL
    agent_model = agent_model or model
    definitions, matched = certified_definitions(question) if certified_terms else ("", [])     # G27: read first so a broken store fails before any retrieval
    extra = {"certified_terms": matched} if certified_terms else {}
    started = time.monotonic()
    ret_kw = {}
    if not use_graph_hops:
        ret_kw["use_graph_hops"] = False
    if term_expansion:
        ret_kw["term_expansion"] = True
        ret_kw["span_encoder"] = span_encoder
    got = sg.retrieve(question, k, per_seed, m, selected_terms, **ret_kw)
    LOG.info("Graph stage=retrieval elapsed=%.2fs seeds=%d", time.monotonic() - started, len(got["seeds"]))
    glob = global_view(sg, got, model, deadline=deadline)
    LOG.info("Graph stage=global elapsed=%.2fs passing=%d", time.monotonic() - started,
             sum(row["score"] >= glob["section_threshold"] for row in glob["section_scores"]))
    if community_map_image and not community_map_output:
        raise ValueError("community_map_output is required when request-specific map synthesis is enabled")
    if glob["question_rejected"]:                    # G15: no agent, no evidence, no answer
        rejected = {**got, **glob, "final": glob["question_rejected"], "evidence": [], "traversal": None,
                    "agent": {"nodes": {}, "read": {}, "trace": [], "stop": "rejected", "shown": []}, **extra}
        if community_map_image:
            render_query_community_map(sg, {**rejected, "question": community_map_question or question,
                                            "retrieval_question": question if community_map_question and community_map_question != question else None,
                                            "nodes": [], "map_context_only": True},
                                       community_map_image, community_map_output)
        return rejected
    ex = Explorer(sg, got, hops, per_query, selected_terms=got["selected_terms"], use_graph_hops=use_graph_hops, term_expansion=term_expansion, span_encoder=span_encoder)
    run = run_agent(question, glob["global_answer"], ex.initial(), ex, lambda p: scz.chat(agent_model, p, deadline=deadline)["content"], queries,
                    catalogue=None if catalogue_mode == "none" else st.community_catalogue(sg.conn, sg.build), seed=zlib.crc32(question.encode()), mode=catalogue_mode,
                    facts=st.community_entity_lines(sg.conn, sg.build), hops=hops, per_query=per_query)
    seen = [n["ord"] for n in run["nodes"].values()]
    traversal = traversal_summary(run, st.subgraph_entities(sg.conn, sg.build, seen), st.subgraph_entities_by_community(sg.conn, sg.build, seen), ex.stats, hops, per_query)
    lab = st.community_of(sg.conn, sg.build, seen)
    top = top_communities(lab, [], seen, CENTRE_K)
    centre = st.centrepoints(sg.conn, sg.build, [c for c, _ in top], got["col"])
    sim = st.similarity(sg.conn, sg.build, seen, got["qd"], got["col"])
    out_of = [o for o in centre.values() if o not in set(seen)]
    away = st.sections(sg.conn, sg.build, out_of) if out_of else {}
    order = subgraph_order(run["nodes"], run["read"], centre, top, sim | {o: 0.0 for o in out_of}, {o: "%s#%s" % (r["doc_id"], r["section_idx"]) for o, r in away.items()})
    text = st.sections(sg.conn, sg.build, [o["ord"] for o in order if o["role"] != "read by the agent"])
    lab |= {o: r["community"] for o, r in away.items()}
    items = [{"key": o["key"], "ord": o["ord"], "community": lab[o["ord"]], "role": o["role"],
              "text": run["read"][o["key"]] if o["role"] == "read by the agent" else text[o["ord"]]["text"]} for o in order]
    LOG.info("Graph stage=traversal elapsed=%.2fs sections=%d stop=%s", time.monotonic() - started, len(items), run["stop"])
    final_prompt = answer_prompt(question, glob["global_answer"], items, answer_chars(len(items)), definitions=definitions)
    image_path = None
    if community_map_image:
        map_result = {**got, **glob, "question": community_map_question or question,
                      "retrieval_question": question if community_map_question and community_map_question != question else None,
                      "final": "", "evidence": items,
                      "traversal": traversal, "nodes": [
                          {"ord": node["ord"], "key": key, "hop": node["hop"], "query": node.get("query", 1),
                           "words": node.get("query_text", "")}
                          for key, node in run["nodes"].items()
                      ], "shown_communities": sum(len(batch) for batch in run["shown"]),
                      "map_context_only": True}
        image_path = render_query_community_map(sg, map_result, community_map_image, community_map_output)
        final_prompt += (
            "\n\nAttached visual context: its top panel is generated from this request's actual question, "
            "retrieval, accepted global communities, and live global community summary. The lower corpus "
            "map and three example panels are stable reference context. If the panel distinguishes the "
            "submitted question from retrieval wording, the summary corresponds to that retrieval wording. "
            "Read the top panel as a visual "
            "summary of this query's global result and graph location, not as source evidence; base factual "
            "claims and citations only on the retrieved source sections above."
        )
    grounding_report: dict = {}
    final = keep_grounded_sentences(
        scz.chat(
            model, final_prompt, deadline=deadline, max_tokens=ANSWER_TOKENS,
            image_path=image_path, retry_truncated=True,
        )["content"],
        items,
        verifier=verifier,
        abstention_text=grounding.DEFAULT_ABSTENTION if verifier is not None else "",
        report_out=grounding_report,
    )
    LOG.info("Graph stage=complete elapsed=%.2fs evidence=%d", time.monotonic() - started, len(items))
    return {**got, **glob, "final": final, "grounding_report": grounding_report, "agent": run, "traversal": traversal, "evidence": [{"key": i["key"], "ord": i["ord"], "role": i["role"]} for i in items], **extra}
