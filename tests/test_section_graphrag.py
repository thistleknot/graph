"""Pins src/section_graphrag.py guards G1-G5, G22 and G27 on hand-built neighbours and prompts. No model, no network, no database (the SQL side is pinned in test_section_store.py).

Run:  pytest tests/test_section_graphrag.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import section_graphrag as g


def nb(*pairs):
    return [{"ord": o, "weight": w} for o, w in pairs]


def test_rrf_item_in_two_lists_beats_item_in_one():
    assert g.rrf([[7, 8], [9, 7]])[0][0] == 7


def test_expand_ranks_by_rrf_over_seed_lists_and_keeps_the_strongest_weight_and_the_seeds_that_reach_it():
    neigh = {0: nb((1, 3.0), (2, 1.0)), 4: nb((2, 2.0), (5, 1.5))}
    got = g.expand([0, 4], neigh)
    assert [e["ord"] for e in got] == [2, 1, 5]                           # 2 is in both lists, then 1 (rank 1 of seed 0), then 5 (rank 2 of seed 4)
    two = got[0]
    assert two["via"] == [0, 4] and two["weight"] == 2.0                  # the stronger of its two edges
    assert got[1]["via"] == [0] and got[2]["via"] == [4]


def test_expand_with_no_edges_is_empty():
    assert g.expand([3], {3: []}) == [] and g.expand([3], {}) == []


def test_candidates_drop_genre_keep_seed_order_then_subgraph_then_summary_and_cap():
    lab_of = {0: 0, 1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
    got = g.candidate_communities(lab_of, {1}, seeds=[0, 2], sub=[3, 4], by_summary=[4, 5, 3], cap=10)
    assert got == [0, 2, 3, 4, 5]                  # community 1 is out, and 4 and 3 are not repeated
    assert g.candidate_communities(lab_of, set(), [0], [2], [5], cap=2) == [0, 1]
    assert g.candidate_communities(lab_of, {1}, [2], [], [], cap=5) == []      # a genre-only world gives no candidate when the caller excludes them


def test_top_communities_rank_by_subgraph_members_then_first_seen():
    lab_of = {0: 5, 1: 5, 2: 7, 3: 7, 4: 7, 5: 9, 6: 3}
    assert g.top_communities(lab_of, [0, 2], [1, 3, 4, 5, 6], k=3, min_members=1) == [(7, 3), (5, 2), (9, 1)]       # 7 holds three, 5 two, then 9 (seen before 3)
    assert g.top_communities(lab_of, [0, 2], [1, 3, 4, 5, 6], k=3) == [(7, 3), (5, 2)]                                # 9 and 3 hold one each: below the default minimum
    assert g.top_communities(lab_of, [5, 6], [], k=3, min_members=1) == [(9, 1), (3, 1)]              # equal counts: seed order decides
    assert g.top_communities(lab_of, [0], [], k=3) == [(5, 1)]                                         # nothing reaches the minimum: the single best community stays


def test_top_communities_leave_out_a_community_holding_fewer_than_the_minimum_of_the_subgraph():
    lab_of = {0: 5, 1: 5, 2: 5, 3: 7, 4: 9}
    assert g.top_communities(lab_of, [0, 3], [1, 2, 4], k=3) == [(5, 3)]                               # 7 and 9 hold 1 each: out
    assert g.top_communities(lab_of, [0, 3], [1, 2, 4], k=3, min_members=1) == [(5, 3), (7, 1), (9, 1)]


def test_choose_sections_puts_centrepoints_first_then_the_closest_by_similarity_never_repeating_a_centrepoint():
    sub = [{"ord": 10, "via": [1]}, {"ord": 11, "via": [2]}, {"ord": 12, "via": [1, 2]}]
    sim = {1: 0.50, 2: 0.80, 10: 0.70, 11: 0.20, 12: 0.60}
    got = g.choose_sections([1, 2], sub, centre={5: 99, 7: 2}, top=[(5, 3), (7, 2)], sim=sim, closest_k=3)
    assert [(c["ord"], c["role"]) for c in got] == [(99, "centre"), (2, "centre"), (10, "neighbour"), (12, "neighbour"), (1, "retrieved")]
    assert got[0]["holds"] == 3 and got[0]["of"] == 5
    assert [c["ord"] for c in got[2:]] == [10, 12, 1]                    # 0.70, 0.60, 0.50; section 2 (0.80) is a centrepoint already, section 11 (0.20) is cut by closest_k


def test_choose_sections_skips_a_community_without_a_centrepoint_and_handles_no_subgraph():
    got = g.choose_sections([1], [], centre={}, top=[(5, 1)], sim={1: 0.4}, closest_k=2)
    assert [(c["ord"], c["role"]) for c in got] == [(1, "retrieved")]


def test_parse_map_reads_the_first_line_and_only_a_yes_carries_an_answer():
    assert g.parse_map("RELEVANT: YES\nIt drafts tokens.\nThen verifies.") == (True, "It drafts tokens.\nThen verifies.")
    assert g.parse_map("  relevant : no\nThis summary is about something else.") == (False, "")
    assert g.parse_map("Relevant: Yes - extra words\nBody") == (True, "Body")


def test_parse_map_does_not_take_a_disclaimer_buried_in_content_for_relevance():
    leak = "The cluster covers RLHF methods.\n\nThis summary does not contain information about long-term memory."
    assert g.parse_map(leak) == (None, leak)                             # no header: unparsed, never counted relevant
    assert g.parse_map("RELEVANT: NO\nThis summary does not contain information about memory.")[0] is False
    assert g.parse_map("")[0] is None


def test_prompts_carry_the_cluster_tags_and_the_question():
    rec = {"community": 12, "size": 40, "title": "Speculative decoding", "summary": "Drafts tokens with a small model."}
    p = g.map_prompt("how to speed up decoding", rec)
    assert "how to speed up decoding" in p and "Cluster 12 (40 sections)" in p and "RELEVANT: YES or RELEVANT: NO" in p
    r = g.reduce_prompt("q", [(12, "a one"), (7, "a two ")])
    assert "[c12] a one" in r and "[c7] a two" in r


def test_sections_block_cuts_visibly_never_silently_and_prints_no_community_number():
    items = [{"key": "2401.1#3", "community": 5, "role": "retrieved", "text": "x" * 50},
             {"key": "2401.2#1", "community": 6, "role": "neighbour", "text": "short"}]
    out = g.sections_block(items, section_chars=20)
    assert "[2401.1#3] (retrieved)" in out and "community" not in out
    assert "[... cut: 20 of 50 characters shown]" in out
    assert "short" in out and out.count("[... cut") == 1


def test_answer_prompt_says_so_when_no_summary_bore_on_the_question():
    p = g.answer_prompt("q", "  ", [{"key": "k#1", "community": 1, "role": "retrieved", "text": "body"}])
    assert "(no community summary bore on the question)" in p and "[k#1]" in p
    assert "map the question's requested dimensions to evidence" in p
    assert "distinguish what the approaches do" in p and "how sources classify their variants" in p
    assert "A taxonomy is an organizing view of the methods" in p
    assert "When a term has different meanings across fields" in p
    assert "only when it concerns an explicit part of the question" in p
    assert "Do not add generic caveats about unrelated topics" in p
    assert "Every bracketed citation must exactly match a section key printed in the SUBGRAPH" in p
    assert "replace them with labels such as [GLOBAL view]" in p
    reduce = g.reduce_prompt("q", [(1, "answer [c1]")])
    assert "only when it is an explicit part of the question" in reduce
    assert "generic caveats about unrelated topics" in reduce
    agent = g.agent_prompt("q", "", {}, {}, [], 1, (3,), 3)
    assert "what the approaches do" in agent and "how sources classify their variants" in agent
    assert "A classification is one view of the methods" in agent
    assert "When a term has different meanings across fields" in agent


def test_final_synthesis_preserves_comparison_contract_and_has_its_own_completion_allowance(monkeypatch):
    """G22. Guarantee: final answers get comparison room without changing shared defaults."""
    import types
    import summarize_clusters as scz
    calls = []

    def chat(model, prompt, **kwargs):
        calls.append((prompt, kwargs))
        return {"content": "Supported result [fixture#2]."}

    items = [{"key": "fixture#2", "ord": 2, "role": "retrieved", "text": "Explicit criteria and named methods."}]
    sg = types.SimpleNamespace(retrieve=lambda *args: {}, items=lambda got: items)
    monkeypatch.setattr(g, "global_view", lambda *args: {"global_answer": "", "question_rejected": ""})
    monkeypatch.setattr(scz, "chat", chat)
    for question in ("Compare control methods", "Compare optimizer targets", "Compare scheduling supervision"):
        result = g.answer(sg, question, model="selected/model")
        assert result["final"] == "Supported result [fixture#2]."
        prompt, options = calls[-1]
        assert options == {"max_tokens": 4096}
        assert "EXACT SOURCE NAMES" in prompt and "EVERY row's Evidence cell" in prompt
        assert "not reported" in prompt and "distillation" in prompt
        assert "Canonical source inventory" in prompt and "- fixture" in prompt
        assert "Additional retrieved approaches" in prompt
    assert scz.MAX_TOKENS == 1024


def test_explorer_and_retrieve_with_use_graph_hops_false_skip_neighbours(monkeypatch):
    calls = {"neighbours": 0}
    monkeypatch.setattr(g.st, "community_of", lambda *a: {})
    monkeypatch.setattr(g.st, "community_catalogue", lambda *a: [])

    class _FakeSG:
        conn = None
        build = 1
        col = "emb"
        exclude_genre = False
        genre = set()

        def ranked(self, _q, _terms=None):
            return {"q": None, "qd": None, "arms": {}, "ranked": [10, 20, 30, 40, 50], "selected_terms": [], "ignored_terms": [], "bm25_coverage": 1.0, "rank_details": []}

        def neighbours(self, _seeds, _per_seed):
            calls["neighbours"] += 1
            return {}

    sg = _FakeSG()
    got = g.SectionGraph.retrieve(sg, "q?", k=2, use_graph_hops=False)
    assert got["subgraph"] == []
    assert calls["neighbours"] == 0

    ex = g.Explorer(sg, {"question": "q?"}, per_query=3, use_graph_hops=False)
    chosen, hop, stats, _ = ex.pick("q?", masked={20})
    assert chosen == [10, 30, 40]
    assert hop == {10: 0, 30: 0, 40: 0}
    assert stats["held"] == 3
    assert calls["neighbours"] == 0


def test_answer_discards_sentences_with_non_evidence_citations():
    items = [{"key": "arxiv/2401_00001#2"}, {"key": "arxiv/2401_00002#3"}]
    answer = "Grounded point [arxiv/2401_00001#2]. Uncited point [GLOBAL view]. Combined point [arxiv/2401_00002#3, arxiv/2401_00001#2]."
    assert g.keep_grounded_sentences(answer, items) == (
        "Grounded point [arxiv/2401_00001#2]. Combined point [arxiv/2401_00002#3, arxiv/2401_00001#2]."
    )
    assert g.keep_grounded_sentences("Memory can be parametric vs. latent [unknown#3]. Kept [arxiv/2401_00001#2].", items) == (
        "Kept [arxiv/2401_00001#2]."
    )


def test_cluster_tags_never_reach_the_answer_or_agent_prompt_but_section_keys_do():
    glob = "Memory is stored as episodes [c21]. Retrieval can be active [c21, c44] or passive [arxiv/2308_11432#3]."
    assert g.strip_cluster_tags(glob) == "Memory is stored as episodes. Retrieval can be active or passive [arxiv/2308_11432#3]."
    item = [{"key": "k#1", "community": 1, "role": "retrieved", "text": "body"}]
    node = {"key": "k#1", "topic": "t", "sim": 0.1, "via": "retrieved", "snippet": "s", "hop": 0}
    for p in (g.answer_prompt("q", glob, item), g.agent_prompt("q", glob, {"k#1": node}, {}, [], 1, (3,), 3)):
        assert "[c21" not in p and "[c44" not in p and "Memory is stored as episodes." in p and "[arxiv/2308_11432#3]" in p


def test_parse_action_reads_the_first_line_strips_key_brackets_and_finds_the_why():
    assert g.parse_action("ACTION: READ [arxiv/2401_1#7]\nWHY: the method is described here") == ("READ", "arxiv/2401_1#7", "the method is described here")
    assert g.parse_action("action: read `a#1`\n\nwhy: more like it") == ("READ", "a#1", "more like it")
    assert g.parse_action("ACTION: SEARCH  kv cache eviction  \nWHY: spread") == ("SEARCH", "kv cache eviction", "spread")        # a search keeps its words whole, quotes and brackets included
    assert g.parse_action("ACTION: ANSWER") == ("ANSWER", "", "")


def test_parse_action_rejects_anything_not_an_action_on_the_first_line():
    for bad in ["I will read the first one.\nACTION: READ a#1", "ACTION: DELETE a#1", "ACTION: EXPAND a#1", "ACTION: PLAN\nHOP 3: EXPAND a#1", "READ a#1", ""]:      # hops are not the agent's to plan any more
        assert g.parse_action(bad) == (None, bad, "")


def test_a_community_passes_on_one_section_at_or_above_the_cut_best_score_first_and_only_if_it_is_a_candidate_G15():
    scores = [{"community": 5, "score": 6.0}, {"community": 5, "score": 9.5}, {"community": 7, "score": 5.116}, {"community": 9, "score": 5.115}, {"community": 11, "score": 12.0}, {"community": None, "score": 20.0}]
    assert g.passing_communities(scores, 5.116, {5, 7, 9}) == [5, 7]               # 9 is just under the cut, 11 is not a candidate, a section without a community counts for none
    assert g.passing_communities(scores, 99.0, {5, 7, 9}) == []


def test_the_cross_encoder_scores_the_section_that_answers_the_question_above_an_unrelated_one_and_in_order_G15():
    import os
    import pytest
    if not os.path.isdir(g.CE_DIR):
        pytest.skip("cross-encoder not installed at %s" % g.CE_DIR)
    q = "How do agents store long-term memory between sessions?"
    on = "Long-term memory for LLM agents is kept in an external store that the agent writes to and reads from across sessions, using retrieval over past interactions."
    off = "The crystal lattice of the alloy was annealed at 900 K and its hardness measured with a Vickers indenter."
    import json
    import subprocess
    src = str(Path(__file__).resolve().parents[1] / "src")
    code = "import sys, json; sys.path.insert(0, %r); import section_graphrag as g; q, on, off = json.loads(sys.stdin.read()); print(json.dumps([g.cross_scores(q, [off, on]), g.cross_scores(q, [on, off])]))" % src
    done = subprocess.run([sys.executable, "-c", code], input=json.dumps([q, on, off]), capture_output=True, text=True, timeout=240)     # a fresh interpreter: transformers' import state is process-global and other tests import it first
    assert done.returncode == 0, done.stderr[-400:]
    s, swapped = json.loads(done.stdout.strip().splitlines()[-1])
    assert len(s) == 2 and s[1] > g.CE_TAU > s[0]                                  # the pass score separates them: the answering section is above it, the unrelated one below
    assert swapped == pytest.approx(s[::-1], abs=1e-3)                            # the score belongs to the pair, not to its place in the batch


def test_boxcox_weights_sum_to_one_give_singletons_nothing_and_flatten_the_giants():
    sizes = [1630, 1369, 336, 63, 50, 30, 15, 11, 4, 2, 2, 1, 1]
    w = g.boxcox_weights(sizes)
    assert abs(w.sum() - 1) < 1e-9 and w[-1] == 0 and w[-2] == 0 and (w[:-2] > 0).all()
    assert w[0] / w[3] < sizes[0] / sizes[3] / 3                                                  # the largest outweighs a 63-section community by far less than its raw 26x
    assert np.allclose(g.boxcox_weights([7, 7, 7]), 1 / 3)


CAT = [(10, 1630, "Agent runtimes"), (11, 1369, "Experimental details"), (12, 336, "Uncertainty"), (13, 63, "Tool schemas"), (14, 50, "Training details"), (15, 30, "Math"),
       (16, 15, "Oxygen vacancy"), (17, 11, "Medicine"), (18, 2, "Tiny a"), (19, 1, "Singleton a"), (20, 1, "Singleton b")]


def test_sample_communities_draws_without_replacement_by_weight_never_a_singleton_and_is_seeded():
    a = g.sample_communities(CAT, 4, seed=7, shown=set())
    assert a == g.sample_communities(CAT, 4, seed=7, shown=set()) and len({c[0] for c in a}) == 4 and [c[1] for c in a] == sorted((c[1] for c in a), reverse=True)
    assert not {19, 20} & {c[0] for c in a}
    b = g.sample_communities(CAT, 4, seed=8, shown={c[0] for c in a})                              # the next round: none of the first round's again
    assert not {c[0] for c in a} & {c[0] for c in b}
    assert len(g.sample_communities(CAT, 50, seed=1, shown=set())) == 9                           # 11 communities, 2 singletons never drawn
    assert g.sample_communities(CAT, 3, seed=1, shown=set(), mode="top") == CAT[:3]
    assert g.sample_communities(CAT, 3, seed=1, shown={10, 11}, mode="top") == CAT[2:5]


def test_communities_block_keeps_earlier_rounds_and_marks_the_newest():
    assert g.communities_block([]) == "(none)"
    one = [(10, 1630, "Agent runtimes")]
    two = [(12, 336, "Uncertainty")]
    assert g.communities_block([one]) == "      1630 sections | Agent runtimes"
    assert g.communities_block([one, two]).splitlines() == ["      1630 sections | Agent runtimes", "(new) 336 sections | Uncertainty"]
    facts = {10: "harness 512 · verifier 169", 99: "unused 1"}
    assert g.communities_block([one, two], facts).splitlines() == ["      1630 sections | Agent runtimes | harness 512 · verifier 169", "(new) 336 sections | Uncertainty"]      # a community with no facts has none

    node = {"key": "a#1", "hop": 0, "topic": "t", "sim": 0.5, "via": "retrieved", "snippet": "s"}
    p = g.agent_prompt("q", "", {"a#1": node}, {}, [], 1, True, 3, [one], facts)
    assert "1630 sections | Agent runtimes | harness 512 · verifier 169" in p and "the entities most characteristic of it" in p


def test_working_block_keeps_retrieval_order_and_agent_prompt_covers_complementary_dimensions():
    nodes = {
        "a#1": {"query": 1, "query_text": "main approaches", "hop": 0, "topic": "memory", "sim": 0.9, "via": "seed", "snippet": "Memory retrieval methods ..."},
        "b#19": {"query": 1, "query_text": "main approaches", "hop": 1, "topic": "memory", "sim": 0.2, "via": "edge", "snippet": "## 6 Related Work Textual Memory Mechanisms. Textual memory mechanisms externalize ..."},
    }
    out = g.working_block(nodes, {})
    assert out.index("[a#1]") < out.index("[b#19]") and "![" not in out
    agent = g.agent_prompt("main approaches to memory", "", nodes, {}, [], 1, True, 3)
    assert "what the approaches do" in agent and "how sources classify their variants" in agent
    assert "A classification is one view of the methods" in agent
    assert "Search for a meaningful uncovered dimension rather than another example" in agent
    assert "check whether useful subtypes are represented" in agent
    assert "preserve distinct classifications and levels" in agent


def test_working_and_read_blocks_mark_what_was_read_and_cut_a_long_read_visibly():
    nodes = {"a#1": {"key": "a#1", "hop": 0, "topic": "Topic A", "sim": 0.5, "via": "retrieved", "snippet": "first words"},
             "b#2": {"key": "b#2", "hop": 2, "topic": "(no summary)", "sim": 0.25, "via": "vector edge from [a#1], weight 3.0", "snippet": "other"}}
    w = g.working_block(nodes, {"a#1": "x"}).splitlines()
    assert w[0] == 'QUERY 1: "" -> 2 sections' and w[1] == "*[a#1] hop 0 | Topic A | similarity 0.50 | retrieved | first words" and w[2].startswith(" [b#2] hop 2 | (no summary) | similarity 0.25 | vector edge from [a#1]")


def test_explorer_tags_nodes_with_their_query():
    ex = g.Explorer(None, {"question": "q"})
    out = ex.tag([{"key": "a#1", "ord": 1}, {"key": "b#2", "ord": 2}], 2, "kv cache")
    assert out == [{"key": "a#1", "ord": 1, "query": 2, "query_text": "kv cache"}, {"key": "b#2", "ord": 2, "query": 2, "query_text": "kv cache"}]
    assert ex.queries == 1 and (ex.hops, ex.per_query) == (3, 18) and "2401_12345" not in g.ANSWER_PROMPT                                      # the counter is only advanced by a SEARCH; the defaults are 3 hops and 13 sections


def test_a_section_line_names_its_paper_when_the_title_is_known_G12():
    nodes = {"a#1": {"key": "a#1", "hop": 0, "topic": "t", "sim": 0.5, "via": "retrieved", "snippet": "s", "paper": "A Survey of Speculative Decoding"},
             "b#2": {"key": "b#2", "hop": 1, "topic": "t", "sim": 0.4, "via": "v", "snippet": "s"}}
    lines = g.working_block(nodes, {"a#1": "x"}).splitlines()
    assert lines[1] == '*[a#1] "A Survey of Speculative Decoding" hop 0 | t | similarity 0.50 | retrieved | s' and lines[2] == " [b#2] hop 1 | t | similarity 0.40 | v | s"


def test_working_block_groups_sections_by_the_query_that_found_them_in_query_order():
    nodes = {"a#1": {"key": "a#1", "hop": 0, "topic": "t", "sim": 0.5, "via": "retrieved", "snippet": "s", "query": 1, "query_text": "how does it work"},
             "e#5": {"key": "e#5", "hop": 3, "topic": "t", "sim": 0.2, "via": "found by searching 'kv cache'", "snippet": "s", "query": 2, "query_text": "kv cache"},
             "b#2": {"key": "b#2", "hop": 1, "topic": "t", "sim": 0.6, "via": "v", "snippet": "s", "query": 1, "query_text": "how does it work"},
             "f#6": {"key": "f#6", "hop": 3, "topic": "t", "sim": 0.1, "via": "vector edge from a section found by 'kv cache'", "snippet": "s", "query": 2, "query_text": "kv cache"}}
    heads = [ln for ln in g.working_block(nodes, {}).splitlines() if ln.startswith("QUERY")]
    assert heads == ['QUERY 1: "how does it work" -> 2 sections', 'QUERY 2: "kv cache" -> 2 sections']
    lines = g.working_block(nodes, {}).splitlines()
    assert [ln.split("]")[0].strip(" *[") for ln in lines if not ln.startswith("QUERY")] == ["a#1", "b#2", "e#5", "f#6"]      # the second query's sections follow the first's, each group in the order seen
    assert g.read_block({}) == "(none yet)"
    r = g.read_block({"a#1": "y" * (g.READ_CHARS + 5)})
    assert r.startswith("[a#1]\n") and "[... cut: %d of %d characters shown]" % (g.READ_CHARS, g.READ_CHARS + 5) in r


class FakeTools:
    """The agent's two database actions over a five-section world; a search finds e#5 (then f#6) and none already seen."""
    SIM = {"a#1": 0.9, "b#2": 0.6, "c#3": 0.3, "d#4": 0.5, "e#5": 0.2, "f#6": 0.1}
    FOUND = ["e#5", "f#6"]

    def __init__(self):
        self.calls = []

    def node(self, key, via, hop=None):
        n = {"key": key, "ord": ord(key[0]), "topic": "t", "sim": self.SIM[key], "via": via, "snippet": "s"}
        return n if hop is None else n | {"hop": hop}

    def read(self, key):
        self.calls.append(("read", key))
        return "full text of " + key

    def search(self, words, seen):
        self.calls.append(("search", words))
        left = [k for k in self.FOUND if k not in seen]
        return [self.node(left[0], "found by searching '%s'" % words, 0) | {"query": 2 + len(self.FOUND) - len(left), "query_text": words}] if left else []


def scripted(*replies):
    it = iter(replies)
    prompts = []

    def ask(prompt):
        prompts.append(prompt)
        return next(it)
    ask.prompts = prompts
    return ask


def start(tools):
    return [tools.node("a#1", "retrieved", 0), tools.node("b#2", "vector edge from a retrieved section", 1)]


def test_agent_reads_then_searches_each_round_and_reads_and_stops_in_the_closing_round():
    tools = FakeTools()
    ask = scripted("ACTION: READ a#1\nWHY: the seed", "ACTION: SEARCH kv cache words\nWHY: new angle",
                   "ACTION: SEARCH second words\nWHY: another", "ACTION: ANSWER\nWHY: enough")
    run = g.run_agent("q?", "global", start(tools), tools, ask, queries=2, catalogue=CAT, seed=3)
    assert run["stop"] == "answered" and list(run["nodes"]) == ["a#1", "b#2", "e#5", "f#6"] and list(run["read"]) == ["a#1"]
    assert [t["result"] for t in run["trace"]] == ["read in full: 16 characters", "search 2: added 1: [e#5]", "search 3: added 1: [f#6]", "stopped"]
    assert tools.calls == [("read", "a#1"), ("search", "kv cache words"), ("search", "second words")]
    assert len(run["shown"]) == 2 and not {c[0] for c in run["shown"][0]} & {c[0] for c in run["shown"][1]}      # a fresh batch per search round, none repeated
    assert "search round 1 of 2" in ask.prompts[0] and "Replies left this round: 3" in ask.prompts[0] and "[e#5]" not in ask.prompts[0]      # the search does not exist before it is made
    assert "LAST REPLY THIS ROUND" not in ask.prompts[0] and "LAST REPLY THIS ROUND" not in ask.prompts[1]                                   # replies left 3 and 2
    assert g.agent_prompt("q", "", {}, {}, [], 1, True, 1).count("THIS IS YOUR LAST REPLY THIS ROUND") == 1 and "LAST REPLY" not in g.agent_prompt("q", "", {}, {}, [], 3, False, 1)
    assert ask.prompts[0].count("(new)") == 0 and ask.prompts[2].count("(new) ") == len(run["shown"][1])                                      # round 2 marks only its own batch
    assert 'QUERY 2: "kv cache words" -> 1 sections' in ask.prompts[2] and "round 1: SEARCH kv cache words" in ask.prompts[2]               # the next round sees the search as its own query
    assert "ACTION: PLAN" not in ask.prompts[0] and "EXPAND" not in ask.prompts[0] and "hop 3, %d in all" % g.PER_QUERY in ask.prompts[0]                  # no plan, no move: only READ, SEARCH, ANSWER
    walks = {2: {"words": "kv cache words", "held": 1, "pool": 4, "masked": 2}}
    summary = g.traversal_summary(run, [("harness", 3)], None, walks)
    assert summary == {"hops": 3, "size": 4, "per_hop": [3, 1, 0, 0], "read": 1, "stop": "answered", "entities": [("harness", 3)], "by_community": [], "queries": 3,
                       "walks": [{"query": 2, "words": "kv cache words", "held": 1, "pool": 4, "masked": 2}], "per_query": g.PER_QUERY}
    by = [{"cid": 5, "n": 3, "entities": [("harness", 3)]}]
    assert g.traversal_summary(run, [("harness", 3)], by)["by_community"] == by


def test_agent_loses_replies_and_a_whole_search_and_is_told_so():
    tools = FakeTools()
    ask = scripted("let me think", "ACTION: READ a#1\nWHY: x", "ACTION: SEARCH\nWHY: no words",
                   "ACTION: READ a#1\nWHY: again", "ACTION: SEARCH words in the closing round\nWHY: none left", "ACTION: ANSWER\nWHY: done")
    run = g.run_agent("q?", "", start(tools), tools, ask, queries=1)
    assert [t["result"] for t in run["trace"]] == [
        "your reply was not in one of the ACTION forms; nothing was done", "read in full: 16 characters", "SEARCH had no words; nothing was done", "no search: this round's search was lost",
        "you have already read [a#1]; nothing was done", "there is no search left; nothing was done", "stopped"]
    assert tools.calls == [("read", "a#1")] and run["stop"] == "answered"                            # nothing the agent got wrong reached the database
    assert "round 1: no search was made" in ask.prompts[3] and "No more searches." in ask.prompts[3]
    assert run["shown"] == []                                                                       # no catalogue given: nothing sampled, nothing shown
    other = g.run_agent("q?", "", start(FakeTools()), FakeTools(), scripted("ACTION: READ z#9\nWHY: x", "ACTION: PLAN\nWHY: gone", "ACTION: READ a#1\nWHY: x", "ACTION: ANSWER\nWHY: y"), queries=0)
    assert [t["result"] for t in other["trace"]][:3] == ["[z#9] is not one of the sections seen; nothing was done", "your reply was not in one of the ACTION forms; nothing was done",
                                                         "read in full: 16 characters"] and other["stop"] == "done"      # queries=0: only the closing round, three replies, no ANSWER reached


def test_agent_may_stop_at_its_first_reply():
    tools = FakeTools()
    run = g.run_agent("q?", "", start(tools), tools, scripted("ACTION: ANSWER\nWHY: the retrieved sections already answer it"), catalogue=CAT)
    assert run["stop"] == "answered" and tools.calls == [] and len(run["trace"]) == 1 and run["nodes"].keys() == {"a#1", "b#2"} and len(run["shown"]) == 1


def test_agent_prompt_guides_it_to_cover_methods_and_classification_dimensions():
    tools = FakeTools()
    nodes = start(tools)
    nodes.append(tools.node("c#3", "vector edge from a retrieved section", 1) | {"snippet": "Textual Memory Mechanisms. This passage names three types."})
    ask = scripted("ACTION: READ c#3\nWHY: this section names the relevant memory methods", "ACTION: ANSWER\nWHY: enough")
    run = g.run_agent("what are the main approaches to memory?", "", nodes, tools, ask, queries=0)
    assert tools.calls == [("read", "c#3")]
    assert run["trace"][0]["action"] == "READ" and run["trace"][0]["arg"] == "c#3"
    assert "what the approaches do" in ask.prompts[0] and "how sources classify their variants" in ask.prompts[0]
    assert run["stop"] == "answered"


def test_a_search_that_finds_nothing_new_still_spends_the_round():
    tools = FakeTools()
    tools.FOUND = []
    run = g.run_agent("q?", "", start(tools), tools, scripted("ACTION: SEARCH x\nWHY: try", "ACTION: ANSWER\nWHY: done"), queries=1)
    assert [t["result"] for t in run["trace"]] == ["search 2: nothing new", "stopped"] and run["nodes"].keys() == {"a#1", "b#2"}


# the masked walk: a graph of 12 sections in a line-and-fan, so hops are countable
def ring_neigh(ords):
    """Section n is joined to n+1..n+4 (weight falling with the gap) and n-1..n-4: the strongest first."""
    return {s: [{"ord": s + d, "weight": 10.0 - d} for d in (1, 2, 3, 4)] + [{"ord": s - d, "weight": 5.0 - d} for d in (1, 2, 3, 4) if s - d >= 0] for s in ords}


def test_hop_pool_walks_outward_one_hop_at_a_time_and_caps_each_hop():
    pool, skipped = g.hop_pool([10], ring_neigh, 1, 3, set())
    assert [p["ord"] for p in pool] == [11, 12, 13] and {p["hop"] for p in pool} == {1} and skipped == 0                  # four neighbours above, cap 3: the strongest three
    pool, _ = g.hop_pool([10], ring_neigh, 2, 3, set())
    assert [p["hop"] for p in pool] == [1, 1, 1, 2, 2, 2] and not {p["ord"] for p in pool if p["hop"] == 2} & {10, 11, 12, 13}   # hop 2 spreads from hop 1's three and repeats none
    assert len(g.hop_pool([10], ring_neigh, 3, 3, set())[0]) == 9 and g.hop_pool([10], ring_neigh, 0, 3, set()) == ([], 0)


def test_hop_pool_never_returns_a_masked_section_walks_past_it_and_counts_it():
    pool, skipped = g.hop_pool([10], ring_neigh, 2, 4, {11, 12})
    assert not {11, 12} & {p["ord"] for p in pool} and skipped >= 2                                                     # masked ones are skipped, and the walk still fills its cap
    assert [p["ord"] for p in pool if p["hop"] == 1] == [13, 14, 9, 8]                                                  # the next strongest after the two masked
    assert g.hop_pool([10], lambda ords: {s: [] for s in ords}, 3, 5, set()) == ([], 0)                                 # a seed with no edges: an empty pool, not an error


def test_top_up_keeps_the_new_part_of_the_natural_subgraph_and_adds_as_many_as_overlapped_hopping_from_all_of_it():
    natural = [10, 11, 12, 13]
    chosen, depth, k = g.top_up(natural, {11, 13}, ring_neigh, 4)
    assert k == 2 and chosen[:2] == [10, 12] and len(chosen) == 4                                   # the new two stay, in order; two more are added
    assert not {11, 13} & set(chosen) and not set(natural) & set(depth) and set(depth) == set(chosen[2:])      # nothing occupied or natural is added; the added ones are the ones with a depth
    assert set(depth.values()) == {1} and all(abs(o - 11.5) < 6 for o in chosen[2:])               # one hop was enough, and it is near the natural subgraph
    assert g.top_up(natural, set(), ring_neigh, 4) == (natural, {}, 0)                              # no overlap: nothing added, k = 0
    chosen, depth, k = g.top_up(natural, set(natural), ring_neigh, 4)
    assert k == 4 and len(chosen) == 4 and not set(natural) & set(chosen)                          # everything overlapped: the whole result is hopped to, from the natural subgraph
    deeper, depth, _ = g.top_up([10], {10}, ring_neigh, 9)
    assert len(deeper) == 9 and max(depth.values()) >= 2                                            # more needed than one hop holds: it goes deeper only as far as needed
    assert g.top_up([5], {5}, lambda ords: {s: [] for s in ords}, 3) == ([], {}, 1)                 # nowhere to hop: fewer than asked, never padded


def test_the_final_evidence_is_the_whole_traversal_read_first_then_centrepoints_then_nearest_the_question_G14():
    nodes = {"a#1": {"ord": 1, "query": 1, "hop": 0}, "b#2": {"ord": 2, "query": 1, "hop": 1}, "c#3": {"ord": 3, "query": 2, "hop": 0}, "d#4": {"ord": 4, "query": 2, "hop": 2},
             "e#5": {"ord": 5, "query": 3, "hop": 1}}
    sim = {1: 0.4, 2: 0.9, 3: 0.7, 4: 0.2, 5: 0.7}
    out = g.subgraph_order(nodes, {"d#4": "full text"}, {7: 3, 8: 99}, [(7, 2), (8, 1)], sim)
    assert [o["key"] for o in out] == ["d#4", "c#3", "b#2", "e#5", "a#1"]                            # read first, the centrepoint c#3 second, the rest by similarity (c#3 and e#5 tie: key order)
    assert out[0]["role"] == "read by the agent" and out[1]["role"].startswith("typical section of a community that holds 2 of the 5 sections seen")      # centre 8 is not in the traversal: skipped
    assert out[2]["role"] == "query 1, hop 1, similarity 0.90" and out[4]["role"] == "query 1, hop 0, similarity 0.40"
    assert {o["key"] for o in out} == set(nodes) and len(out) == 5                                    # nothing the traversal saw is left out, nothing twice
    away = g.subgraph_order(nodes, {"d#4": "full text"}, {7: 3, 8: 99}, [(7, 2), (8, 1)], sim | {99: 0.0}, {99: "z#9"})
    assert [o["key"] for o in away][:3] == ["d#4", "c#3", "z#9"] and len(away) == 6                   # a centrepoint the traversal never saw is still evidence (2 of 3 were dropped once)
    assert [o["key"] for o in g.subgraph_order(nodes, {}, {}, [], sim)] == ["b#2", "c#3", "e#5", "a#1", "d#4"]


def test_final_prompt_shares_a_bounded_source_budget_with_visible_per_section_floor():
    assert g.answer_chars(1) == g.READ_CHARS and g.answer_chars(2) == g.READ_CHARS
    assert g.answer_chars(7) == 2000 and g.answer_chars(10) == 1400
    assert g.answer_chars(12) == g.MIN_SECTION_CHARS and g.answer_chars(56) == g.MIN_SECTION_CHARS
    assert g.answer_chars(0) == g.READ_CHARS


def test_two_walks_with_the_first_one_masked_share_no_section():
    first, _ = g.hop_pool([10], ring_neigh, 2, 5, set())
    taken = {10} | {p["ord"] for p in first}
    second, _ = g.hop_pool([30], ring_neigh, 2, 5, taken)
    assert not taken & {p["ord"] for p in second}


def test_a_question_is_rejected_when_no_partial_survives_and_the_reason_says_which_way_G15():
    scores = [{"key": "a#1", "community": 5, "score": 3.2}, {"key": "b#2", "community": 7, "score": -4.0}]
    assert g.rejection_reason(scores, 5.116) == "Question rejected: no section passed the cross-encoder relevance check (best 3.20, a#1, pass score 5.12)."
    assert g.rejection_reason(scores + [{"key": "c#3", "community": 5, "score": 8.0}], 5.116) == ""    # one passing section: not rejected, whatever the partials said
    assert g.rejection_reason([], 5.116).startswith("Question rejected: no section passed")          # no sections at all


def test_a_communitys_partial_is_shown_its_best_passing_sections_and_not_only_its_summary_G15(monkeypatch):
    import types
    import summarize_clusters as scz
    prompts = []
    deadlines = []

    def chat(model, prompt, **kwargs):
        prompts.append(prompt)
        deadlines.append(kwargs.get("deadline"))
        return {"content": "RELEVANT: YES\nthe sections say it" if "Highest-scoring sections" in prompt else "combined"}

    monkeypatch.setattr(scz, "chat", chat)
    monkeypatch.setattr(g.st, "sections", lambda conn, build, ords: {o: {"doc_id": "d", "section_idx": o, "text": "body of  section %d" % o} for o in ords})
    monkeypatch.setattr(g.st, "community_of", lambda conn, build, ords: {o: 5 for o in ords})
    monkeypatch.setattr(g.st, "summary_batches", lambda conn, build, cids, n: [{5: {"size": 9, "title": "Memory", "summary": "a short topical summary"}}])
    monkeypatch.setattr(g, "cross_scores", lambda q, texts: [3.0, 1.0, -2.0, 2.0, 0.5][:len(texts)])
    got = {"question": "q?", "ranked": [10, 11, 12, 13, 14], "candidates": [5]}
    out = g.global_view(types.SimpleNamespace(conn=None, build=1), got, "m", deadline=12345.0)
    partial = prompts[0]
    assert "a short topical summary" in partial and "[d#10] body of section 10" in partial and "[d#13] body of section 13" in partial and "[d#11] body of section 11" in partial
    assert "section 12" not in partial and "section 14" not in partial     # the 3 best passing sections (scores 3.0, 2.0, 1.0); 12 failed the cut and 14 (0.5) ranks fourth
    assert out["partials"] == [(5, "the sections say it")] and out["partials_rejected"] == [] and out["question_rejected"] == ""
    assert deadlines == [12345.0, 12345.0]


# ---- G27: certified term definitions (spec .spec/specs/certified-term-definitions) --------------------

def _certified():
    return [{"id": "t-agent", "name": "Agent", "description": "A system that senses and acts.", "synonyms": ["autonomous agent"]},
            {"id": "t-memory", "name": "Memory", "description": "State kept between steps.", "synonyms": None},
            {"id": "t-agent-memory", "name": "Agent memory", "description": "State an agent keeps across sessions.", "synonyms": []}]


def test_certified_terms_match_whole_words_and_phrases_ignoring_case_G27():
    """R1. A name or synonym matches as a whole word or phrase, with an optional plural; never inside a longer word."""
    terms = _certified()
    assert [t["id"] for t in g.match_certified_terms("How does an AGENT plan?", terms)] == ["t-agent"]
    assert [t["id"] for t in g.match_certified_terms("How do agents plan?", terms)] == ["t-agent"]          # plural
    assert [t["id"] for t in g.match_certified_terms("compare autonomous agent planners", terms)] == ["t-agent"]   # synonym
    assert g.match_certified_terms("Which reagent worked best?", terms) == []                              # 'agent' inside 'reagent'
    assert g.match_certified_terms("Is it agentic?", terms) == []                                          # 'agent' starting 'agentic'
    assert g.match_certified_terms("How are tokens drafted?", terms) == []


def test_certified_terms_come_longest_match_first_then_by_name_and_are_capped_G27():
    """R3. The same question always yields the same block, whatever order the store returns."""
    q = "agent memory, agent and memory"
    assert [t["id"] for t in g.match_certified_terms(q, _certified())] == ["t-agent-memory", "t-memory", "t-agent"]
    assert g.match_certified_terms(q, _certified()) == g.match_certified_terms(q, list(reversed(_certified())))
    tie = [{"id": "b", "name": "Bravo", "description": "d", "synonyms": None}, {"id": "a", "name": "Alpha", "description": "d", "synonyms": None}]
    assert [t["id"] for t in g.match_certified_terms("alpha and bravo", tie)] == ["a", "b"]
    many = [{"id": "t%d" % i, "name": "term%d" % i, "description": "d", "synonyms": None} for i in range(8)]
    got = g.match_certified_terms(" ".join(t["name"] for t in many), many)
    assert g.MAX_DEFINITIONS == 5 and [t["id"] for t in got] == ["t0", "t1", "t2", "t3", "t4"]


def test_definitions_block_labels_human_certification_and_is_empty_without_terms_G27():
    assert g.definitions_block([]) == ""
    block = g.definitions_block(_certified()[:2])
    assert "human-certified" in block
    assert "- Agent: A system that senses and acts." in block and "- Memory: State kept between steps." in block


def test_answer_prompt_is_unchanged_without_definitions_and_carries_them_after_the_question_G27():
    """R2. Nothing else in the prompt moves when definitions are added."""
    items = [{"key": "k#1", "community": 1, "role": "retrieved", "text": "body"}]
    plain = g.answer_prompt("q", "global", items)
    assert plain == g.answer_prompt("q", "global", items, definitions="")
    assert "Question: q\n\nGLOBAL view:" in plain and "human-certified" not in plain
    block = g.definitions_block(_certified()[:1])
    with_defs = g.answer_prompt("q", "global", items, definitions=block)
    assert "Question: q\n\n" + block + "\n\nGLOBAL view:" in with_defs
    assert with_defs.replace("\n\n" + block, "", 1) == plain


def test_certified_definitions_read_the_store_match_and_report_the_rows_G27(monkeypatch):
    """R1, R7. The block and the traceable rows come from one read of the store named by the environment."""
    seen = []
    monkeypatch.setenv("AUTO_ONTOLOGY_DSN", "postgresql://ro@h/auto_ontology")
    monkeypatch.setattr(g, "fetch_certified_terms", lambda dsn: seen.append(dsn) or _certified())
    block, matched = g.certified_definitions("What does agent memory mean?")
    assert seen == ["postgresql://ro@h/auto_ontology"]
    assert "- Agent memory: State an agent keeps across sessions." in block
    assert matched == [{"id": "t-agent-memory", "name": "Agent memory"}, {"id": "t-memory", "name": "Memory"}, {"id": "t-agent", "name": "Agent"}]
    assert g.certified_definitions("How are tokens drafted?") == ("", [])


def test_certified_definitions_fail_loudly_when_the_store_cannot_be_read_G27(monkeypatch):
    """R5. An enabled stage never skips quietly: no connection string and a refused connection both raise one error naming the store."""
    monkeypatch.delenv("AUTO_ONTOLOGY_DSN", raising=False)
    with pytest.raises(RuntimeError, match="certified term store unavailable: AUTO_ONTOLOGY_DSN is not set"):
        g.certified_definitions("agent?")
    monkeypatch.setenv("AUTO_ONTOLOGY_DSN", "postgresql://ro@127.0.0.1:1/auto_ontology")

    def refuse(*args, **kwargs):
        raise g.psycopg.OperationalError("connection refused")

    monkeypatch.setattr(g.psycopg, "connect", refuse)
    with pytest.raises(RuntimeError, match="certified term store unavailable: connection refused") as caught:
        g.certified_definitions("agent?")
    assert isinstance(caught.value.__cause__, g.psycopg.OperationalError)      # the driver's error stays attached as the cause


def test_answer_reads_the_store_only_when_asked_and_reports_the_rows_G27(monkeypatch):
    """R1, R2, R7, R10. Off: no read, no result key, no block. On: the block reaches the final prompt and the rows are returned."""
    import types
    import summarize_clusters as scz
    prompts = []
    monkeypatch.setattr(scz, "chat", lambda model, prompt, **kwargs: prompts.append(prompt) or {"content": "ok [fixture#2]."})
    monkeypatch.setattr(g, "global_view", lambda *args: {"global_answer": "", "question_rejected": ""})
    items = [{"key": "fixture#2", "ord": 2, "role": "retrieved", "text": "body"}]
    sg = types.SimpleNamespace(retrieve=lambda *args: {}, items=lambda got: items)
    monkeypatch.delenv("AUTO_ONTOLOGY_DSN", raising=False)
    monkeypatch.setattr(g, "fetch_certified_terms", lambda dsn: pytest.fail("the store was read with the stage off"))
    off = g.answer(sg, "How do agents use memory?", model="m")
    assert "certified_terms" not in off and "human-certified" not in prompts[-1]
    monkeypatch.setenv("AUTO_ONTOLOGY_DSN", "postgresql://ro@h/auto_ontology")
    monkeypatch.setattr(g, "fetch_certified_terms", lambda dsn: _certified())
    on = g.answer(sg, "How do agents use memory?", model="m", certified_terms=True)
    assert on["certified_terms"] == [{"id": "t-memory", "name": "Memory"}, {"id": "t-agent", "name": "Agent"}]      # longest matched name first
    assert "- Agent: A system that senses and acts." in prompts[-1] and "- Memory: State kept between steps." in prompts[-1]
    assert on["final"] == off["final"]


def test_agent_answer_takes_the_same_flag_off_by_default_and_passes_the_block_G27():
    """R10. agent_answer shares one read-and-block step with answer; its signature and its final prompt call are pinned."""
    import inspect
    assert inspect.signature(g.agent_answer).parameters["certified_terms"].default is False
    assert inspect.signature(g.answer).parameters["certified_terms"].default is False
    src = inspect.getsource(g.agent_answer)
    assert "certified_definitions(question)" in src and "definitions=" in src


def test_term_expansion_fails_fast_without_index_G28():
    """R5. Missing sect_entity or ppmi_2nd rows raise RuntimeError instead of skipping silently."""
    class EmptyConn:
        def execute(self, sql, *_args):
            class Row:
                def fetchone(self):
                    return (False,)
            return Row()

    with pytest.raises(RuntimeError, match="term expansion index unavailable for build 999"):
        g.expand_query_terms(EmptyConn(), 999, "How does LoRA work?")


def test_term_expansion_off_is_byte_identical_G28(monkeypatch):
    """R5. With term_expansion=False, no entity index read runs and no term_expansion key is added."""
    called = []
    monkeypatch.setattr(g, "expand_query_terms", lambda *a, **kw: called.append(True))
    sg = g.SectionGraph.__new__(g.SectionGraph)
    sg.conn, sg.build, sg.params, sg.V, sg.col, sg._community_terms, sg.bm25_coverage = None, 1, {}, None, "emb", {}, {}
    sg.embed = lambda q: np.zeros(4, np.float32)
    sg.reranked_chunk_sections = lambda q, sel, include_references=False, extra_sparse_terms=None: ([1, 2], {})
    monkeypatch.setattr(g.st, "seeds_dense", lambda *a, **kw: [2, 1])
    res = sg.ranked("How does LoRA work?")
    assert called == [] and "term_expansion" not in res


def test_term_expansion_expands_sparse_and_disambiguates_senses_G28(monkeypatch):
    """R5. Channel 1 appends ppmi_2nd only to sparse query; Channel 2 boosts winning sense exemplar_ords."""
    class ReadyConn:
        def execute(self, sql, *_args):
            class Row:
                def fetchone(self):
                    return (True,)
            return Row()

    monkeypatch.setattr(g.st, "entity_inventory", lambda conn, build, max_df=2500: [(10, "kernel", 800), (20, "LoRA", 1300)])
    monkeypatch.setattr(g.st, "entity_neighbors", lambda conn, build, ids, kinds, top_k, min_score: {
        20: [{"ent_id": 21, "surface": "DoRA", "kind": "ppmi_2nd", "n_shared": 10, "score": 0.34},
             {"ent_id": 22, "surface": "PEFT", "kind": "ppmi_2nd", "n_shared": 8, "score": 0.32}],
        10: [{"ent_id": 11, "surface": "CUDA kernel", "kind": "ppmi_2nd", "n_shared": 5, "score": 0.28}],
    })
    e0 = np.zeros(768, np.float32); e0[0] = 1.0
    e1 = np.zeros(768, np.float32); e1[1] = 1.0
    monkeypatch.setattr(g.st, "entity_senses", lambda conn, build, ids: {
        10: [
            {"sense_id": 0, "weight": 0.5, "n_occ": 12, "exemplar_ords": [50], "emb": e0},
            {"sense_id": 1, "weight": 0.5, "n_occ": 12, "exemplar_ords": [60], "emb": e1},
        ]
    })
    seen_sparse = []
    sg = g.SectionGraph.__new__(g.SectionGraph)
    sg.conn, sg.build, sg.params, sg.V, sg.col, sg._community_terms, sg.bm25_coverage = ReadyConn(), 777, {}, None, "emb", {}, {}
    sg.embed = lambda q: np.zeros(4, np.float32)

    def fake_sparse(q, sel, include_references=False, extra_sparse_terms=None):
        seen_sparse.append((q, list(sel), list(extra_sparse_terms or [])))
        return [50, 60], {}

    sg.reranked_chunk_sections = fake_sparse
    monkeypatch.setattr(g.st, "seeds_dense", lambda *a, **kw: [50, 60])
    # Encoder returns e1 -> sense_id=1 -> boosts ord 60 above ord 50 despite identical RRF score!
    res = sg.ranked("How does LoRA optimize a kernel?", term_expansion=True, span_encoder=lambda *a: e1)
    assert seen_sparse[0][1] == []  # G16 selected_terms untouched
    assert seen_sparse[0][2] == ["DoRA", "PEFT", "CUDA kernel"]
    assert res["ranked"][0] == 60
    assert res["term_expansion"]["sense_disambiguations"][0]["sense_id"] == 1
    assert res["term_expansion"]["sense_boost_ords"] == [60]
