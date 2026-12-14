"""| Stage | Mechanism | Tag | Ref |
|---|---|---|---|
| FREEZE | Build the bounded evidence bundle from the completed graph walk. | [contract] | I1-I3 |
| CLASSIFY | Use JSON-mode model calls to identify evidence and answer from supported chunks. | [mandatory] | I5-I6 |
| VERIFY | Check citations and verdict IDs against the frozen bundle. | [mandatory] | I1, I9 |
| RENDER | Return a draft answer with backend, truncation, and citation diagnostics. | [mandatory] | I3-I5 |

EARS guards
I22 A caller-supplied OpenRouter model may override the configured default for bounded batch classification; provider identity reports the selected model.
I23 WHERE a caller supplies `response_format`, OpenRouter SHALL send that value unchanged; otherwise it SHALL retain the JSON-object response format.

CLOSED
- JSON-mode transport reuses stdlib urllib; a second HTTP transport is not introduced.
- Reasoning remains disabled and existing retry behavior is unchanged by model override.

Preconditions: caller supplies bounded prompt text and OpenRouter credentials for remote calls.
Failure modes: credential, network, timeout, malformed JSON, or truncation failures remain explicit.

interpret.py -- a model classifies a frozen walk's chunks as evidence, then
interpret.py -- a model classifies a frozen walk's chunks as evidence, then
answers from the entailed ones. SERVE side only.

Nothing upstream changes: chunking, edges, communities, terms, medoids and the
walk are computed before this module is called (sampler S6, the bundle is
frozen first). The output is a DRAFT layer with the same status as the draft
labels -- model-authored, checkable chunk by chunk, never a key, never an
input to anything upstream.

GUARDS (EARS)
I1  Every ord the model names -- as a verdict or as a citation -- SHALL be
    checked against the bundle. Foreign ords are surfaced. A citation in the
    answer that is not in the ENTAILED set is surfaced as self-contradiction.
I2  The request SHALL bound context explicitly (num_ctx on Ollama; the bundle
    is clipped per community so it fits either backend).
I3  render_bundle() SHALL be deterministic: same bundle, same text.
I4  WHERE no backend answers, answer() SHALL return ok=False with the error
    and SHALL NOT raise; the walk is unchanged (R5 posture).
I5  OpenRouter (OPENROUTER_API_KEY, model qwen/qwen3.5-9b) SHALL be the default
    backend; local Ollama the fallback. BOTH requests disable reasoning.
    A caller-supplied model MAY override the OpenRouter default for bounded batch jobs.
    Interactive bound: two attempts, 90 s each, and NO local fallback when
    the prompt exceeds OLLAMA_MAX_CHARS -- three 240 s attempts plus a 240 s
    local run on a prompt that cannot fit num_ctx was measured as minutes of
    spinner with a clean log. Judge input is capped at EVIDENCE_TOTAL_CHARS.
    Measured on both: qwen3.5-oc:4b spent the whole num_predict in <think>
    and returned empty content; qwen/qwen3.5-9b via OpenRouter spent 1699 of
    1800 completion tokens reasoning, finish_reason=length, content empty --
    a 200 OK that answers nothing. A length-truncated reply SHALL be reported
    as truncation, not as bad JSON. The result SHALL name which backend
    answered.
I6  The job is ENTAILMENT, not prose: one verdict per retrieved chunk in
    {entails, contradicts, neutral}, then an answer citing only entailed
    chunks. ENTAILS means 'contains information that answers or partly
    answers' -- measured 2026-08-29: phrased as 'entails an answer' with a
    'most are neutral, do not inflate' bias, the model read the paragraph
    'electoral planning in Morocco ... the first elections' and returned
    'discusses elections but not Morocco's first'. Claim-strict NLI is the
    wrong standard for a how-question. Duplicate verdicts for one id are
    collapsed to the first (measured: 73 verdicts for 64 ids). Output is JSON; a reply that is not parseable JSON, or that
    judges NONE of the shown chunks (measured: qwen3.5-oc:4b invented ords
    0..12, all foreign), is not an answer and falls through to the next
    backend. WHERE a fallback answered, the primary's failure is reported as
    fallback_reason rather than discarded.
I8  Anchors -- the BM25 top-k the walk started from -- SHALL get ANCHOR_MULT
    times the evidence budget of walk-reached chunks: they are where the
    answer most likely is, and at document level a 1,500-char excerpt of a
    13-paragraph essay is one paragraph. Each kept paragraph is capped at a
    third of the budget so breadth beats depth.
    WHERE a chunk is longer than the per-chunk budget, the bundle SHALL show
    the paragraphs that carry the prompt's terms (source order, within the
    budget), falling back to the opening only when no paragraph carries any.
    Measured at document level (2,300-word nodes, 420-char clip): 63 of 64
    retrieved documents were judged neutral on 'how were Morocco's first
    elections organized' -- a question cj37 answers -- because the judge was
    reading openings. Excerpting by the prompt is what makes a document-level
    node judgeable at all.
I9  reason(): every id the model names at any stage SHALL be checked against
    the brief ids (local + global medoids). Foreign ids are surfaced and
    discarded; a premise citing nothing is kept, marked unsupported.
I10 The final answer SHALL cite only ids attached to premises judged
    'supports'. Any other citation is self-contradiction and is surfaced.
I11 Every stage's raw reply SHALL be kept on the result, so the chain
    hypothesis -> premises -> verdicts -> answer is inspectable and a reader
    can refute any verdict by opening the chunk it cites.
I12 Structural evidence is computed, never model-derived: the numbers block
    and the image render the SAME pathways object; image transport failure
    falls back to the numbers block, noted in structure_note.
I13 Reason and Judge are ONE serialized call when judge=True: a single JSON
    reply carries the four reason sections plus one verdict per shown chunk,
    each channel checked exactly as it is when it runs alone.
I14 An EMPTY answer is NOT an answer, whatever the verdicts say. answer() SHALL
    NOT return ok=True with a blank `answer`: a backend that judged the chunks
    and then said nothing SHALL be recorded in `errors` and the next backend
    tried, exactly as the coverage==0 case already is. The prior code repaired
    an empty answer ONLY when something entailed (_followup_answer), so the one
    case that most needs a second attempt -- entailed NOTHING and said nothing --
    was the one case it skipped, and the caller got ok=True with answer="".
    Measured on ab-section, same prompt, 7 runs: 4 answered "Nirvana ..."
    (entailed=5 cited=5 coverage=1.00, 4,633 chars of reply); 3 returned an
    empty answer (entailed=0 cited=0 coverage=1.00, 3,962 chars of reply). The
    judge had evaluated every shown chunk in BOTH cases -- coverage was 1.00
    either way -- so this is not a retrieval failure and must not be reported as
    a successful answer. Downstream this made gold recall score an empty answer
    identically to a wrong one, conflating "found nothing" with "got it wrong".
I15 excerpt() SHALL split `body` at a granularity it can actually SELECT from.
    Blank-line splitting alone is wrong wherever the paragraph separator is the
    single newline (chunkgraph R23(a)); when every blank-line block exceeds the
    per-chunk budget, none can be chosen and the excerpt degenerates to a
    fragment of the first block. WHERE the median block is >= the budget, the
    body SHALL be re-split on single newlines. Measured before the fix: a
    41,907-char ab-document body -> 29 blocks -> 500 chars returned (1.2% of the
    document) with the gold term present in the body and ABSENT from the
    excerpt; a 6,747-char ab-section body -> 1 block -> no selection possible,
    opening 1,500 chars returned. This is the same blank-line assumption that
    R23(a) exists to correct, in a third place.
I16 Evidence SHALL be packed as WHOLE units, never clipped to an equal share --
    but the unit COUNT SHALL be decided upstream, at the bundle cap, not by the
    renderer dropping what it was handed. render_bundle's standing contract is
    that every ord in `ords` is rendered, or the model is asked to judge chunks
    it cannot see (measured once already: 64 listed, 56 shown, coverage 0.88).
    _fit_whole violates that and nullifies I8's anchor budget, so WHOLE_UNITS
    ships OFF; the mode stays for the cap-side rework.
    per_doc = EVIDENCE_TOTAL_CHARS / n_units gave every unit 600 chars at the
    ~90-unit walks this system performs -- 4.4% of a 13,720-char document -- and
    measurably cut the answer out of the evidence: a 41,907-char body excerpted
    to 500 chars with "kurt cobain" present in the body and ABSENT from the
    excerpt. Units are taken in score order, anchors first (I8), each kept
    ENTIRE, stopping when the next will not fit; the per-unit budget is then the
    largest kept body, so excerpt() is a no-op on what it is handed. Fewer
    complete units beat more fragments -- a 600-char shard cannot entail
    anything. The total budget is unchanged; only its allocation is.
I7  WHERE RERANK_MODEL names a cached ColBERT checkpoint and pylate imports,
    chunks SHALL be reranked by MaxSim against the prompt and clipped to
    RERANK_TOP before rendering. Otherwise the stage is a no-op and says so.
"""
from __future__ import annotations
import json
import os
import re
import warnings
from datetime import datetime, timezone

import graph_tools as gt
import grounding
import pg_store
from label_communities import _host   # one definition of the Ollama connect address

OPENROUTER_MODEL = os.environ.get("INTERPRET_MODEL", "qwen/qwen3.5-9b")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OLLAMA_MODEL = os.environ.get("LABEL_MODEL", "qwen3.5-oc:4b")
NUM_CTX = int(os.environ.get("INTERPRET_NUM_CTX", "16384"))          # I2
MAX_TOKENS = 4096        # 64 verdicts x ~30 tokens + answer; 1800 truncated (measured)
MAX_CHUNK_CHARS = 1500      # per-chunk evidence budget; excerpted by the prompt (I8)
WHOLE_UNITS = False         # I16: OFF by default -- see the guard. The policy is
                            # right; this implementation drops units render was
                            # handed, which breaks the VALID-IDS-match invariant.
ANCHOR_MULT = 4             # anchors (BM25 top-k) get 4x: they are where the answer most likely is
EVIDENCE_TOTAL_CHARS = 60000  # judge input cap; 64 docs x 1,500 + anchors x4 reached ~100k chars
OLLAMA_MAX_CHARS = 40000      # beyond this the local 4b cannot hold the prompt in num_ctx: skip it
ATTEMPTS = 2                  # interactive: two tries, not three, and a short per-attempt timeout
JUDGE_MAX_TOKENS = 8192       # combined reason+judge: ~82 verdicts + four reason sections
RERANK_MODEL = os.environ.get("RERANK_MODEL")                          # I7
RERANK_TOP = int(os.environ.get("RERANK_TOP", "24"))
VERDICTS = ("entails", "contradicts", "neutral")

_CITE = re.compile(r"#(\d+)")
_THINK = re.compile(r"<think>.*?</think>\s*", re.S)
_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)

# A16(c): a superlative/peak claim about a subject's OWN career or timeline
# ("the height of his fame", "his biggest hit", "her peak years") is REFLEXIVE
# -- it establishes a maximum over that one subject's own history and is NOT
# evidence that the subject leads a wider population. It must never be
# offered as support for a "most/best/first X" prompt asking about a
# population; only a claim whose comparison class IS the population
# ("the best-selling album of the decade") can answer such a prompt.
_SCOPE_GUARD = (
    "SCOPE: a superlative or peak claim about a subject's OWN career or "
    "timeline (\"the height of his fame\", \"his biggest hit\", \"her peak "
    "years\", \"a career high\") is REFLEXIVE -- it says the subject peaked "
    "relative to themselves, and is NOT evidence that the subject leads or "
    "wins against any wider population. Only treat a superlative claim as "
    "answering a population question (\"most famous of the decade\", "
    "\"best-selling in the world\") when its own comparison class is that "
    "population, not the subject's own history."
)

SYSTEM = ('You are an evidence classifier. You will be shown a PROMPT, a list of VALID IDS, and chunks of text each tagged [id=<n>]. For EVERY valid id decide, on that chunk\'s content alone: ENTAILS = the chunk contains information that answers or partly answers the prompt; CONTRADICTS = it contains information that contradicts an answer; NEUTRAL = it carries no information bearing on the prompt. A partial answer is ENTAILS. Then write a short answer built only from entailing chunks, citing #<id> after each claim. If nothing entails, leave the answer empty.\n\n'
          + _SCOPE_GUARD
          + '\n\nRules: exactly one verdict per VALID ID, no more, no fewer. Copy each id exactly from the list; ids you invent or renumber are discarded. Reply with ONE JSON object and nothing else:\n{"verdicts": [{"id": <valid id>, "verdict": "entails"|"contradicts"|"neutral", "why": "<=8 words"}, ...], "answer": "<text with #id citations>"}')

ANSWER_SYSTEM = 'You are answering a PROMPT using ONLY the ENTAILED EXCERPTS shown, each tagged [id=<n>]. Write a short, concrete answer. Cite #<id> after every claim; every claim must trace to an excerpt. Do not use anything not shown. Reply with ONE JSON object and nothing else: {"answer": "<text with #id citations>"}'



def _clip(text: str, n: int) -> str:
    text = (text or "").replace("\n", " ")
    if len(text) <= n:
        return text
    head = text[:n]
    return (head.rsplit(" ", 1)[0] if " " in head else head) + " ..."


# ------------------------------------------------------------------ I7 rerank

def rerank(conn, run, query: str, ords: list[int]) -> tuple[list[int], str]:
    """ColBERT MaxSim over the retrieved chunks, top-RERANK_TOP in rank order.
    Guarantee: (ords, note). No-op with a note when the stage is not armed."""
    if not RERANK_MODEL:
        return ords, "rerank: off (RERANK_MODEL unset)"
    try:
        from pylate import models, rank
    except Exception as e:                                # pragma: no cover
        return ords, f"rerank: off (pylate unavailable: {type(e).__name__})"
    try:
        model = models.ColBERT(model_name_or_path=RERANK_MODEL)
        docs = [gt.node(conn, run, o)["body"] for o in ords]
        qe = model.encode([query], is_query=True)
        de = model.encode([docs], is_query=False)
        scored = rank.rerank(documents_ids=[list(range(len(ords)))],
                             queries_embeddings=qe, documents_embeddings=de)[0]
        keep = [ords[int(s["id"])] for s in scored[:RERANK_TOP]]
        return keep, f"rerank: {RERANK_MODEL}, kept {len(keep)} of {len(ords)}"
    except Exception as e:                                # pragma: no cover
        return ords, f"rerank: failed ({type(e).__name__}), passed through"


def chunk_label(row, titles: dict | None = None) -> str:
    """R22 display rule, design.md sec 6.15: ONE definition for every
    consumer that shows a chunk's identity. Returns the title for `row`'s
    ord when the titles map has a non-empty string for it, else `doc_id`.
    Never raises on a row missing `ord`, on `titles=None`, or an empty map."""
    t = (titles or {}).get(row.get("ord"))
    return t if isinstance(t, str) and t else row["doc_id"]


def _fit_whole(conn, run, ords: list, bundle, anchors: set) -> tuple[list, int]:
    """I16: pack WHOLE units until the budget is spent. Never clip.

    The old rule gave every retrieved chunk an equal share, per_doc =
    EVIDENCE_TOTAL_CHARS / n_units, and then excerpted each body down to it. At
    the walk sizes this system actually returns (~90 units) that is 600 chars
    apiece -- 4.4% of a 13,720-char document -- and the measured consequence is
    the whole point:

        body=41,907 chars -> excerpt returned 500 chars
        'kurt cobain' in body: True | in excerpt: False

    The answer was cut out of the evidence by the budget, and no amount of
    tuning WHERE to cut fixes that. Operator, 2026-09-17: "Why would you
    truncate any text / I gave you the small to big answer to avoid truncation."

    So: take units in score order (anchors first -- they are where the answer
    most likely is, I8), keep each one ENTIRE, and stop when the next one will
    not fit. Fewer, complete units beat more fragments: a 600-char shard of an
    article cannot entail anything, while twelve whole sections can. The budget
    is unchanged; only its allocation is.

    Returns (kept_ords, per_doc) where per_doc is the largest kept body, so the
    downstream excerpt() call is a no-op on every unit it is handed.
    """
    if not ords:
        return ords, 300
    scores = getattr(bundle, "scores", {}) or {}
    order = sorted(ords, key=lambda o: (o not in anchors, -float(scores.get(o, 0.0)), o))
    kept, used, widest = [], 0, 300
    for o in order:
        body = (gt.node(conn, run, o) or {}).get("body") or ""
        n = len(body)
        if kept and used + n > EVIDENCE_TOTAL_CHARS:
            continue                      # try the next, smaller unit
        kept.append(o)
        used += n
        widest = max(widest, n)
        if used >= EVIDENCE_TOTAL_CHARS:
            break
    # restore the caller's order so the VALID IDS header and the bodies agree
    keep = set(kept)
    return [o for o in ords if o in keep], min(widest, EVIDENCE_TOTAL_CHARS)


def _split_paragraphs(body: str, n_chars: int) -> list[str]:
    """I15. Paragraphs of `body`, at a granularity excerpt() can actually SELECT
    from. Splitting on blank lines alone is wrong for any source whose paragraph
    separator is the single newline (wikitext: blank lines only wrap headings --
    chunkgraph R23(a)). When the blank-line blocks are all bigger than the
    budget, NONE of them can be chosen and the excerpt degenerates to a fragment
    of whichever block came first.

    Measured on ab-document before this fix: a 41,907-char body split into 29
    blocks; excerpt returned 500 chars -- 1.2% of the document -- and the gold
    term "kurt cobain", present in the body, was NOT in the excerpt. On
    ab-section a 6,747-char body split into ONE block, so excerpt could not
    select within it at all and just took the opening 1,500 chars.

    The test is self-correcting and needs no corpus statistics: if the median
    blank-line block is at least as large as the whole budget, re-split on
    single newlines so there are units small enough to choose between."""
    blocks = [p.strip() for p in re.split(r"\n\s*\n", body or "") if p.strip()]
    if not blocks:
        return []
    med = sorted(len(b) for b in blocks)[len(blocks) // 2]
    if med >= n_chars:
        finer = [p.strip() for p in (body or "").split("\n") if p.strip()]
        if len(finer) > len(blocks):
            return finer
    return blocks


def excerpt_spans(
    body: str, query: str, n_chars: int = MAX_CHUNK_CHARS, source_id: str | int = ""
) -> list[grounding.SourceSpan]:
    """T3: verbatim sentence spans from `body` with exact character offsets."""
    return grounding.select_relevant_spans(
        query, body, source_id=source_id, max_chars=n_chars
    )


def excerpt(body: str, query: str, n_chars: int = MAX_CHUNK_CHARS, embed=None) -> str:
    """I8. The paragraphs of `body` most relevant to the prompt, in SOURCE order,
    within n_chars. Relevance = lexical (distinct prompt terms, then hits)
    blended with dense cosine(embed(prompt), embed(paragraph)) when `embed` is
    given. The dense half is not optional in practice: measured on cj37, the
    prompt terms (morocco / first / elections) are densest in the essay's
    introduction, while the paragraphs that answer HOW say registration,
    districts, voting -- zero lexical overlap with "organized". Lexical-only
    excerpting served the introduction and the judge said neutral; the full
    document judged ENTAILS. With no hit and no embed, the opening is
    returned -- the case a reader should distrust. Deterministic."""
    qt = set(gt.tokenize(query))
    paras = _split_paragraphs(body, n_chars)                                   # I15
    if not paras:
        return ""
    lex = []
    for p in paras:
        toks = gt.tokenize(p)
        hits = sum(1 for t in toks if t in qt)
        distinct = len({t for t in toks if t in qt})
        lex.append(distinct * 10 + hits)
    mx = max(lex) or 1
    score = [x / mx for x in lex]
    if embed is not None:
        try:
            import numpy as _np
            E = embed([query] + [p.replace("\n", " ") for p in paras])
            cos = (E[1:] @ E[0]).tolist()
            lo, hi = min(cos), max(cos)
            cosn = [(c - lo) / (hi - lo) if hi > lo else 0.0 for c in cos]
            score = [0.5 * a + 0.5 * b for a, b in zip(score, cosn)]
        except Exception as e:
            # Graceful degrade to lexical-only scoring, but SAY SO (R2.3/R5
            # honest-fallback): a silently absent dense signal is how short
            # chunks quietly stop excerpting well.
            warnings.warn(f"excerpt: dense scoring failed, lexical only "
                          f"({type(e).__name__}: {str(e)[:120]})",
                          RuntimeWarning, stacklevel=2)
    if max(score) <= 0:
        return _clip(body, n_chars)
    order = sorted(range(len(paras)), key=lambda k: (-score[k], k))
    # Breadth over depth: cap each paragraph at a third of the budget so at
    # least three ranked paragraphs reach the reader. Measured on cj37:
    # paragraphs run ~1,100 chars against a 1,500 budget, so uncapped the
    # excerpt was ONE paragraph -- the introduction -- and the paragraphs that
    # answered HOW (ranks 2, 4, 5, 6) never got in, whatever the scoring.
    cap = max(n_chars // 3 - 1, 300)            # three capped pieces + separators fit exactly
    keep, spent = [], 0
    for k in order:
        if score[k] <= 0:
            break
        cost = min(len(paras[k]), cap) + 1
        if spent + cost > n_chars and keep:
            continue
        keep.append(k); spent += cost
        if spent >= n_chars:
            break
    keep.sort()
    def _window(par):
        """Clip a kept paragraph to `cap` starting at the first LINE that carries
        a prompt term -- head-clipping lost the very term that selected the
        paragraph (measured: 12 of 40 term-bearing documents rendered without
        it). With no hit in the paragraph (dense-picked), clip from the head."""
        lines_ = [l for l in par.split(chr(10)) if l.strip()]
        start = 0
        for i_, l in enumerate(lines_):
            if set(gt.tokenize(l)) & qt:
                start = i_
                break
        words = " ".join(lines_[start:]).split()
        # and within that line: if the hit word sits past the clip point,
        # begin a few words before it (Brown sentences run to 1,026 chars).
        pos = 0
        for w_i, w in enumerate(words):
            if set(gt.tokenize(w)) & qt:
                pos = w_i
                break
        head_len = len(" ".join(words[:pos]))
        if head_len > cap // 2:
            words = words[max(0, pos - 8):]
        return _clip(" ".join(words), cap)
    text = " ".join(_window(paras[k]) for k in keep)
    return _clip(text, n_chars)


# ------------------------------------------------------------------ I3 render

def render_bundle(conn, run, bundle, terms: dict, concept: dict,
                  ords: list[int] | None = None,
                  max_chunks_per_community: int = 1000, embed=None) -> str:
    """Deterministic evidence text (I3). Same bundle -> same string.

    Every chunk in `ords` is rendered: the VALID IDS header must match the
    bodies shown, or the model is asked to judge chunks it cannot see
    (measured: 64 listed, 56 shown, coverage 0.88). Cutting is the rerank
    stage's job (I7), not this function's."""
    ords = list(ords) if ords is not None else list(bundle.sampled)
    anchors = set(getattr(bundle, "anchors", []) or [])
    per_doc = None
    if WHOLE_UNITS:                                                        # I16
        ords, per_doc = _fit_whole(conn, run, ords, bundle, anchors)
    keep = set(ords)
    if per_doc is None:
        # scale the per-document budget so the whole bundle stays under the cap
        n_a = len(anchors & keep); n_o = max(len(keep) - n_a, 0)
        unit = EVIDENCE_TOTAL_CHARS / max(n_o + ANCHOR_MULT * n_a, 1)
        per_doc = int(max(300, min(MAX_CHUNK_CHARS, unit)))
    touched = [t for t in gt.communities_touched(conn, run, ords)]
    cid_of = {o: gt.node(conn, run, o)["cid"] for o in ords}
    titles = pg_store.node_titles(conn, run.run_id, ords)                      # R22
    lines = [f"PROMPT: {bundle.query}", "",
             f"VALID IDS ({len(ords)} chunks -- return exactly {len(ords)} verdicts, "
             f"copy these numbers exactly): " + ", ".join(str(o) for o in ords), "",
             f"The chunks are grouped by community for context; judge each chunk "
             f"by its own [id=...] tag.", ""]
    for t in touched:
        c = t["cid"]
        mine = [o for o in ords if cid_of[o] == c]
        lm = gt.local_medoid(conn, run, mine, weights=bundle.scores)
        gm = gt.community(conn, run, c)["medoid"]
        lines += [f"== COMMUNITY c{c} · {t['hits']} of {t['size']} members retrieved",
                  f"   as the prompt sees it: {' / '.join(terms.get(c, []))}",
                  f"   unsupervised concept:  {' / '.join(concept.get(c, []))}",
                  f"   local medoid #{lm} · global medoid #{gm}"]
        for o in mine[:max_chunks_per_community]:
            nd = gt.node(conn, run, o)
            budget = per_doc * (ANCHOR_MULT if o in anchors else 1)
            lines.append(f"   [id={o}] ({chunk_label(nd, titles)}) {excerpt(nd['body'], bundle.query, budget, embed)}")
        if len(mine) > max_chunks_per_community:
            lines.append(f"   (+{len(mine) - max_chunks_per_community} more retrieved in c{c})")
        lines.append("")
    xc = [x for x in gt.cross_community(conn, run, ords) if x["ord"] in keep]
    if xc:
        lines.append("== IN BETWEEN (retrieved chunks with edges into other retrieved communities)")
        for x in xc[:8]:
            nd = gt.node(conn, run, x["ord"])
            reach = ", ".join(f"c{k}" for k in x["foreign_cids"])
            lines.append(f"   [id={x['ord']}] c{x['cid']} -> {reach} · "
                         f"{excerpt(nd['body'], bundle.query, 300, embed)}")
    return "\n".join(lines)


# ------------------------------------------------------------ I6 parse, I1 check

def citations(text: str) -> list[int]:
    seen, out = set(), []
    for m in _CITE.finditer(text or ""):
        o = int(m.group(1))
        if o not in seen:
            seen.add(o); out.append(o)
    return out


def parse_reply(text: str) -> dict | None:
    """I6. {'verdicts': [{ord, verdict, why}], 'answer': str} or None."""
    text = _THINK.sub("", text or "").strip()
    cand = None
    m = _FENCE.search(text)
    if m:
        cand = m.group(1)
    else:
        i, j = text.find("{"), text.rfind("}")
        if i != -1 and j > i:
            cand = text[i:j + 1]
    if not cand:
        return None
    try:
        obj = json.loads(cand)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("verdicts"), list):
        return None
    verdicts, seen = [], set()
    for v in obj["verdicts"]:
        try:
            o = int(v["id"] if "id" in v else v["ord"]); vd = str(v.get("verdict", "")).lower().strip()
        except (KeyError, TypeError, ValueError):
            continue
        if vd in VERDICTS and o not in seen:               # first verdict per id wins
            seen.add(o)
            verdicts.append({"ord": o, "verdict": vd, "why": str(v.get("why", ""))[:200]})
    return {"verdicts": verdicts, "answer": str(obj.get("answer", "")).strip()}


def check(parsed: dict, shown: list[int]) -> dict:
    """I1 on both channels."""
    allowed = set(shown)
    verdict_of = {v["ord"]: v["verdict"] for v in parsed["verdicts"]}
    foreign = sorted(o for o in verdict_of if o not in allowed)
    entailed = [v["ord"] for v in parsed["verdicts"]
                if v["verdict"] == "entails" and v["ord"] in allowed]
    cited = citations(parsed["answer"])
    foreign += [o for o in cited if o not in allowed and o not in foreign]
    self_contra = [o for o in cited if o in allowed and o not in entailed]
    judged = [o for o in verdict_of if o in allowed]
    return {"entailed": entailed,
            "contradicts": [v["ord"] for v in parsed["verdicts"]
                            if v["verdict"] == "contradicts" and v["ord"] in allowed],
            "cited": [o for o in cited if o in allowed],
            "foreign": foreign, "self_contradicting": self_contra,
            "coverage": (len(judged) / len(allowed)) if allowed else 0.0}


# --------------------------------------------------------------- I5 backends

def _via_openrouter(system: str, user: str, timeout: float,
                    retries: int = ATTEMPTS, images: list[bytes] | None = None,
                    max_tokens: int | None = None, model: str | None = None,
                    response_format: dict | None = None) -> tuple[str, str]:
    """Send one JSON-mode completion using the shared OpenRouter transport.

    Same shape as rl_V2/src/build_pools_r3.py::_openrouter_chat, which runs
    against this endpoint without incident: stdlib urllib, reasoning disabled,
    three attempts with exponential backoff on ANY failure except 400/401/403,
    and empty content treated as a failure worth retrying. httpx with a
    connect-only retry was measured to die on a TLS handshake timeout that the
    endpoint did not reproduce a minute later.

    Args:
        system: System instruction.
        user: User prompt text.
        timeout: Per-attempt timeout in seconds.
        retries: Maximum request attempts.
        images: Optional PNG payloads.
        max_tokens: Optional completion cap.
        model: Optional OpenRouter model override.
        response_format: Optional OpenRouter response-format object; defaults to JSON object mode.
    Returns:
        Response content and provider/model identity.
    Raises:
        RuntimeError: If credentials are absent or every attempt fails.
    Require: OpenRouter credentials are configured.
    Guarantee: Provider identity names the selected model.
    Maintain: Reasoning and existing retry behavior remain unchanged.
    Assert: Empty content does not count as success.
    """
    import json as _json
    import random
    import time
    import urllib.error
    import urllib.request
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY unset")
    content = user
    if images:                                                          # I12
        import base64
        content = [{"type": "text", "text": user}] + [
            {"type": "image_url", "image_url": {"url":
                "data:image/png;base64," + base64.b64encode(im).decode()}}
            for im in images]
    selected_model = model or OPENROUTER_MODEL
    payload = {"model": selected_model, "temperature": 0.1,
               "max_tokens": max_tokens or MAX_TOKENS,
               "reasoning": {"enabled": False},                        # I5
               "provider": {"sort": "throughput"},        # measured 62 s vs ~20 s across providers
               "response_format": response_format or {"type": "json_object"},
               "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": content}]}
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                OPENROUTER_URL, data=_json.dumps(payload).encode("utf-8"),
                headers={"Authorization": "Bearer " + key,
                         "Content-Type": "application/json",
                         "HTTP-Referer": "http://localhost/chunkgraph",
                         "X-Title": "chunkgraph walker"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = _json.load(r)
            ch = (d.get("choices") or [{}])[0]
            content = (ch.get("message") or {}).get("content") or ""
            if ch.get("finish_reason") == "length" and not content.rstrip().endswith("}"):
                raise RuntimeError(f"truncated at max_tokens={max_tokens or MAX_TOKENS} "
                                   f"(finish_reason=length, {len(content)} chars)")
            if content.strip():
                return content, f"openrouter:{selected_model}"
            last = RuntimeError("openrouter returned empty content")
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403):
                raise
            last = e
        except Exception as e:                                          # noqa: BLE001
            last = e
        if attempt < retries - 1:
            time.sleep(1.5 * (2 ** attempt) + random.uniform(0, 1.0))
    raise RuntimeError(f"openrouter exhausted {retries} attempts: "
                       f"{type(last).__name__}: {str(last)[:200]}")


def _via_ollama(system: str, user: str, timeout: float) -> tuple[str, str]:
    import ollama
    client = ollama.Client(host=_host(), timeout=timeout)
    kw = {"model": OLLAMA_MODEL, "format": "json",
          "messages": [{"role": "system", "content": system},
                       {"role": "user", "content": user}],
          "options": {"temperature": 0.1, "num_predict": MAX_TOKENS,
                      "num_ctx": NUM_CTX}}                                # I2
    try:
        resp = client.chat(think=False, **kw)                            # I5
    except TypeError:                                                    # older client
        resp = client.chat(**kw)
    content = resp["message"]["content"] if isinstance(resp, dict) else resp.message.content
    return (content or ""), f"ollama:{OLLAMA_MODEL}"


def _followup_answer(conn, run, bundle, entailed, embed, timeout, backend) -> dict:
    """Stage two: answer from the ENTAILED excerpts only (I6). Citations are
    checked against the entailed set; anything else is self-contradiction."""
    lines = [f"PROMPT: {bundle.query}", "", "ENTAILED EXCERPTS:"]
    for o in entailed:
        nd = gt.node(conn, run, o)
        lines.append(f"   [id={o}] ({nd['doc_id']}) "
                     f"{excerpt(nd['body'], bundle.query, MAX_CHUNK_CHARS * ANCHOR_MULT, embed)}")
    user = chr(10).join(lines)
    res = {"answer_stage": "followup", "answer_error": None}
    try:
        text, _ = backend(ANSWER_SYSTEM, user, timeout)
    except Exception as e:                                          # I4
        res["answer_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        return res
    obj = None
    try:
        i, j = text.find("{"), text.rfind("}")
        obj = json.loads(text[i:j + 1]) if i != -1 and j > i else None
    except json.JSONDecodeError:
        obj = None
    ans = str((obj or {}).get("answer", "")).strip()
    if not ans:
        res["answer_error"] = "follow-up returned no answer"
        return res
    cited = citations(ans)
    res["answer"] = ans
    res["cited"] = [o for o in cited if o in set(entailed)]
    res["self_contradicting"] = [o for o in cited if o not in set(entailed)]
    return res


def answer(conn, run, bundle, terms: dict, concept: dict,
           timeout: float = 90.0, use_rerank: bool = True, embed=None) -> dict:
    """Classify then answer. Never raises on transport failure (I4).

    Returns {ok, backend, text, answer, verdicts, entailed, contradicts, cited,
    foreign, self_contradicting, coverage, shown, rerank_note, evidence,
    drafted_at, error}.
    """
    ords, note = (rerank(conn, run, bundle.query, list(bundle.sampled))
                  if use_rerank else (list(bundle.sampled), "rerank: skipped"))
    evidence = render_bundle(conn, run, bundle, terms, concept, ords=ords, embed=embed)
    out = {"ok": False, "backend": None, "text": "", "answer": "", "verdicts": [],
           "entailed": [], "contradicts": [], "cited": [], "foreign": [],
           "self_contradicting": [], "coverage": 0.0, "shown": ords,
           "rerank_note": note, "evidence": evidence,
           "drafted_at": datetime.now(timezone.utc).isoformat(),
           "error": None, "fallback_reason": None, "note": None}
    errors = []
    backends = [_via_openrouter, _via_ollama]
    if len(evidence) > OLLAMA_MAX_CHARS:
        backends = [_via_openrouter]
        out["note"] = (f"ollama fallback skipped: {len(evidence)} chars exceeds "
                       f"{OLLAMA_MAX_CHARS} (would truncate in num_ctx and run for minutes)")
    for backend in backends:                                             # I5 order
        try:
            text, name = backend(SYSTEM, evidence, timeout)
        except Exception as e:                                           # I4
            errors.append(f"{backend.__name__}: {type(e).__name__}: {str(e)[:300]}")
            continue
        out["text"] = text                       # last raw reply, even on failure
        parsed = parse_reply(text)
        if parsed is None:                                               # I6
            errors.append(f"{name}: reply was not the JSON object asked for "
                          f"({len(text)} chars)")
            continue
        verdict = check(parsed, ords)                                    # I1
        if verdict["coverage"] == 0.0:
            # every ord it named is foreign, or it named none: not an answer.
            errors.append(f"{name}: judged 0 of {len(ords)} shown chunks "
                          f"({len(verdict['foreign'])} foreign ids)")
            continue
        if not parsed["answer"].strip() and not verdict["entailed"]:          # I14
            # Judged every chunk, entailed none, said nothing. That is not an
            # answer -- treat it like coverage==0 above and let the next backend
            # try, rather than returning ok=True with answer="". The verdicts
            # ARE kept: they are the evidence for WHY there is no answer, and
            # dropping them would leave the caller unable to tell this apart
            # from a transport failure (Article XI).
            out.update(parsed); out.update(verdict)
            out["text"] = text
            errors.append(f"{name}: entailed 0 of {len(ords)} judged chunks and "
                          f"returned an empty answer ({len(text)} chars of reply)")
            continue
        out.update(parsed); out.update(verdict)
        out["backend"], out["text"], out["ok"] = name, text, True
        out["answer_stage"] = "single"
        if errors:                              # a fallback answered: say why
            out["fallback_reason"] = " | ".join(errors)
        if verdict["entailed"] and not parsed["answer"].strip():
            # Measured: 64 verdicts then an empty answer with one chunk judged
            # entailing. A second, smaller call over the entailed excerpts only.
            out.update(_followup_answer(conn, run, bundle, verdict["entailed"],
                                        embed, timeout, backend))
        return out
    out["error"] = " | ".join(errors + ([out["note"]] if out.get("note") else [])) or "no backend available"
    return out


# ------------------------------------------- 6.6 reason over community evidence

BRIEF_CHARS = 700
EVIDENCE_PER_BRIEF = 3      # top walk-scored retrieved chunks per community, besides the medoids


def _call(system: str, user: str, timeout: float,
          images: list[bytes] | None = None,
          max_tokens: int | None = None) -> tuple[str, str]:
    """OpenRouter then Ollama (I5 order). Raises when both fail (I4 is handled
    by the caller, which never lets that raise out of reason()). Images reach
    OpenRouter only; the Ollama fallback is text-only (I12)."""
    errors = []
    backends = [_via_openrouter, _via_ollama]
    if len(user) > OLLAMA_MAX_CHARS:
        backends = [_via_openrouter]
        errors.append(f"ollama skipped: {len(user)} chars exceeds {OLLAMA_MAX_CHARS}")
    for backend in backends:
        try:
            if backend is _via_openrouter:
                return backend(system, user, timeout, images=images, max_tokens=max_tokens)
            return backend(system, user, timeout)
        except Exception as e:                                          # noqa: BLE001
            errors.append(f"{backend.__name__}: {type(e).__name__}: {str(e)[:160]}")
    raise RuntimeError(" | ".join(errors))


def _json_obj(text: str) -> dict | None:
    text = _THINK.sub("", text or "").strip()
    m = _FENCE.search(text)
    cand = m.group(1) if m else None
    if cand is None:
        i, j = text.find("{"), text.rfind("}")
        cand = text[i:j + 1] if i != -1 and j > i else None
    if not cand:
        return None
    try:
        obj = json.loads(cand)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def community_briefs(conn, run, bundle, terms: dict, concept: dict,
                     embed=None, n_chars: int = BRIEF_CHARS) -> list[dict]:
    """One brief per community the walk landed in, ranked by presence.
    Deterministic: membership, terms and both medoids are computed, never
    model-chosen (S6, determinism boundary)."""
    touched = gt.communities_touched(conn, run, bundle.sampled)
    cid_of = {o: gt.node(conn, run, o)["cid"] for o in bundle.sampled}
    titles = pg_store.node_titles(conn, run.run_id, bundle.sampled)            # R22
    out = []
    for t in touched:
        c = t["cid"]
        mine = [o for o in bundle.sampled if cid_of[o] == c]
        lm = gt.local_medoid(conn, run, mine, weights=bundle.scores)
        gm = gt.community(conn, run, c)["medoid"]
        def med(o):
            nd = gt.node(conn, run, o)
            return {"ord": o, "doc_id": nd["doc_id"],
                    "label": chunk_label(nd, titles),
                    "excerpt": excerpt(nd["body"], bundle.query, n_chars, embed)}
        top = sorted(mine, key=lambda o: (-bundle.scores.get(o, 0.0), o))[:EVIDENCE_PER_BRIEF]
        out.append({"cid": c, "hits": t["hits"], "size": t["size"],
                    "terms_cond": list(terms.get(c, [])),
                    "terms_unsup": list(concept.get(c, [])),
                    "local": med(lm), "global": med(gm),
                    "evidence": [med(o) for o in top if o not in (lm, gm)]})
    return out


def render_briefs(bundle, briefs: list[dict]) -> str:
    """Deterministic text of the briefs (I3/I11)."""
    ids = sorted({b["local"]["ord"] for b in briefs} | {b["global"]["ord"] for b in briefs}
                 | {e["ord"] for b in briefs for e in b.get("evidence", [])})
    L = [f"PROMPT: {bundle.query}", "",
         "VALID IDS (copy exactly; anything else is discarded): " + ", ".join(map(str, ids)), ""]
    for b in briefs:
        loc_label = b["local"].get("label") or b["local"]["doc_id"]
        glob_label = b["global"].get("label") or b["global"]["doc_id"]
        L += [f"== COMMUNITY c{b['cid']} · {b['hits']} of {b['size']} members retrieved",
              f"   terms as the prompt sees it: {' / '.join(b['terms_cond'])}",
              f"   terms the community holds:   {' / '.join(b['terms_unsup'])}",
              f"   LOCAL medoid (what the walk found here)  [id={b['local']['ord']}] ({loc_label}) {b['local']['excerpt']}",
              f"   GLOBAL medoid (what the community is)     [id={b['global']['ord']}] ({glob_label}) {b['global']['excerpt']}"]
        for e in b.get("evidence", []):
            e_label = e.get("label") or e["doc_id"]
            L.append(f"   retrieved evidence (walk-ranked)        [id={e['ord']}] ({e_label}) {e['excerpt']}")
        L.append("")
    return "\n".join(L)


HYP_SYSTEM = (
    "You are reasoning over COMMUNITY BRIEFS: groups of related documents from a "
    "corpus, each with its characteristic terms and two representative excerpts "
    "tagged [id=<n>]. Propose up to three candidate answers to the PROMPT as "
    "falsifiable statements the briefs could support or refute, then choose one "
    "to pursue and say why in one line. If the PROMPT asks you to FIND or "
    "PROVIDE something (e.g. 'a quote about X') rather than asserting a fact, "
    "each hypothesis MUST be a specific candidate taken from the shown evidence "
    "-- the actual passage, named by its [id] -- never a restatement or "
    "decomposition of the request itself. Reply with ONE JSON object and nothing "
    'else: {"hypotheses": ["<statement>", ...], "chosen": <index>, "why": "<one line>"}'
)
PREM_SYSTEM = (
    "Given the PROMPT, the COMMUNITY BRIEFS and a HYPOTHESIS, list the salient "
    "premises the hypothesis needs to be true. For each premise name the brief "
    "ids ([id=<n>], copied exactly) whose excerpts would support it; use an empty "
    "list if none would. If a DIGEST section is present, its chunk ids are "
    "citable too -- cite the NUMBER before \"=\" when an id is shown as "
    "\"n=source:term\". A premise that cannot be grounded in any cited id must "
    "still be listed, with an empty ids list. Three to six premises. Reply with "
    "ONE JSON object and nothing else: "
    '{"premises": [{"text": "<premise>", "ids": [<id>, ...]}, ...]}'
)
EVAL_SYSTEM = ('For each PREMISE, read ONLY the excerpts cited for it and decide: supports = an excerpt states, about the SAME subject as the premise, information that makes it true or partly true; contradicts = an excerpt states information against it; insufficient = the excerpts do not bear on it. An analogy, an implication drawn from a different subject, or a general statement that could apply to anything is INSUFFICIENT, not supports. '
              + _SCOPE_GUARD
              + ' A reflexive excerpt cited for a POPULATION premise is INSUFFICIENT, not supports. '
              + 'Reply with ONE JSON object and nothing else: {"evaluations": [{"index": <premise index>, "verdict": "supports"|"contradicts"|"insufficient", "why": "<=12 words"}, ...]}')
FINAL_SYSTEM = (
    "Answer the PROMPT using ONLY the SUPPORTED PREMISES and their cited "
    "excerpts. Cite #<id> after each claim. Reply with ONE JSON object and nothing else: "
    '{"answer": "<text with #id citations>"}'
)


ONE_SHOT_SYSTEM = (
    'You are reasoning over COMMUNITY BRIEFS: groups of related documents from a corpus, '
    'each with its characteristic terms and representative excerpts tagged [id=<n>]. Do '
    'all of the following in ONE reply. (1) Propose up to three candidate answers to the '
    'PROMPT as falsifiable statements and choose one, saying why in one line. If the '
    "PROMPT asks you to FIND or PROVIDE something (e.g. 'a quote about X') rather than "
    'asserting a fact, each hypothesis MUST be a specific candidate taken from the shown '
    'evidence -- the actual passage, named by its [id] -- never a restatement or '
    'decomposition of the request itself. (2) List '
    'three to six premises the chosen statement needs, each STATED IN YOUR OWN WORDS '
    '(never a pasted quote), naming the excerpt ids (copied exactly) that would support '
    'it, or an empty list. If a DIGEST section is present, its chunk ids are citable too '
    '-- cite the NUMBER before "=" when an id is shown as "n=source:term". A premise '
    'that cannot be grounded in any cited id must still be listed, with an empty ids '
    'list. (3) Evaluate each premise against ONLY its cited excerpts: supports = an '
    'excerpt states, about the SAME subject, information that makes it true or partly '
    'true; contradicts = states information against it; insufficient = does not bear on '
    'it. Analogy or implication from a different subject is insufficient. '
    + _SCOPE_GUARD +
    ' A reflexive excerpt cited for a population premise is insufficient, not supports. '
    '(4) Answer the '
    'PROMPT using ONLY premises judged supports, citing #<id> after each claim. Reply '
    'with ONE JSON object and nothing else: {"hypotheses": ["<statement>", ...], '
    '"chosen": <index>, "why": "<one line>", "premises": [{"text": "<premise>", "ids": '
    '[<id>, ...]}, ...], "evaluations": [{"index": <premise index>, "verdict": '
    '"supports"|"contradicts"|"insufficient", "why": "<=12 words"}, ...], "answer": '
    '"<text with #id citations, or empty>"}'
)


# ------------------------------- 6.12 structural evidence + combined call (I12/I13)

JUDGE_ADDON = (
    ' (5) Additionally, after the FULL EVIDENCE marker you are shown every '
    'retrieved chunk with a [id=<n>] tag and a VALID IDS list. For EVERY one of '
    'those ids decide on that chunk\'s content alone: entails = it answers or '
    'partly answers the PROMPT; contradicts = it contradicts an answer; neutral '
    '= it carries no information bearing on the prompt. A PARTIAL answer is '
    'entails. Judge every id on its own content against the PROMPT itself -- '
    'not against your chosen hypothesis. Exactly one verdict per '
    'id, copied exactly. Add to the SAME JSON object: "verdicts": [{"id": <id>, '
    '"verdict": "entails"|"contradicts"|"neutral", "why": "<=8 words"}, ...]'
)


def render_structure(conn, run, bundle, pw: dict) -> str:
    """I12: deterministic text of the walked subgraph's structure -- shape plus
    the top DWPC idea pairs with their best chains. Same pw -> same string."""
    L = ["== STRUCTURE (computed, not model-derived)",
         f"   subgraph: {pw['n']} chunks, {pw['edges']} edges, "
         f"{pw['components']} weakly connected component(s), largest holds "
         f"{pw['largest_component_frac']:.0%}, density {pw['density']:.2f}, "
         f"conductance vs rest of corpus {pw['conductance']:.2f}",
         "   strongest idea-to-idea pathways (degree-damped path count, DWPC; "
         "many hub-free paths beat one hub path):"]
    sal = gt.chunk_salient(conn, run,
                           sorted({o for p in pw.get("pairs", []) for o in (p["a"], p["b"])}))
    def name(o):
        return " / ".join((sal.get(o, {}).get("top") or [])[:2]) or f"#{o}"
    for p in pw.get("pairs", [])[:8]:
        chain = " -> ".join(f"[id={o}]" for o in p["path"])
        L.append(f"   {name(p['a'])} [id={p['a']}] <-> {name(p['b'])} [id={p['b']}] "
                 f"dwpc {p['dwpc']:.3f} over {p['n_paths']} paths, best: {chain}")
    if not pw.get("pairs"):
        L.append("   (no anchor pair is connected inside this walk)")
    return "\n".join(L)


def render_digest(touched, keywords, src_counts, chunk_chains, term_chains,
                  term_cond, term_unsup, bindings, pw, resolver: dict | None = None,
                  metrics: dict | None = None) -> str:
    """I12 extension (operator, 2026-09-02): the partitions the pictures draw,
    serialized as compact pregrouped text so the model reasons over structure
    directly, never over pixels. Deterministic: same inputs, same string.

    Sections (one row per item, pipe-packed):
      communities  cid|hits/size|sources|keywords; gains a trailing
                   '|d=<density>|c=<conductance>' per row, and the header
                   grows '|d=density|c=conductance', when `metrics` is
                   supplied (design.md §6.17 W19/W20, T22, 2026-09-03);
                   omitted or empty, the row and header are unchanged.
      chunk_chains len|ids (dendrite order; >20 ids elided head..tail)
      term_chains  len|terms (dendrite order, full)
      term_sets    both / walk_only / global_only (tri-state membership)
      bindings     chunk|its strongest terms (top-quartile tf*idf)
      pathways     a<->b dwpc|best chain; becomes 'dwpc/ppr' when the pairs
                   carry W20's `ppr` column (design.md §6.17, T22,
                   2026-09-03) -- gated on the data, not a flag, so pairs
                   without it render exactly as before.
      resolver     ord -> 'source:top_term'; when given, chunk ids in
                   chunk_chains/pathways/bindings render as 'ord=source:term'
                   instead of bare ordinals (I12 amendment 2026-09-03);
                   omitted, output is unchanged.
      metrics      {cid: community row} from gt.community_metrics(); the
                   caller builds it (T11 resolver posture) -- this function
                   only reads row['density']/row['conductance'].
    """
    def _id(o):
        return f"{o}={resolver[o]}" if resolver and o in resolver else str(o)

    L = ["== DIGEST (computed, not model-authored; ids are citable)"]
    head = "cid|hits/size|sources|keywords" + ("|d=density|c=conductance" if metrics else "")
    L.append(f"communities[{len(touched)}]: {head}")
    for t in touched:
        c = t["cid"]
        mix = ",".join(f"{s}:{n}" for s, n in sorted((src_counts.get(c) or {}).items(),
                                                     key=lambda kv: -kv[1])) or "-"
        suffix = ""
        if metrics:
            m = metrics.get(c) or {}
            d, cnd = m.get("density"), m.get("conductance")
            suffix = ("|d=" + (f"{d:.3f}" if d is not None else "-")
                      + "|c=" + (f"{cnd:.3f}" if cnd is not None else "-"))
        L.append(f"  c{c}|{t['hits']}/{t['size']}|{mix}|"
                 + ",".join((keywords.get(c) or [])[:5]) + suffix)
    L.append(f"chunk_chains[{len(chunk_chains)}]: len|ids (correlation-sorted)")
    for ch in chunk_chains:
        ids = [_id(o) for o in ch]
        row = ">".join(ids) if len(ids) <= 20 else \
            ">".join(ids[:10]) + f"..({len(ids) - 15})>" + ">".join(ids[-5:])
        L.append(f"  {len(ch)}|{row}")
    L.append(f"term_chains[{len(term_chains)}]: len|terms (correlation-sorted)")
    for ch in term_chains:
        L.append(f"  {len(ch)}|{'>'.join(ch)}")
    both = sorted(term_cond & term_unsup)
    L.append("term_sets: both=" + (",".join(both) or "-")
             + "; walk_only=" + (",".join(sorted(term_cond - term_unsup)) or "-")
             + "; global_only=" + (",".join(sorted(term_unsup - term_cond)) or "-"))
    by_chunk: dict = {}
    for o, t, w in bindings:
        by_chunk.setdefault(o, []).append((w, t))
    L.append(f"bindings[{len(by_chunk)}]: chunk|strongest terms")
    for o in sorted(by_chunk):
        ts = [t for w, t in sorted(by_chunk[o], reverse=True)[:4]]
        L.append(f"  {_id(o)}|{','.join(ts)}")
    pairs = pw.get("pairs", [])[:8]
    has_ppr = any("ppr" in p for p in pairs)
    L.append(f"pathways[{len(pairs)}]: a<->b " + ("dwpc/ppr" if has_ppr else "dwpc") + "|best chain")
    for p in pairs:
        score = f"{p['dwpc']:.3f}" + (f"/{p.get('ppr', 0.0):.4f}" if has_ppr else "")
        L.append(f"  {_id(p['a'])}<->{_id(p['b'])} {score}|" + ">".join(_id(o) for o in p["path"]))
    return "\n".join(L)


def render_walk_image(conn, run, bundle, pw: dict, dpi: int = 110) -> bytes:
    """I12: the same picture the operator sees -- left the walked subgraph
    (nodes coloured by community, best DWPC chains in red, anchors ringed),
    right the global community map with the walked communities filled.
    Deterministic (fixed seeds). Returns PNG bytes."""
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx
    palette = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#EECA3B",
               "#B279A2", "#FF9DA6", "#9D755D", "#BAB0AC"]
    ords = list(bundle.sampled)
    edges = gt.subgraph_edges(conn, run, ords)
    G = nx.Graph()
    G.add_nodes_from(ords)
    for e in edges:
        G.add_edge(e["src"], e["dst"], weight=max(e["strength"], 0.01))
    pos = nx.spring_layout(G, seed=7, k=0.9, iterations=120)
    cid_of = {o: (gt.node(conn, run, o)["cid"] or 0) for o in ords}
    best = set()
    for p in pw.get("pairs", [])[:6]:
        best |= {frozenset(t) for t in zip(p["path"], p["path"][1:])}
    fig = plt.figure(figsize=(14, 12))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.75], hspace=0.18)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])
    for e in edges:
        k = frozenset((e["src"], e["dst"]))
        x = [pos[e["src"]][0], pos[e["dst"]][0]]
        y = [pos[e["src"]][1], pos[e["dst"]][1]]
        if k in best:
            ax1.plot(x, y, color="#E45756", lw=2.2, zorder=2)
        else:
            ax1.plot(x, y, color="#999999", lw=0.5, alpha=0.4, zorder=1)
    anchors = set(getattr(bundle, "anchors", []) or [])
    # Top-3 salient terms as a small dithered word cloud per node -- terms are
    # what the operator reads; the ord stays tiny for citation cross-reference.
    # Jitter is seeded per ord so the picture stays deterministic (I3/I12).
    import random as _random
    sal1 = gt.chunk_salient(conn, run, ords)
    offsets = [(0.0, 0.042), (-0.048, -0.034), (0.048, -0.034)]
    # Crowding-aware thinning: a node hemmed in by many neighbours in layout
    # space shows only its top term; anchors and pathway nodes always show 3.
    on_path = {o for p in pw.get("pairs", [])[:6] for o in p["path"]}
    def _n_labels(o):
        if o in anchors or o in on_path:
            return 3
        crowd = sum(1 for u in ords if u != o
                    and abs(pos[u][0] - pos[o][0]) < 0.08
                    and abs(pos[u][1] - pos[o][1]) < 0.08)
        return 3 if crowd <= 2 else (2 if crowd <= 5 else 1)
    for o in ords:
        ax1.scatter(*pos[o], s=170 if o in anchors else 80,
                    color=palette[cid_of[o] % len(palette)],
                    edgecolors="#111111", linewidths=1.6 if o in anchors else 0.4,
                    zorder=3)
        ax1.annotate(str(o), pos[o], fontsize=4.5, ha="center", va="center",
                     zorder=4, alpha=0.8)
        rj = _random.Random(o)
        for i, t in enumerate((sal1.get(o, {}).get("top") or [])[:_n_labels(o)]):
            dx = offsets[i][0] + rj.uniform(-0.012, 0.012)
            dy = offsets[i][1] + rj.uniform(-0.010, 0.010)
            ax1.annotate(t[:16], (pos[o][0] + dx, pos[o][1] + dy),
                         fontsize=6.0 - 0.7 * i, ha="center", va="center",
                         color="#222222", alpha=0.95 - 0.18 * i, zorder=4)
    ax1.set_title(f"walked subgraph: {pw['n']} chunks · {pw['components']} WCC · "
                  f"density {pw['density']:.2f} · conductance {pw['conductance']:.2f}\n"
                  f"red = strongest DWPC pathways · ringed = lexical anchors", fontsize=9)
    ax1.axis("off")
    # ---- global map: community quotient, walked communities filled
    rows = gt.quotient(conn, run)
    cids = sorted({r["cid_a"] for r in rows} | {r["cid_b"] for r in rows}
                  | {c for c in cid_of.values()})
    Q = nx.Graph()
    Q.add_nodes_from(cids)
    for r in rows:
        Q.add_edge(r["cid_a"], r["cid_b"], weight=r["edges"])
    qpos = nx.spring_layout(Q, seed=7)
    size = {c: gt.community(conn, run, c)["size"] for c in cids}
    hit = {}
    for o in ords:
        hit[cid_of[o]] = hit.get(cid_of[o], 0) + 1
    wmax = max((d["weight"] for _, _, d in Q.edges(data=True)), default=1)
    for u, v, d in Q.edges(data=True):
        ax2.plot([qpos[u][0], qpos[v][0]], [qpos[u][1], qpos[v][1]],
                 color="#888888", lw=0.5 + 3.0 * d["weight"] / wmax, alpha=0.5)
    smax = max(size.values()) if size else 1
    for c in cids:
        walked = c in hit
        ax2.scatter(*qpos[c], s=300 + 2200 * size[c] / smax,
                    color=palette[c % len(palette)], alpha=1.0 if walked else 0.25,
                    edgecolors="#111111", linewidths=1.5 if walked else 0.4)
        kw = " ".join((gt.community(conn, run, c)["keywords"] or [])[:3])
        ax2.annotate(f"c{c}" + (f" {hit[c]}/{size[c]}" if walked else "")
                     + (f"\n{kw[:40]}" if kw else ""),
                     qpos[c], fontsize=7 if walked else 5.5, ha="center",
                     va="center", alpha=1.0 if walked else 0.6)
    # Project the strongest DWPC chains onto the community quotient: a red hop
    # between the communities a chain crosses, labeled by the top salient term
    # of the chunk on each side -- the pathway told in terms, not ids.
    seen_hops = set()
    for p in pw.get("pairs", [])[:6]:
        for a, bb in zip(p["path"], p["path"][1:]):
            ca, cb = cid_of.get(a), cid_of.get(bb)
            if ca is None or cb is None or ca == cb:
                continue
            k = frozenset((ca, cb))
            if k in seen_hops:
                continue
            seen_hops.add(k)
            ax2.plot([qpos[ca][0], qpos[cb][0]], [qpos[ca][1], qpos[cb][1]],
                     color="#E45756", lw=2.0, alpha=0.9, zorder=2)
    ax2.set_title("global community map · filled = communities this walk reached "
                  "(hits/size) · red = DWPC pathway hops "
                  "· edge width = inter-community edges", fontsize=9)
    ax2.axis("off")
    # ---- translation layer (bipartite): pathway chunks on top, the salient
    # terms that connect them drawn as their own nodes below. Term x-position
    # is the barycentre of the chunks carrying it (no simulation, I3/I12
    # deterministic). A red hop whose two chunks share NO drawn term is dashed:
    # a semantic bridge -- the spaces agreed on meaning, not vocabulary.
    path_ords = []
    for p in pw.get("pairs", [])[:6]:
        for o in p["path"]:
            if o not in path_ords:
                path_ords.append(o)
    for o in sorted(anchors):
        if o not in path_ords:
            path_ords.append(o)
    path_ords = path_ords[:18]
    K_TERMS = 12
    kept_of = {o: (sal1.get(o, {}).get("kept") or [])[:K_TERMS] for o in path_ords}
    from collections import Counter as _Counter
    deg = _Counter(t for o in path_ords for t in kept_of[o])
    connectors = [t for t, d in deg.most_common() if d >= 2][:18]
    tops = [kept_of[o][0] for o in path_ords
            if kept_of[o] and kept_of[o][0] not in connectors]
    terms_drawn = connectors + list(dict.fromkeys(tops))[:max(0, 24 - len(connectors))]
    x_of = {o: float(i) for i, o in enumerate(path_ords)}
    tx = {}
    for t in terms_drawn:
        xs = [x_of[o] for o in path_ords if t in kept_of[o]]
        tx[t] = sum(xs) / len(xs)
    last = -10.0
    for t in sorted(terms_drawn, key=lambda t: (tx[t], t)):   # collision dither
        if tx[t] - last < 0.62:
            tx[t] = last + 0.62
        last = tx[t]
    for t in terms_drawn:
        for o in path_ords:
            if t in kept_of[o]:
                ax3.plot([x_of[o], tx[t]], [0.93, 0.07], color="#888888",
                         lw=0.9 if t in connectors else 0.45,
                         alpha=0.6 if t in connectors else 0.35, zorder=1)
        ax3.annotate(t[:18], (tx[t], 0.0), fontsize=6.5, ha="center", va="center",
                     color="#333333", zorder=3,
                     bbox=dict(boxstyle="round,pad=0.18", fc="#F2F2F2",
                               ec="#BBBBBB", lw=0.4))
    seen_arc = set()
    for p in pw.get("pairs", [])[:6]:
        for a, bb in zip(p["path"], p["path"][1:]):
            if a not in x_of or bb not in x_of:
                continue
            k = frozenset((a, bb))
            if k in seen_arc:
                continue
            seen_arc.add(k)
            shared = any(t in kept_of[a] and t in kept_of[bb] for t in terms_drawn)
            x1, x2 = x_of[a], x_of[bb]
            xm, h = (x1 + x2) / 2, 1.0 + 0.10 + 0.045 * abs(x2 - x1)
            tt = [i / 23 for i in range(24)]
            xs = [(1 - u) * (1 - u) * x1 + 2 * (1 - u) * u * xm + u * u * x2 for u in tt]
            ys = [(1 - u) * (1 - u) * 1.0 + 2 * (1 - u) * u * h + u * u * 1.0 for u in tt]
            ax3.plot(xs, ys, color="#E45756", lw=1.6,
                     linestyle="-" if shared else (0, (3, 2)), alpha=0.9, zorder=2)
    for o in path_ords:
        ax3.scatter(x_of[o], 1.0, s=170 if o in anchors else 95,
                    color=palette[cid_of.get(o, 0) % len(palette)],
                    edgecolors="#111111", linewidths=1.6 if o in anchors else 0.5,
                    zorder=4)
        ax3.annotate(str(o), (x_of[o], 1.0), fontsize=4.5, ha="center",
                     va="center", zorder=5, alpha=0.8)
        top1 = (sal1.get(o, {}).get("top") or [""])[0]
        ax3.annotate(top1[:16], (x_of[o], 1.055), fontsize=6, ha="left",
                     va="bottom", rotation=32, zorder=5, color="#222222")
    if path_ords:
        ax3.set_xlim(-0.8, max(max(x_of.values()),
                               max(tx.values()) if tx else 0) + 0.8)
    ax3.set_ylim(-0.28, 1.72)
    ax3.axis("off")
    ax3.set_title("translation layer: pathway chunks (top) ↔ their salient terms "
                  "(below, barycentric) · red arc = DWPC hop, dashed = no shared "
                  "drawn term (semantic bridge)", fontsize=9)
    fig.suptitle(f"PROMPT: {bundle.query}"[:140], fontsize=10)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def verify_reason_claims(out: dict, body_by_ord: dict[int, str], *, verifier) -> dict:
    """T2: independently verify `premises` and `answer` against raw chunk bodies.

    Decouples factual entailment from the single-shot LLM's self-judging
    (`ONE_SHOT_SYSTEM + JUDGE_ADDON`) without breaking `I13` transport shape.
    Fails closed: unsupported/contradicted/errored premises and uncited or
    unentailed answer sentences are downgraded or stripped.
    """
    if verifier is None or not out.get("ok"):
        return out

    # 1. Verify each supported premise against its cited raw chunk bodies.
    for pr in out.get("premises") or []:
        if pr.get("verdict") != "supports":
            continue
        raw_texts = [body_by_ord[o] for o in (pr.get("ids") or []) if body_by_ord.get(o)]
        if not raw_texts:
            pr["verdict"] = "insufficient"
            pr["why"] = "missing raw source text"
            continue
        vd = grounding.verify_claim(raw_texts, pr.get("text", ""), verifier=verifier)
        if vd.label != "entails":
            pr["verdict"] = "contradicts" if vd.label == "contradicts" else "insufficient"
            pr["why"] = (
                f"verifier error: {vd.error}"
                if vd.label == "error"
                else f"NLI {vd.label} (ent={vd.entailment:.2f}, con={vd.contradiction:.2f})"
            )[:200]

    sup_ids = sorted(
        {o for pr in (out.get("premises") or []) if pr.get("verdict") == "supports" for o in pr.get("ids") or []}
    )
    out["supported_ids"] = sup_ids

    # 2. Verify each answer sentence has >=1 valid #id citation AND is entailed by raw bodies.
    ans = (out.get("answer") or "").strip()
    report = {
        "kept_claims": 0,
        "dropped_uncited": 0,
        "dropped_foreign": 0,
        "dropped_unentailed": 0,
        "verifier_errors": 0,
    }
    if not ans or not sup_ids:
        out["answer"] = ""
        out["cited"] = []
        out["self_contradicting"] = []
        out["grounding_report"] = report
        return out

    kept_sents = []
    for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9*#])", ans):
        s = sent.strip()
        if not s:
            continue
        cites = citations(s)
        if not cites:
            report["dropped_uncited"] += 1
            continue
        if any(o not in sup_ids for o in cites):
            report["dropped_foreign"] += 1
            continue
        raw_texts = [body_by_ord[o] for o in cites if body_by_ord.get(o)]
        if not raw_texts:
            report["dropped_unentailed"] += 1
            continue
        vd = grounding.verify_claim(raw_texts, _CITE.sub("", s).strip() or s, verifier=verifier)
        if vd.label == "error":
            report["verifier_errors"] += 1
            continue
        if vd.label != "entails":
            report["dropped_unentailed"] += 1
            continue
        report["kept_claims"] += 1
        kept_sents.append(s)

    new_ans = " ".join(kept_sents)
    new_cited = citations(new_ans)
    out["answer"] = new_ans
    out["cited"] = [o for o in new_cited if o in sup_ids]
    out["self_contradicting"] = [o for o in new_cited if o not in sup_ids]
    out["grounding_report"] = report
    return out


def reason(conn, run, bundle, terms: dict, concept: dict, embed=None,
           timeout: float = 90.0, one_shot: bool = True, judge: bool = False,
           structure: str = "image", pw: dict | None = None,
           digest: str | None = None, *, verifier=None) -> dict:
    """Hypothesis -> premises -> evaluate -> answer, over community briefs.
    Never raises on transport or parse failure; every stage is kept (I11).

    one_shot=True (default): ONE model call returns all four sections and the
    same checks apply -- four sequential calls took ~25 s where one takes ~7.
    one_shot=False: four isolated calls, each seeing only what its stage needs.

    judge=True (I13): the SAME single call also receives the full rendered
    evidence and must return a "verdicts" entry per shown chunk -- reason and
    judge are one serialized call, not two buttons. Implies one_shot.
    structure (I12): "image" attaches the rendered subgraph+global map (falls
    back to numbers if the image cannot be built or the model rejects it),
    "text" appends the numbers block, "none" sends neither. pw: precomputed
    pathways dict (gt.pathways); computed here when absent."""
    briefs = community_briefs(conn, run, bundle, terms, concept, embed)
    text = render_briefs(bundle, briefs)
    ex_of = {}
    for b in briefs:
        for m in [b["local"], b["global"]] + list(b.get("evidence", [])):
            ex_of[m["ord"]] = f"[id={m['ord']}] ({m['doc_id']}) {m['excerpt']}"
    valid = set(ex_of)
    out = {"ok": False, "backend": None, "briefs": briefs, "briefs_text": text,
           "hypotheses": [], "hypothesis": "", "why": "", "premises": [],
           "supported_ids": [], "answer": "", "cited": [], "foreign": [],
           "self_contradicting": [], "stages": {}, "error": None,
           "drafted_at": datetime.now(timezone.utc).isoformat()}
    if not briefs:
        out["error"] = "no communities in the walk"
        return out

    images = None                                                       # I12
    if structure != "none":
        if pw is None:
            anch = [o for o in list(valid) + list(bundle.sampled)[:3]
                    if o in set(bundle.sampled)]
            pw = gt.pathways(conn, run, bundle.sampled, sorted(set(anch)))
        out["pw"] = pw
        out["structure"] = render_structure(conn, run, bundle, pw)
        if digest:
            # pregrouped partitions ride as TEXT regardless of image mode --
            # the model reasons over structure, never over pixels.
            out["structure"] += "\n\n" + digest
            text += "\n\n" + digest
            # I13 amendment (2026-09-03): digest chunk ids are always a
            # subset of bundle.sampled (walker_app builds the digest from
            # dendrite_state over bnd.sampled) -- widen valid here so a
            # premise citing a digest-only id is accepted even when judge is
            # off (judge=True already unions valid with bundle.sampled below;
            # this covers the digest-without-judge gap at zero extra cost).
            valid = valid | set(bundle.sampled)
        if structure == "image":
            try:
                images = [render_walk_image(conn, run, bundle, pw)]
                text += ("\n\n(An image is attached: left, the walked subgraph "
                         "with the strongest DWPC pathways in red and lexical "
                         "anchors ringed; right, the global community map with "
                         "walked communities filled. Node numbers are the "
                         "[id=<n>] tags.)")
            except Exception as e:                          # noqa: BLE001
                out["structure_note"] = f"image failed ({type(e).__name__}); numbers sent"
                text += "\n\n" + out["structure"]
        else:
            text += "\n\n" + out["structure"]

    judge_shown = None
    if judge:                                                           # I13
        judge_shown = list(bundle.sampled)
        out["shown"] = judge_shown
        out["evidence"] = render_bundle(conn, run, bundle, terms, concept,
                                        ords=judge_shown, embed=embed)
        out.update({"verdicts": [], "entailed": [], "contradicts": [],
                    "coverage": 0.0})
        text += "\n\n== FULL EVIDENCE (judge every id listed here) ==\n" + out["evidence"]
        valid = valid | set(judge_shown)   # I13: every shown chunk is citable
        one_shot = True
    if one_shot:
        res = _reason_one_shot(out, bundle, text, valid, ex_of, timeout,
                               images=images, judge_shown=judge_shown)
        if verifier is not None and res.get("ok"):
            body_by_ord = {
                o: (gt.node(conn, run, o) or {}).get("body", "")
                for o in valid
            }
            verify_reason_claims(res, body_by_ord, verifier=verifier)
        return res

    def stage(name, system, user):
        t, backend = _call(system, user, timeout)
        out["stages"][name] = t
        out["backend"] = backend
        obj = _json_obj(t)
        if obj is None:
            raise RuntimeError(f"{name}: reply was not the JSON object asked for")
        return obj

    try:
        h = stage("hypothesis", HYP_SYSTEM, text)
        hyps = [str(x).strip() for x in (h.get("hypotheses") or []) if str(x).strip()]
        if not hyps:
            raise RuntimeError("hypothesis: none proposed")
        ci = h.get("chosen", 0)
        ci = int(ci) if isinstance(ci, (int, float, str)) and str(ci).lstrip("-").isdigit() else 0
        ci = min(max(ci, 0), len(hyps) - 1)
        out.update({"hypotheses": hyps, "hypothesis": hyps[ci], "why": str(h.get("why", ""))[:300]})

        p = stage("premises", PREM_SYSTEM, text + "\n\nHYPOTHESIS: " + hyps[ci])
        prem = []
        for item in (p.get("premises") or [])[:8]:
            if isinstance(item, str):                 # model drift: bare-string premise
                item = {"text": item}
            txt = str((item or {}).get("text", "")).strip()
            if not txt:
                continue
            ids, foreign = [], []
            for x in (item.get("ids") or []):
                try:
                    o = int(x)
                except (TypeError, ValueError):
                    continue
                (ids if o in valid else foreign).append(o)                # I9
            out["foreign"] += [o for o in foreign if o not in out["foreign"]]
            prem.append({"text": txt, "ids": ids, "verdict": "insufficient" if ids else "unsupported",
                         "why": "" if ids else "no evidence cited"})
        if not prem:
            raise RuntimeError("premises: none extracted")

        ev_lines = [f"PROMPT: {bundle.query}", f"HYPOTHESIS: {hyps[ci]}", ""]
        for i, pr in enumerate(prem):
            if not pr["ids"]:
                continue
            ev_lines.append(f"PREMISE {i}: {pr['text']}")
            for o in pr["ids"]:
                ev_lines.append("   " + ex_of[o])
            ev_lines.append("")
        e = stage("evaluate", EVAL_SYSTEM, "\n".join(ev_lines))
        for item in (e.get("evaluations") or []):
            try:
                i = int(item.get("index"))
            except (TypeError, ValueError, AttributeError):
                continue
            if 0 <= i < len(prem) and prem[i]["ids"]:
                v = str(item.get("verdict", "")).lower().strip()
                if v in ("supports", "contradicts", "insufficient"):
                    prem[i]["verdict"] = v
                    prem[i]["why"] = str(item.get("why", ""))[:200]
        out["premises"] = prem
        supported = [pr for pr in prem if pr["verdict"] == "supports"]
        sup_ids = sorted({o for pr in supported for o in pr["ids"]})
        out["supported_ids"] = sup_ids

        if supported:
            fl = [f"PROMPT: {bundle.query}", "", "SUPPORTED PREMISES:"]
            for pr in supported:
                fl.append(f"- {pr['text']}")
                for o in pr["ids"]:
                    fl.append("   " + ex_of[o])
            f = stage("answer", FINAL_SYSTEM, "\n".join(fl))
            ans = str(f.get("answer", "")).strip()
            cited = citations(ans)
            out["answer"] = ans
            out["cited"] = [o for o in cited if o in sup_ids]
            out["self_contradicting"] = [o for o in cited if o not in sup_ids]   # I10
        out["ok"] = True
    except Exception as ex:                                              # I4
        tb = ex.__traceback__
        site = ""
        while tb:                                   # innermost in-repo frame
            fn = tb.tb_frame.f_code.co_filename
            if "site-packages" not in fn:
                site = f" at {os.path.basename(fn)}:{tb.tb_lineno}"
            tb = tb.tb_next
        out["error"] = f"{type(ex).__name__}: {str(ex)[:300]}{site}"
    return out


def _reason_one_shot(out: dict, bundle, text: str, valid: set, ex_of: dict,
                     timeout: float, images: list[bytes] | None = None,
                     judge_shown: list[int] | None = None) -> dict:
    """All four sections from one call; I9/I10/I11 applied exactly as staged.
    judge_shown adds the verdicts channel (I13); images attach the structural
    map (I12), retried without the image if the transport rejects it."""
    system = ONE_SHOT_SYSTEM + (JUDGE_ADDON if judge_shown is not None else "")
    mt = JUDGE_MAX_TOKENS if judge_shown is not None else None
    try:
        try:
            t, backend = _call(system, text, timeout, images=images, max_tokens=mt)
        except Exception:
            if not images:
                raise
            out["structure_note"] = "image rejected by transport; retried with numbers"
            t, backend = _call(system, text + "\n\n" + out.get("structure", ""),
                               timeout, max_tokens=mt)
        out["stages"]["one_shot"] = t; out["backend"] = backend
        obj = _json_obj(t)
        if obj is None:
            raise RuntimeError("one_shot: reply was not the JSON object asked for")
        hyps = [str(x).strip() for x in (obj.get("hypotheses") or []) if str(x).strip()]
        if not hyps:
            raise RuntimeError("one_shot: no hypotheses proposed")
        ci = obj.get("chosen", 0)
        ci = int(ci) if isinstance(ci, (int, float, str)) and str(ci).lstrip("-").isdigit() else 0
        ci = min(max(ci, 0), len(hyps) - 1)
        out.update({"hypotheses": hyps, "hypothesis": hyps[ci], "why": str(obj.get("why", ""))[:300]})
        prem = []
        for item in (obj.get("premises") or [])[:8]:
            if isinstance(item, str):                 # model drift: bare-string premise
                item = {"text": item}
            txt = str((item or {}).get("text", "")).strip()
            if not txt:
                continue
            ids, foreign = [], []
            for x in (item.get("ids") or []):
                try:
                    o = int(x)
                except (TypeError, ValueError):
                    continue
                (ids if o in valid else foreign).append(o)                  # I9
            out["foreign"] += [o for o in foreign if o not in out["foreign"]]
            prem.append({"text": txt, "ids": ids, "verdict": "insufficient" if ids else "unsupported",
                         "why": "" if ids else "no evidence cited"})
        if not prem:
            raise RuntimeError("one_shot: no premises extracted")
        for item in (obj.get("evaluations") or []):
            try:
                i = int(item.get("index"))
            except (TypeError, ValueError, AttributeError):
                continue
            if 0 <= i < len(prem) and prem[i]["ids"]:
                v = str(item.get("verdict", "")).lower().strip()
                if v in ("supports", "contradicts", "insufficient"):
                    prem[i]["verdict"] = v; prem[i]["why"] = str(item.get("why", ""))[:200]
        out["premises"] = prem
        sup_ids = sorted({o for pr in prem if pr["verdict"] == "supports" for o in pr["ids"]})
        out["supported_ids"] = sup_ids
        ans = str(obj.get("answer", "")).strip() if sup_ids else ""
        cited = citations(ans)
        out["answer"] = ans
        out["cited"] = [o for o in cited if o in sup_ids]
        out["self_contradicting"] = [o for o in cited if o not in sup_ids]    # I10
        if judge_shown is not None:                                          # I13
            pv = parse_reply(json.dumps({"verdicts": obj.get("verdicts") or [],
                                         "answer": ""}))
            if pv is None or not pv["verdicts"]:
                raise RuntimeError("combined call returned no usable verdicts")
            jc = check(pv, judge_shown)                                      # I1
            out["verdicts"] = pv["verdicts"]
            out["entailed"] = jc["entailed"]
            out["contradicts"] = jc["contradicts"]
            out["coverage"] = jc["coverage"]
            out["foreign"] = sorted(set(out["foreign"]) | set(jc["foreign"]))
        out["ok"] = True
    except Exception as ex:                                                  # I4
        tb = ex.__traceback__
        site = ""
        while tb:                                   # innermost in-repo frame
            fn = tb.tb_frame.f_code.co_filename
            if "site-packages" not in fn:
                site = f" at {os.path.basename(fn)}:{tb.tb_lineno}"
            tb = tb.tb_next
        out["error"] = f"{type(ex).__name__}: {str(ex)[:300]}{site}"
    return out
