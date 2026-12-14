"""Shared raw-source span selection and claim-level NLI provenance verification.

Serves both `section_graphrag.py` (T1/T3) and `interpret.py` (T2/T3) with:
- Exact character-offset sentence spans (`SourceSpan`) into raw source text.
- Query-conditioned extractive span pruning (`select_relevant_spans`) that
  preserves verbatim text and offsets instead of blind head-clipping.
- Windowed NLI claim verification (`verify_claim`) that fails closed on
  contradictions, neutral/unsupported claims, timeouts, and verifier errors.
- Strict markdown-aware grounded-answer filtering (`filter_grounded_answer`).
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Callable, Sequence


_SENT_SPLIT_RE = re.compile(r"[^\r\n]+?(?:[.!?](?=\s|$)|(?=\r?\n|$))", re.UNICODE)
_CITE_OR_LINK_RE = re.compile(r"\[([^\[\]]+)\](?:\(([^)]*)\))?")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+\S")
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|(?:\s*:?-+:?\s*\|)+\s*$")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_WORD_RE = re.compile(r"\w+", re.UNICODE)

DEFAULT_ABSTENTION = (
    "Insufficient grounded evidence: no claim passed citation and entailment verification."
)


@dataclass(frozen=True)
class SourceSpan:
    """Verbatim slice of `raw_text` with exact character offsets."""

    source_id: str | int
    text: str
    start_char: int
    end_char: int
    sentence_idx: int


@dataclass(frozen=True)
class ClaimVerdict:
    """Outcome of verifying one claim against one or more raw source passages."""

    label: str  # "entails" | "contradicts" | "neutral" | "error"
    entailment: float
    contradiction: float
    neutral: float
    error: str | None = None


def split_sentences_with_offsets(
    raw_text: str, *, source_id: str | int = ""
) -> list[SourceSpan]:
    """Split `raw_text` into sentence spans while preserving exact char offsets.

    Guarantee: for every returned `span`, `raw_text[span.start_char:span.end_char] == span.text`.
    Handles repeated sentences, Unicode, single/double newlines, and empty text.
    """
    if not raw_text:
        return []
    spans: list[SourceSpan] = []
    idx = 0
    for m in _SENT_SPLIT_RE.finditer(raw_text):
        s, e = m.start(), m.end()
        raw_slice = raw_text[s:e]
        stripped = raw_slice.strip()
        if not stripped:
            continue
        lead = len(raw_slice) - len(raw_slice.lstrip())
        trail = len(raw_slice) - len(raw_slice.rstrip())
        start_char = s + lead
        end_char = e - trail
        spans.append(
            SourceSpan(
                source_id=source_id,
                text=raw_text[start_char:end_char],
                start_char=start_char,
                end_char=end_char,
                sentence_idx=idx,
            )
        )
        idx += 1
    return spans


def _lexical_span_scores(query: str, texts: Sequence[str]) -> list[float]:
    """Fast deterministic query-relevance score over sentence texts."""
    q_tokens = [w.lower() for w in _WORD_RE.findall(query or "") if len(w) > 1]
    if not q_tokens:
        return [0.0 for _ in texts]
    q_set = set(q_tokens)
    q_bigrams = set(zip(q_tokens, q_tokens[1:])) if len(q_tokens) > 1 else set()
    scores: list[float] = []
    for txt in texts:
        t_tokens = [w.lower() for w in _WORD_RE.findall(txt or "")]
        if not t_tokens:
            scores.append(0.0)
            continue
        t_set = set(t_tokens)
        uni = len(q_set & t_set) / len(q_set)
        bi = 0.0
        if q_bigrams and len(t_tokens) > 1:
            t_bigrams = set(zip(t_tokens, t_tokens[1:]))
            bi = len(q_bigrams & t_bigrams) / len(q_bigrams)
        scores.append(uni + 0.5 * bi)
    return scores


def select_relevant_spans(
    query: str,
    raw_text: str,
    source_id: str | int = "",
    max_chars: int = 2500,
    *,
    scorer: Callable[[str, Sequence[str]], Sequence[float]] | None = None,
) -> list[SourceSpan]:
    """Select verbatim sentence spans within `max_chars`, in original order.

    Replaces blind head-clipping: if an answer sits in the tail of a long
    section, high-scoring sentence spans are retained with exact offsets into
    `raw_text`. Falls back to a query-centered slice if a single sentence
    exceeds `max_chars`.
    """
    if not raw_text or max_chars <= 0:
        return []
    if len(raw_text) <= max_chars:
        spans = split_sentences_with_offsets(raw_text, source_id=source_id)
        return spans or [
            SourceSpan(
                source_id=source_id,
                text=raw_text,
                start_char=0,
                end_char=len(raw_text),
                sentence_idx=0,
            )
        ]

    spans = split_sentences_with_offsets(raw_text, source_id=source_id)
    if not spans:
        return [
            SourceSpan(
                source_id=source_id,
                text=raw_text[:max_chars],
                start_char=0,
                end_char=max_chars,
                sentence_idx=0,
            )
        ]

    score_fn = scorer or _lexical_span_scores
    scores = list(score_fn(query, [s.text for s in spans]))
    ranked = sorted(
        range(len(spans)),
        key=lambda i: (-float(scores[i]), spans[i].start_char),
    )

    chosen_idx: list[int] = []
    used_chars = 0
    for i in ranked:
        sp = spans[i]
        sep = 1 if chosen_idx else 0
        if used_chars + sep + len(sp.text) <= max_chars:
            chosen_idx.append(i)
            used_chars += sep + len(sp.text)

    if not chosen_idx:
        # Single oversized sentence: slice around first query hit while preserving offsets.
        sp = spans[ranked[0]]
        q_words = [w.lower() for w in _WORD_RE.findall(query or "") if len(w) > 2]
        lower_txt = sp.text.lower()
        hit = next((lower_txt.find(w) for w in q_words if lower_txt.find(w) != -1), 0)
        half = max_chars // 2
        rel_start = max(0, min(hit - half, len(sp.text) - max_chars))
        rel_end = rel_start + max_chars
        abs_start = sp.start_char + rel_start
        abs_end = sp.start_char + rel_end
        return [
            SourceSpan(
                source_id=source_id,
                text=raw_text[abs_start:abs_end],
                start_char=abs_start,
                end_char=abs_end,
                sentence_idx=sp.sentence_idx,
            )
        ]

    chosen_idx.sort()
    return [spans[i] for i in chosen_idx]


def render_spans_text(spans: Sequence[SourceSpan]) -> str:
    """Join selected verbatim spans with ellipsis markers where non-adjacent."""
    if not spans:
        return ""
    parts = [spans[0].text]
    for prev, cur in zip(spans, spans[1:]):
        if cur.sentence_idx > prev.sentence_idx + 1:
            parts.append("... " + cur.text)
        else:
            parts.append(cur.text)
    return " ".join(parts)


def _sentence_windows(
    premise_texts: Sequence[str], window_sentences: int = 3
) -> list[str]:
    """Break long premise texts into overlapping N-sentence windows (512-token safe)."""
    windows: list[str] = []
    stride = max(1, window_sentences - 1)
    for text in premise_texts:
        if not text or not text.strip():
            continue
        spans = split_sentences_with_offsets(text)
        if len(spans) <= window_sentences:
            windows.append(text.strip())
            continue
        for i in range(0, len(spans), stride):
            chunk = " ".join(s.text for s in spans[i : i + window_sentences])
            if chunk:
                windows.append(chunk)
            if i + window_sentences >= len(spans):
                break
    return windows


def verify_claim(
    premise_texts: Sequence[str],
    claim: str,
    *,
    verifier: Callable[[str, str], dict | ClaimVerdict] | None = None,
    entail_tau: float = 0.5,
    contra_tau: float = 0.5,
    window_sentences: int = 3,
) -> ClaimVerdict:
    """Verify whether `premise_texts` entails `claim`, failing closed on errors.

    `verifier(premise_window, claim)` returns either a `ClaimVerdict` or a dict
    with keys `entailment`, `contradiction`, `neutral` (and optional `label`).
    """
    windows = _sentence_windows(premise_texts, window_sentences=window_sentences)
    if not windows or not (claim or "").strip():
        return ClaimVerdict("neutral", 0.0, 0.0, 1.0)
    if verifier is None:
        return ClaimVerdict(
            "error",
            0.0,
            0.0,
            0.0,
            error="No NLI verifier configured.",
        )

    best_ent = 0.0
    best_con = 0.0
    best_neu = 0.0
    for win in windows:
        try:
            res = verifier(win, claim)
        except Exception as ex:
            return ClaimVerdict("error", 0.0, 0.0, 0.0, error=f"{type(ex).__name__}: {ex}")
        if isinstance(res, ClaimVerdict):
            if res.label == "error":
                return res
            ent, con, neu = res.entailment, res.contradiction, res.neutral
        elif isinstance(res, dict):
            ent = float(res.get("entailment", 0.0))
            con = float(res.get("contradiction", 0.0))
            neu = float(res.get("neutral", 0.0))
        else:
            return ClaimVerdict(
                "error", 0.0, 0.0, 0.0, error="Invalid verifier return type."
            )
        best_ent = max(best_ent, ent)
        best_con = max(best_con, con)
        best_neu = max(best_neu, neu)

    if best_ent >= entail_tau and best_ent > best_con:
        return ClaimVerdict("entails", best_ent, best_con, best_neu)
    if best_con >= contra_tau and best_con >= best_ent:
        return ClaimVerdict("contradicts", best_ent, best_con, best_neu)
    return ClaimVerdict("neutral", best_ent, best_con, best_neu)


def extract_citations(text: str) -> tuple[list[str], str]:
    """Extract bracketed citation keys (ignoring markdown `[label](url)` links).

    Returns `(cited_keys, claim_without_citations)`.
    """
    keys: list[str] = []
    parts: list[str] = []
    last = 0
    for m in _CITE_OR_LINK_RE.finditer(text or ""):
        if m.group(2) is not None:
            # Markdown link `[label](url)` — keep intact, not a citation.
            continue
        parts.append(text[last : m.start()])
        last = m.end()
        for raw_key in m.group(1).split(","):
            k = raw_key.strip()
            if k:
                keys.append(k)
    parts.append((text or "")[last:])
    clean = re.sub(r"\s+", " ", "".join(parts)).strip()
    return keys, clean


def _split_prose_sentences(line: str) -> list[str]:
    """Split a prose line into sentences, keeping trailing `[cite]` with its sentence."""
    # Attach post-punctuation citations like `Foo. [k#1] Bar.` to `Foo. [k#1]`.
    pattern = re.compile(
        r".+?(?:[.!?](?:\s*\[[^\[\]]+\])?(?=\s|$)|$)",
        re.UNICODE,
    )
    out = [m.group(0).strip() for m in pattern.finditer(line.strip()) if m.group(0).strip()]
    return out


def filter_grounded_answer(
    text: str,
    evidence_by_id: dict[str, str],
    *,
    verifier: Callable[[str, str], dict | ClaimVerdict] | None = None,
    require_citations: bool = True,
    abstention_text: str = DEFAULT_ABSTENTION,
    entail_tau: float = 0.5,
) -> tuple[str, dict]:
    """Filter synthesized markdown/prose so every kept claim is cited & entailed.

    Fixes uncited prose, table rows, and bullet pass-through. Non-claim
    scaffolding (headings, table headers/separators) is retained only when
    backed by >=1 surviving claim. Fails closed to `abstention_text` when
    no claim survives or `evidence_by_id` is empty.
    """
    report = {
        "kept_claims": 0,
        "dropped_uncited": 0,
        "dropped_foreign": 0,
        "dropped_unentailed": 0,
        "verifier_errors": 0,
    }
    if not evidence_by_id or not (text or "").strip():
        return abstention_text, report

    valid = set(evidence_by_id.keys())
    out_lines: list[str] = []
    pending_heading: str | None = None
    in_code = False
    table_header: list[str] = []
    table_has_rows = False

    def _flush_table() -> None:
        nonlocal table_header, table_has_rows
        table_header = []
        table_has_rows = False

    def _check_claim(claim_text: str) -> bool:
        cited, clean_claim = extract_citations(claim_text)
        if require_citations and not cited:
            report["dropped_uncited"] += 1
            return False
        if any(k not in valid for k in cited):
            report["dropped_foreign"] += 1
            return False
        if verifier is not None and cited:
            premises = [evidence_by_id[k] for k in cited]
            verdict = verify_claim(
                premises, clean_claim or claim_text, verifier=verifier, entail_tau=entail_tau
            )
            if verdict.label == "error":
                report["verifier_errors"] += 1
                return False
            if verdict.label != "entails":
                report["dropped_unentailed"] += 1
                return False
        report["kept_claims"] += 1
        return True

    lines = (text or "").splitlines()
    for i, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if not stripped:
            _flush_table()
            if out_lines and out_lines[-1] != "":
                out_lines.append("")
            continue
        if _HEADING_RE.match(stripped):
            _flush_table()
            pending_heading = stripped
            continue
        if _TABLE_ROW_RE.match(stripped):
            if _TABLE_SEP_RE.match(stripped):
                if table_header:
                    table_header.append(stripped)
                continue
            next_is_sep = (
                i + 1 < len(lines) and bool(_TABLE_SEP_RE.match(lines[i + 1].strip()))
            )
            if next_is_sep and not table_header:
                table_header = [stripped]
                continue
            if _check_claim(stripped):
                if pending_heading is not None:
                    out_lines.append(pending_heading)
                    pending_heading = None
                if table_header and not table_has_rows:
                    out_lines.extend(table_header)
                    table_has_rows = True
                out_lines.append(stripped)
            continue

        _flush_table()
        if _LIST_ITEM_RE.match(stripped):
            if _check_claim(stripped):
                if pending_heading is not None:
                    out_lines.append(pending_heading)
                    pending_heading = None
                out_lines.append(stripped)
            continue

        kept_sents = [s for s in _split_prose_sentences(stripped) if _check_claim(s)]
        if kept_sents:
            if pending_heading is not None:
                out_lines.append(pending_heading)
                pending_heading = None
            out_lines.append(" ".join(kept_sents))

    while out_lines and out_lines[-1] == "":
        out_lines.pop()

    if report["kept_claims"] == 0:
        return abstention_text, report
    return "\n".join(out_lines), report
