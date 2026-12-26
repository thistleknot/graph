#!/usr/bin/env python3
"""term_clouds.py -- Shared primitives for hybrid term clouds (`ppmi_2nd` + ModernBERT-base span clouds).

Spec: .spec/specs/hybrid-term-clouds/requirements.md R4 (and R7-R8 CLI builders added in T3).
Design: .spec/specs/hybrid-term-clouds/design.md.

Exports:
- Constants: MODEL_ID, SCHEDULER
- Pure helpers: _norm_tok, _l2_rows, _l2_csr, compute_ppmi_csr, align_char_span_to_tokens,
  spherical_kmeans_modes, _compile_combined_pattern
- Query-time helpers: match_question_entities, ModernBertSpanEncoder
"""
from __future__ import annotations

import collections
import re
from typing import Any

import numpy as np
import scipy.sparse as sp

MODEL_ID = "answerdotai/ModernBERT-base"
SCHEDULER = r"C:\Users\user\Documents\ComfyUI\gpu_schedule.py"


def _norm_tok(tok: str) -> str:
    """Case-preserving for acronyms/mixed-case tokens; lowercase only if plain Title/lower."""
    if len(tok) >= 2 and (tok.isupper() or any(c.isupper() for c in tok[1:])):
        return tok
    return tok.lower()


def _l2_rows(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2-normalization with safe floor `eps`."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, eps)


def _l2_csr(mat: sp.csr_matrix) -> sp.csr_matrix:
    """Row-wise L2-normalization on a CSR sparse matrix."""
    mat = mat.tocsr().astype(np.float32, copy=False)
    norms = np.sqrt(np.asarray(mat.multiply(mat).sum(axis=1)).ravel())
    norms[norms == 0.0] = 1.0
    return (sp.diags(1.0 / norms, dtype=np.float32) @ mat).tocsr()


def compute_ppmi_csr(counts: sp.csr_matrix, alpha: float = 1.0) -> sp.csr_matrix:
    """Compute (context-smoothed) PPMI on a sparse count matrix (rows=terms, cols=contexts).

    When alpha != 1.0, applies Levy & Goldberg (2014) context distribution smoothing: p_alpha(c) ~ count(c)^alpha.
    """
    counts = counts.tocsr().astype(np.float64, copy=False)
    total = float(counts.sum())
    if total <= 0.0 or counts.nnz == 0:
        return sp.csr_matrix(counts.shape, dtype=np.float32)
    row_sum = np.asarray(counts.sum(axis=1)).ravel()
    col_sum = np.asarray(counts.sum(axis=0)).ravel()
    if alpha != 1.0:
        col_pow = np.power(np.maximum(col_sum, 0.0), alpha)
        col_denom = float(col_pow.sum())
        p_col = col_pow / max(col_denom, 1e-18)
    else:
        p_col = col_sum / total

    p_row = row_sum / total
    coo = counts.tocoo()
    denom = p_row[coo.row] * p_col[coo.col]
    valid = (coo.data > 0.0) & (denom > 0.0)
    vals = np.zeros_like(coo.data, dtype=np.float64)
    vals[valid] = np.log((coo.data[valid] / total) / denom[valid])
    pos = vals > 0.0
    out = sp.csr_matrix(
        (vals[pos].astype(np.float32), (coo.row[pos], coo.col[pos])),
        shape=counts.shape,
        dtype=np.float32,
    )
    out.eliminate_zeros()
    return _l2_csr(out)


def _compile_combined_pattern(terms: list[str]) -> tuple[re.Pattern[str], dict[str, list[str]]]:
    """Compile one longest-first case-insensitive alternation regex and a lowercase->exact-terms map.

    Case-sensitive callers filter matches via `raw != term` on the returned candidate list.
    """
    ordered = sorted(terms, key=lambda s: (-len(s), s))
    by_lower: dict[str, list[str]] = collections.defaultdict(list)
    uniq_lower: list[str] = []
    seen: set[str] = set()
    for t in ordered:
        tl = t.lower()
        by_lower[tl].append(t)
        if tl not in seen:
            seen.add(tl)
            uniq_lower.append(re.escape(tl))
    pat = re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(uniq_lower) + r")(?![A-Za-z0-9_])", re.IGNORECASE)
    return pat, dict(by_lower)


def align_char_span_to_tokens(
    offsets: list[tuple[int, int]] | np.ndarray,
    char_start: int,
    char_end: int,
) -> tuple[int, int] | None:
    """Return half-open token span [tok_start, tok_end) overlapping [char_start, char_end).

    Explicitly ignores special tokens whose offset pair is (0, 0).
    """
    t_start, t_end = -1, -1
    for j, pair in enumerate(offsets):
        os_, oe_ = int(pair[0]), int(pair[1])
        if os_ == 0 and oe_ == 0:
            continue
        if max(os_, char_start) < min(oe_, char_end):
            if t_start == -1:
                t_start = j
            t_end = j + 1
    if t_start < 0:
        return None
    return t_start, t_end


def spherical_kmeans_modes(
    U: np.ndarray,
    k_modes: int = 3,
    max_iter: int = 15,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic farthest-point spherical k-means into <= k_modes unit prototypes + mass weights."""
    n, _ = U.shape
    Un = _l2_rows(np.asarray(U, dtype=np.float64))
    if n <= k_modes or n < 4:
        return Un, np.full(n, 1.0 / n, dtype=np.float64)

    mean_v = Un.mean(axis=0, keepdims=True)
    mean_v = _l2_rows(mean_v)[0]
    first = int(np.argmin(Un @ mean_v))
    chosen = [first]
    min_dist = 1.0 - Un @ Un[first]
    while len(chosen) < k_modes:
        nxt = int(np.argmax(min_dist))
        if min_dist[nxt] < 1e-8:
            break
        chosen.append(nxt)
        min_dist = np.minimum(min_dist, 1.0 - Un @ Un[nxt])

    k = len(chosen)
    centers = Un[chosen].copy()
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(max_iter):
        sims = Un @ centers.T
        new_labels = np.argmax(sims, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            mask = labels == c
            if mask.any():
                centers[c] = _l2_rows(Un[mask].mean(axis=0, keepdims=True))[0]

    kept_c, kept_w = [], []
    for c in range(k):
        cnt = int((labels == c).sum())
        if cnt > 0:
            kept_c.append(centers[c])
            kept_w.append(cnt / n)
    return np.asarray(kept_c, dtype=np.float64), np.asarray(kept_w, dtype=np.float64)


def match_question_entities(
    question: str,
    entities: list[tuple[int, str, int]],
    cap: int = 6,
    max_df: int = 2500,
) -> list[dict[str, Any]]:
    """Deterministically match non-overlapping whole-word/phrase entities in `question`.

    Order: longest surface first, then case-folded surface, then `ent_id`; capped at `cap`.
    Skips entities whose `df > max_df` or empty surface.
    """
    if not question or not entities or cap <= 0:
        return []
    q_low = question.lower()
    # Filter to eligible entities whose lowered surface actually appears as a substring first (fast on 40k entities).
    cands: list[tuple[int, str, int]] = []
    for ent_id, surface, df in entities:
        if df > max_df or not surface or not surface.strip():
            continue
        if surface.lower() in q_low:
            cands.append((int(ent_id), surface, int(df)))
    if not cands:
        return []

    cands.sort(key=lambda r: (-len(r[1]), r[1].casefold(), r[0]))
    occupied: list[tuple[int, int]] = []
    matched: list[dict[str, Any]] = []
    for ent_id, surface, df in cands:
        pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(surface)}(?![A-Za-z0-9_])", re.IGNORECASE)
        chosen: tuple[int, int] | None = None
        for m in pat.finditer(question):
            s, e = m.start(), m.end()
            if not any(max(s, os_) < min(e, oe_) for os_, oe_ in occupied):
                chosen = (s, e)
                break
        if chosen is None:
            continue
        occupied.append(chosen)
        matched.append({
            "ent_id": ent_id,
            "surface": surface,
            "df": df,
            "char_start": chosen[0],
            "char_end": chosen[1],
        })
        if len(matched) >= cap:
            break
    return matched


class ModernBertSpanEncoder:
    """Lazy-loaded ModernBERT-base span_mean_top4 (layers -4..-1) encoder for query-time & batch spans."""

    def __init__(self, device: str = "cpu", model_id: str = MODEL_ID):
        self.device_name = device
        self.model_id = model_id
        self._tok = None
        self._model = None
        self._device = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._device = torch.device(self.device_name)
        self._tok = AutoTokenizer.from_pretrained(self.model_id, local_files_only=True)
        self._model = AutoModel.from_pretrained(self.model_id, local_files_only=True).eval().to(self._device)

    def encode_span(
        self,
        text: str,
        char_start: int,
        char_end: int,
        corpus_mean: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Encode one character span inside `text` as L2-normalized 768d mean of layers -4..-1."""
        import torch

        self._ensure_loaded()
        assert self._tok is not None and self._model is not None and self._device is not None
        enc = self._tok(
            text,
            truncation=True,
            max_length=256,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = enc.pop("offset_mapping")[0].numpy()
        span = align_char_span_to_tokens(offsets, char_start, char_end)
        if span is None:
            return None
        ts, te = span
        enc = {k: v.to(self._device) for k, v in enc.items()}
        with torch.inference_mode():
            outputs = self._model(**enc, output_hidden_states=True)
        h_top4 = torch.stack(outputs.hidden_states[-4:], dim=0).mean(dim=0)[0, ts:te].float().cpu().numpy()
        vec = h_top4.mean(axis=0).astype(np.float32)
        if corpus_mean is not None:
            vec = vec - np.asarray(corpus_mean, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-12:
            return None
        return (vec / norm).astype(np.float32)
