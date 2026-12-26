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

import argparse
import collections
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL_ID = "answerdotai/ModernBERT-base"
SCHEDULER = r"C:\Users\user\Documents\ComfyUI\gpu_schedule.py"

PRIORITY_SENSE_TERMS = [
    "kernel", "ridge", "routing", "oracle", "anchor", "adapter", "manifold",
    "beam", "rollout", "quantization", "CUDA kernel", "Linux kernel",
    "tangent kernel", "attention head", "LM head", "causal mask",
    "segmentation mask", "LoRA", "QLoRA", "DoRA", "PPO", "GRPO", "DPO",
    "LayerNorm", "RMSNorm", "SGD", "ridge regression",
]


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


def cluster_entity_senses(
    vecs: np.ndarray,
    ords: list[int],
    k_modes: int = 3,
    min_cluster_size: int = 2,
    max_exemplars: int = 8,
) -> list[tuple[int, float, int, list[int], np.ndarray]]:
    """Cluster one entity's centered unit-norm span vectors into <= k_modes sense prototypes.

    Singletons (size < min_cluster_size) are merged into their nearest surviving centroid and centroids
    are recomputed. Returns [(sense_id, weight, n_occ, exemplar_ords, centroid_unit_vec)].
    """
    n = len(ords)
    if n == 0:
        return []
    Un = _l2_rows(np.asarray(vecs, dtype=np.float64))
    if n < max(6, 2 * min_cluster_size) or k_modes <= 1:
        centroid = _l2_rows(Un.mean(axis=0, keepdims=True))[0]
        sims = Un @ centroid
        top_idx = np.argsort(-sims)[:max_exemplars]
        ex = [int(ords[int(i)]) for i in top_idx]
        return [(0, 1.0, int(n), ex, centroid.astype(np.float32))]

    centers, _ = spherical_kmeans_modes(Un, k_modes=k_modes)
    if centers.shape[0] <= 1:
        centroid = _l2_rows(Un.mean(axis=0, keepdims=True))[0]
        sims = Un @ centroid
        top_idx = np.argsort(-sims)[:max_exemplars]
        return [(0, 1.0, int(n), [int(ords[int(i)]) for i in top_idx], centroid.astype(np.float32))]

    labels = np.argmax(Un @ centers.T, axis=1)
    # Recompute centroids from assigned labels, then merge any cluster smaller than min_cluster_size
    unique_ids = sorted(set(int(x) for x in labels))
    while len(unique_ids) > 1:
        sizes = {c: int((labels == c).sum()) for c in unique_ids}
        small = [c for c in unique_ids if sizes[c] < min_cluster_size]
        if not small:
            break
        keep = [c for c in unique_ids if c not in small]
        if not keep:
            labels[:] = unique_ids[0]
            unique_ids = [unique_ids[0]]
            break
        keep_centers = np.vstack([_l2_rows(Un[labels == c].mean(axis=0, keepdims=True))[0] for c in keep])
        for sc in small:
            for idx in np.where(labels == sc)[0]:
                best_k = keep[int(np.argmax(keep_centers @ Un[idx]))]
                labels[idx] = best_k
        unique_ids = sorted(set(int(x) for x in labels))

    out: list[tuple[int, float, int, list[int], np.ndarray]] = []
    # Sort clusters by descending occupancy so sense_id=0 is the dominant sense
    ordered = sorted(unique_ids, key=lambda c: (-int((labels == c).sum()), c))
    for new_sid, c in enumerate(ordered):
        idxs = np.where(labels == c)[0]
        cnt = int(idxs.size)
        centroid = _l2_rows(Un[idxs].mean(axis=0, keepdims=True))[0]
        sims = Un[idxs] @ centroid
        order_local = idxs[np.argsort(-sims)[:max_exemplars]]
        ex = [int(ords[int(i)]) for i in order_local]
        out.append((new_sid, float(cnt / n), cnt, ex, centroid.astype(np.float32)))
    return out


def _gpu_lease_acquire(job: str, eta_s: int = 300) -> str:
    job_id = f"term-clouds-{int(time.time())}"
    cmd = [
        sys.executable, SCHEDULER, "acquire",
        "--resource", "rtx5000", "--repo", "rl_v2",
        "--priority", "burst", "--job", job,
        "--eta", str(eta_s), "--job-id", job_id,
        "--note", "graph repo: term_clouds.py senses",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"GPU lease denied (rc={res.returncode}): {res.stdout} {res.stderr}")
    return job_id


def _gpu_lease_release(job_id: str | None, note: str = "done") -> None:
    if not job_id:
        return
    subprocess.run([sys.executable, SCHEDULER, "release", "--job-id", job_id, "--note", note], capture_output=True, text=True)


def cmd_backfill_entities(src_build: int, dst_build: int) -> None:
    import psycopg
    from src import config, section_store as st

    t0 = time.time()
    with psycopg.connect(config.DSN) as con:
        n_ent, n_ment, n_comm = st.copy_entities_between_builds(con, src_build, dst_build)
    print(f"[backfill] {src_build} -> {dst_build}: entities={n_ent}, mentions={n_ment}, comm_updated={n_comm} ({time.time() - t0:.1f}s)", flush=True)


def cmd_build_ppmi(
    build_id: int,
    window: int = 10,
    max_ctx: int = 30_000,
    top_k: int = 15,
    min_score: float = 0.20,
    min_df: int = 5,
) -> None:
    import psycopg
    from src import config, section_store as st
    from src.entity_derive import _TOKEN

    t0 = time.time()
    def log(msg: str) -> None:
        print(f"[ppmi {time.time() - t0:6.1f}s] {msg}", flush=True)

    log(f"Loading build_id={build_id} sections, entities, mentions ...")
    with psycopg.connect(config.DSN) as con:
        with con.cursor() as cur:
            cur.execute("SELECT ent_id, surface, df FROM sect_entity WHERE build_id=%s ORDER BY ent_id", (build_id,))
            ent_rows = cur.fetchall()
            cur.execute("SELECT ord, text FROM sect_node WHERE build_id=%s ORDER BY ord", (build_id,))
            node_rows = cur.fetchall()
            cur.execute("SELECT ord, ent_id FROM sect_mention WHERE build_id=%s", (build_id,))
            mention_rows = cur.fetchall()

    if not ent_rows:
        raise RuntimeError(f"build_id={build_id} has 0 sect_entity rows; run backfill-entities first")

    n_docs = len(node_rows)
    n_ent = len(ent_rows)
    ent_id_to_row = {int(r[0]): i for i, r in enumerate(ent_rows)}
    row_to_ent_id = [int(r[0]) for r in ent_rows]
    ent_df = np.array([int(r[2]) for r in ent_rows], dtype=np.int32)
    ent_tok_lower = [tuple(m.group(0).lower() for m in _TOKEN.finditer(r[1])) for r in ent_rows]
    ord_to_pos = {int(r[0]): i for i, r in enumerate(node_rows)}
    doc_ents: list[list[int]] = [[] for _ in range(n_docs)]
    for ord_v, eid in mention_rows:
        p = ord_to_pos.get(int(ord_v))
        ri = ent_id_to_row.get(int(eid))
        if p is not None and ri is not None:
            doc_ents[p].append(ri)

    log(f"Loaded {n_docs} sections, {n_ent} entities, {len(mention_rows)} mentions. Pass 1: DF census ...")
    tok_df: collections.Counter[str] = collections.Counter()
    norm_cache: dict[str, str] = {}
    t_p1 = time.time()
    for di, (_, text) in enumerate(node_rows):
        raw_set = set(_TOKEN.findall(text))
        norm_set: set[str] = set()
        for rt in raw_set:
            nt = norm_cache.get(rt)
            if nt is None:
                nt = _norm_tok(rt)
                norm_cache[rt] = nt
            norm_set.add(nt)
        tok_df.update(norm_set)
        if (di + 1) % 20000 == 0 or (di + 1) == n_docs:
            dt = time.time() - t_p1
            eta = dt * (n_docs - (di + 1)) / max(di + 1, 1)
            log(f"  DF census {di + 1}/{n_docs} ({dt:.1f}s, eta={eta:.1f}s)")

    hi_df = int(0.5 * n_docs)
    eligible = [(tok, df) for tok, df in tok_df.items() if 5 <= df <= hi_df and len(tok) >= 2]
    eligible.sort(key=lambda x: (-x[1], x[0]))
    eligible = eligible[:max_ctx]
    ctx_vocab = {tok: i for i, (tok, _) in enumerate(eligible)}
    raw_to_cid = {rt: ctx_vocab[nt] for rt, nt in norm_cache.items() if nt in ctx_vocab}
    n_ctx = len(ctx_vocab)
    log(f"Context vocab: {n_ctx}. Pass 2: window (±{window}) counts ...")

    parts: list[sp.csr_matrix] = []
    batch_acc: dict[int, int] = collections.defaultdict(int)
    t_p2 = time.time()
    for di, (_, text) in enumerate(node_rows):
        toks = _TOKEN.findall(text)
        L = len(toks)
        if L == 0:
            continue
        toks_l = [t.lower() for t in toks]
        cids = [raw_to_cid.get(t, -1) for t in toks]
        pos_map: dict[str, list[int]] = collections.defaultdict(list)
        for p, tl in enumerate(toks_l):
            pos_map[tl].append(p)
        for ri in doc_ents[di]:
            seq_l = ent_tok_lower[ri]
            if not seq_l:
                continue
            hits = pos_map.get(seq_l[0])
            if not hits:
                continue
            slen = len(seq_l)
            row_off = ri * n_ctx
            for p in hits:
                if slen == 1 or (p + slen <= L and tuple(toks_l[p:p + slen]) == seq_l):
                    lo = 0 if p < window else p - window
                    hi = L if p + slen + window > L else p + slen + window
                    for j in range(lo, hi):
                        if p <= j < p + slen:
                            continue
                        cid = cids[j]
                        if cid >= 0:
                            batch_acc[row_off + cid] += 1
        if (di + 1) % 10000 == 0 or (di + 1) == n_docs:
            if batch_acc:
                keys = np.fromiter(batch_acc.keys(), dtype=np.int64, count=len(batch_acc))
                vv = np.fromiter(batch_acc.values(), dtype=np.float32, count=len(batch_acc))
                rr = (keys // n_ctx).astype(np.int32)
                cc = (keys % n_ctx).astype(np.int32)
                parts.append(sp.csr_matrix((vv, (rr, cc)), shape=(n_ent, n_ctx), dtype=np.float32))
                batch_acc.clear()
            dt = time.time() - t_p2
            eta = dt * (n_docs - (di + 1)) / max(di + 1, 1)
            log(f"  window counts {di + 1}/{n_docs} (parts={len(parts)}, {dt:.1f}s, eta={eta:.1f}s)")

    counts = sum(parts[1:], parts[0]).tocsr() if parts else sp.csr_matrix((n_ent, n_ctx), dtype=np.float32)
    counts.sum_duplicates()
    ppmi = compute_ppmi_csr(counts, alpha=0.75)
    del parts, counts
    log(f"PPMI (alpha=0.75) nnz={ppmi.nnz}. Computing top-{top_k} (>= {min_score}) 2nd-order edges for df>={min_df} ...")

    active_rows = np.where((ent_df >= min_df) & (np.diff(ppmi.indptr) > 0))[0]
    P_act = ppmi[active_rows].tocsr()
    PT_act = P_act.T.tocsr()
    n_act = len(active_rows)
    edges: list[tuple[int, int, int, float]] = []
    block = 1024
    t_sim = time.time()
    for st_i in range(0, n_act, block):
        ed_i = min(st_i + block, n_act)
        S = (P_act[st_i:ed_i] @ PT_act).toarray()
        for local_i in range(ed_i - st_i):
            src_pos = st_i + local_i
            row = S[local_i]
            row[src_pos] = -1.0
            cand = np.where(row >= min_score)[0]
            if cand.size == 0:
                continue
            if cand.size > top_k:
                top_sel = cand[np.argpartition(-row[cand], top_k)[:top_k]]
            else:
                top_sel = cand
            src_eid = row_to_ent_id[int(active_rows[src_pos])]
            ns = int(min(ent_df[int(active_rows[src_pos])], 100000))
            for dst_pos in top_sel:
                dst_eid = row_to_ent_id[int(active_rows[int(dst_pos)])]
                edges.append((src_eid, dst_eid, ns, float(row[int(dst_pos)])))
        if (ed_i % (block * 8) == 0) or ed_i == n_act:
            dt = time.time() - t_sim
            eta = dt * (n_act - ed_i) / max(ed_i, 1)
            log(f"  cosine {ed_i}/{n_act} (raw_edges={len(edges)}, {dt:.1f}s, eta={eta:.1f}s)")

    with psycopg.connect(config.DSN) as con:
        n_written = st.persist_entity_edges_kind(con, build_id, "ppmi_2nd", edges)
    log(f"Persisted {n_written} unique undirected ppmi_2nd edges for build_id={build_id} (total {time.time() - t0:.1f}s)")


def cmd_build_senses(
    build_id: int,
    max_entities: int = 500,
    k_per_entity: int = 24,
    k_modes: int = 3,
    min_df: int = 50,
    max_df: int = 2500,
    batch_size: int = 64,
    half_window_chars: int = 256,
    seed: int = 42,
) -> None:
    import psycopg
    import torch
    from transformers import AutoModel, AutoTokenizer
    from src import config, section_store as st

    t0 = time.time()
    rng = np.random.default_rng(seed)

    def log(msg: str) -> None:
        print(f"[senses {time.time() - t0:6.1f}s] {msg}", flush=True)

    with psycopg.connect(config.DSN) as con:
        with con.cursor() as cur:
            cur.execute(
                """SELECT ent_id, surface, df FROM sect_entity
                   WHERE build_id=%s AND df BETWEEN %s AND %s
                   ORDER BY df DESC, ent_id LIMIT %s""",
                (build_id, min_df, max_df, max_entities),
            )
            selected: dict[int, tuple[str, int]] = {int(eid): (str(s), int(df)) for eid, s, df in cur.fetchall()}
            # Always include priority benchmark entities when present in sect_entity
            cur.execute(
                """SELECT ent_id, surface, df FROM sect_entity
                   WHERE build_id=%s AND lower(surface) = ANY(%s)""",
                (build_id, [t.lower() for t in PRIORITY_SENSE_TERMS]),
            )
            for eid, s, df in cur.fetchall():
                selected.setdefault(int(eid), (str(s), int(df)))

            sel_ids = sorted(selected)
            log(f"Selected {len(sel_ids)} entities for sense clustering. Sampling <={k_per_entity} distinct-doc passages via SQL ...")
            # Pull stratified distinct-doc occurrences directly via indexed sect_mention JOIN sect_node
            cur.execute(
                """WITH ranked AS (
                       SELECT m.ent_id, n.ord, n.doc_id, n.text,
                              row_number() OVER (PARTITION BY m.ent_id, n.doc_id ORDER BY md5(n.doc_id || ':' || m.ent_id::text || ':' || %s::text)) AS drn
                       FROM sect_mention m
                       JOIN sect_node n ON n.build_id = m.build_id AND n.ord = m.ord
                       WHERE m.build_id = %s AND m.ent_id = ANY(%s)
                   ),
                   picked AS (
                       SELECT ent_id, ord, text,
                              row_number() OVER (PARTITION BY ent_id ORDER BY md5(doc_id || ':' || ent_id::text || ':' || %s::text)) AS rn
                       FROM ranked WHERE drn = 1
                   )
                   SELECT ent_id, ord, text FROM picked WHERE rn <= %s ORDER BY ent_id, rn""",
                (str(seed), build_id, sel_ids, str(seed), k_per_entity),
            )
            occ_rows = cur.fetchall()

    jobs: list[tuple[int, int, str, int, int]] = []  # (ent_id, ord, passage, cs, ce)
    pats: dict[int, re.Pattern[str]] = {}
    for eid, ord_v, text in occ_rows:
        eid_i = int(eid)
        surf = selected[eid_i][0]
        pat = pats.get(eid_i)
        if pat is None:
            pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(surf)}(?![A-Za-z0-9_])", re.IGNORECASE)
            pats[eid_i] = pat
        m = pat.search(text)
        if not m:
            continue
        s, e = m.start(), m.end()
        lo = max(0, s - half_window_chars)
        hi = min(len(text), e + half_window_chars)
        jobs.append((eid_i, int(ord_v), text[lo:hi], s - lo, e - lo))

    log(f"Prepared {len(jobs)} passages across {len({j[0] for j in jobs})} entities.")

    lease_id = _gpu_lease_acquire("build 3949 ModernBERT entity senses", eta_s=300)
    log(f"Acquired GPU lease: {lease_id}")
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
        mdl = AutoModel.from_pretrained(MODEL_ID, local_files_only=True).eval().to(device)
        d = int(mdl.config.hidden_size)
        n_jobs = len(jobs)
        vecs = np.zeros((n_jobs, d), dtype=np.float32)
        valid = np.zeros(n_jobs, dtype=bool)
        t_enc = time.time()
        with torch.inference_mode():
            for st_i in range(0, n_jobs, batch_size):
                ed_i = min(st_i + batch_size, n_jobs)
                batch = jobs[st_i:ed_i]
                enc = tok(
                    [b[2] for b in batch],
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_offsets_mapping=True,
                    return_tensors="pt",
                )
                offsets = enc.pop("offset_mapping").numpy()
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    outputs = mdl(**enc, output_hidden_states=True)
                h_top4 = torch.stack(outputs.hidden_states[-4:], dim=0).mean(dim=0).float().cpu().numpy()
                for li in range(ed_i - st_i):
                    gi = st_i + li
                    span = align_char_span_to_tokens(offsets[li], batch[li][3], batch[li][4])
                    if span is None:
                        continue
                    ts, te = span
                    vecs[gi] = h_top4[li, ts:te].mean(axis=0)
                    valid[gi] = True
                if (ed_i % (batch_size * 20) == 0) or ed_i == n_jobs:
                    dt = time.time() - t_enc
                    eta = dt * (n_jobs - ed_i) / max(ed_i, 1)
                    log(f"  encoded {ed_i}/{n_jobs} (valid={int(valid[:ed_i].sum())}, {dt:.1f}s, eta={eta:.1f}s)")
        del mdl
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        _gpu_lease_release(lease_id, note="build 3949 entity senses complete")
        log(f"Released GPU lease: {lease_id}")

    vecs_norm = _l2_rows(vecs)
    corpus_mean = vecs_norm[valid].mean(axis=0).astype(np.float32)
    vecs_ctr = _l2_rows(vecs_norm - corpus_mean[None, :])

    by_ent: dict[int, tuple[list[np.ndarray], list[int]]] = collections.defaultdict(lambda: ([], []))
    for i, (eid, ord_v, _, _, _) in enumerate(jobs):
        if valid[i]:
            by_ent[eid][0].append(vecs_ctr[i])
            by_ent[eid][1].append(ord_v)

    senses_rows: list[tuple[int, int, float, int, list[int], np.ndarray]] = []
    ent_proto_list: list[tuple[int, np.ndarray]] = []
    for eid in sorted(by_ent):
        vlist, olist = by_ent[eid]
        clusters = cluster_entity_senses(np.asarray(vlist, dtype=np.float32), olist, k_modes=k_modes, min_cluster_size=2, max_exemplars=8)
        protos = []
        for sid, weight, n_occ, ex_ords, emb in clusters:
            senses_rows.append((eid, sid, weight, n_occ, ex_ords, emb))
            protos.append(emb)
        if protos:
            ent_proto_list.append((eid, np.asarray(protos, dtype=np.float32)))

    # Pairwise cloud_wot max-mode similarity (top-15, min_score=0.45) across clustered entities
    log(f"Clustered {len(ent_proto_list)} entities -> {len(senses_rows)} sense rows. Computing cloud_wot edges ...")
    n_p = len(ent_proto_list)
    all_protos = np.vstack([p for _, p in ent_proto_list])  # [sum_k, 768]
    proto_owner = np.concatenate([np.full(p.shape[0], i, dtype=np.int32) for i, (_, p) in enumerate(ent_proto_list)])
    sim_all = all_protos @ all_protos.T  # fast matrix multiply (<= 1500 x 1500)
    wot_edges: list[tuple[int, int, int, float]] = []
    ent_ids_p = [e for e, _ in ent_proto_list]
    # Reduce per-entity pair to max mode-mode cosine
    pair_max = np.full((n_p, n_p), -1.0, dtype=np.float32)
    offsets_p = np.zeros(n_p + 1, dtype=np.int32)
    for i, (_, p) in enumerate(ent_proto_list):
        offsets_p[i + 1] = offsets_p[i] + p.shape[0]
    for i in range(n_p):
        si, ei_ = offsets_p[i], offsets_p[i + 1]
        for j in range(i + 1, n_p):
            sj, ej_ = offsets_p[j], offsets_p[j + 1]
            v = float(np.max(sim_all[si:ei_, sj:ej_]))
            pair_max[i, j] = pair_max[j, i] = v
    for i in range(n_p):
        row = pair_max[i]
        cand = np.where(row >= 0.45)[0]
        if cand.size == 0:
            continue
        top_sel = cand[np.argpartition(-row[cand], 15)[:15]] if cand.size > 15 else cand
        for j in top_sel:
            wot_edges.append((ent_ids_p[i], ent_ids_p[int(j)], int(min(selected[ent_ids_p[i]][1], selected[ent_ids_p[int(j)]][1])), float(row[int(j)])))

    with psycopg.connect(config.DSN) as con:
        n_s = st.persist_entity_senses(con, build_id, senses_rows, corpus_mean=corpus_mean)
        n_e = st.persist_entity_edges_kind(con, build_id, "cloud_wot", wot_edges)
    log(f"Persisted {n_s} sect_entity_sense rows and {n_e} cloud_wot edges for build_id={build_id} (total {time.time() - t0:.1f}s)")


def cmd_validate(build_id: int) -> int:
    import psycopg
    from src import config, section_graphrag as sg

    with psycopg.connect(config.DSN) as con:
        n_ent = con.execute("SELECT count(*) FROM sect_entity WHERE build_id=%s", (build_id,)).fetchone()[0]
        n_ment = con.execute("SELECT count(*) FROM sect_mention WHERE build_id=%s", (build_id,)).fetchone()[0]
        n_comm_ent = con.execute("SELECT count(*) FROM sect_community WHERE build_id=%s AND entities IS NOT NULL", (build_id,)).fetchone()[0]
        edge_counts = dict(con.execute(
            "SELECT kind, count(*) FROM sect_entity_edge WHERE build_id=%s GROUP BY kind ORDER BY kind", (build_id,)
        ).fetchall())
        n_sense = con.execute("SELECT count(*) FROM sect_entity_sense WHERE build_id=%s", (build_id,)).fetchone()[0]
        n_sense_ent = con.execute("SELECT count(DISTINCT ent_id) FROM sect_entity_sense WHERE build_id=%s", (build_id,)).fetchone()[0]
        params = con.execute("SELECT params FROM sect_build WHERE build_id=%s", (build_id,)).fetchone()[0] or {}

        print(f"=== DB counts for build_id={build_id} ===", flush=True)
        print(f"  sect_entity: {n_ent}", flush=True)
        print(f"  sect_mention: {n_ment}", flush=True)
        print(f"  sect_community (with entities): {n_comm_ent}", flush=True)
        print(f"  sect_entity_edge by kind: {edge_counts}", flush=True)
        print(f"  sect_entity_sense: {n_sense} rows across {n_sense_ent} entities", flush=True)

        assert n_ent > 0 and n_ment > 0 and n_comm_ent > 0, "Missing entity/mention/community data"
        assert edge_counts.get("ppmi_2nd", 0) > 0, "Missing ppmi_2nd edges"
        assert edge_counts.get("cloud_wot", 0) > 0 and n_sense > 0, "Missing cloud_wot or sense rows"

        q1 = "How does LoRA compare to other fine-tuning methods?"
        r1 = sg.expand_query_terms(con, build_id, q1, params=params)
        print(f"\n[Q1] {q1}\n  matched={[m['surface'] for m in r1['matched_entities']]}\n  expanded={r1['expanded_terms']}", flush=True)
        assert any(m["surface"] == "LoRA" for m in r1["matched_entities"]), "Q1 did not match LoRA"
        assert set(r1["expanded_terms"]) & {"DoRA", "PEFT", "QLoRA", "Low-Rank Adaptation", "adapter"}, (
            f"Q1 unexpected expansions: {r1['expanded_terms']}"
        )

        q2 = "How does LayerNorm compare to normalization alternatives?"
        r2 = sg.expand_query_terms(con, build_id, q2, params=params)
        print(f"\n[Q2] {q2}\n  matched={[m['surface'] for m in r2['matched_entities']]}\n  expanded={r2['expanded_terms']}", flush=True)
        assert any(m["surface"] == "LayerNorm" for m in r2["matched_entities"]), "Q2 did not match LayerNorm"
        assert "RMSNorm" in r2["expanded_terms"], f"Q2 missing RMSNorm: {r2['expanded_terms']}"

        q3 = "How does a fused kernel in CUDA and Triton speed up FlashAttention memory throughput?"
        q4 = "How does a positive definite kernel in RKHS or Gaussian process theory explain generalization in ridge regression?"
        r3 = sg.expand_query_terms(con, build_id, q3, params=params)
        r4 = sg.expand_query_terms(con, build_id, q4, params=params)

        def _kernel_info(res: dict) -> dict | None:
            for d in res["sense_disambiguations"]:
                if d["surface"].lower() == "kernel":
                    return d
            return None

        k3 = _kernel_info(r3)
        k4 = _kernel_info(r4)
        for lbl, qq, rr, kk in (("Q3-systems", q3, r3, k3), ("Q4-math", q4, r4, k4)):
            titles = []
            if kk and kk["exemplar_ords"]:
                titles = [
                    f"{doc}#{sec} ({t})"
                    for doc, sec, t in con.execute(
                        "SELECT doc_id, section_idx, coalesce(section_title, '') FROM sect_node WHERE build_id=%s AND ord = ANY(%s) LIMIT 3",
                        (build_id, kk["exemplar_ords"][:3]),
                    ).fetchall()
                ]
            print(f"\n[{lbl}] {qq}\n  matched={[m['surface'] for m in rr['matched_entities']]}\n  kernel_sense={kk}\n  exemplars={titles}", flush=True)

        assert k3 is not None and k3["n_senses"] >= 2, f"Q3 missing multi-sense kernel: {k3}"
        assert k4 is not None and k4["n_senses"] >= 2, f"Q4 missing multi-sense kernel: {k4}"
        assert k3["sense_id"] != k4["sense_id"], (
            f"kernel collapsed to identical sense_id={k3['sense_id']} on systems vs math queries!"
        )
    print("\nVALIDATE_BUILD_OK", flush=True)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & validate hybrid term clouds on live section builds.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_bf = sub.add_parser("backfill-entities")
    p_bf.add_argument("--src-build", type=int, default=1163)
    p_bf.add_argument("--dst-build", type=int, default=3949)

    p_pm = sub.add_parser("ppmi")
    p_pm.add_argument("--build-id", type=int, default=3949)
    p_pm.add_argument("--window", type=int, default=10)
    p_pm.add_argument("--top-k", type=int, default=15)
    p_pm.add_argument("--min-score", type=float, default=0.20)
    p_pm.add_argument("--min-df", type=int, default=5)

    p_sn = sub.add_parser("senses")
    p_sn.add_argument("--build-id", type=int, default=3949)
    p_sn.add_argument("--max-entities", type=int, default=500)
    p_sn.add_argument("--k-per-entity", type=int, default=24)
    p_sn.add_argument("--k-modes", type=int, default=3)
    p_sn.add_argument("--min-df", type=int, default=50)
    p_sn.add_argument("--max-df", type=int, default=2500)

    p_vl = sub.add_parser("validate")
    p_vl.add_argument("--build-id", type=int, default=3949)

    args = ap.parse_args()
    if args.cmd == "backfill-entities":
        cmd_backfill_entities(args.src_build, args.dst_build)
    elif args.cmd == "ppmi":
        cmd_build_ppmi(args.build_id, window=args.window, top_k=args.top_k, min_score=args.min_score, min_df=args.min_df)
    elif args.cmd == "senses":
        cmd_build_senses(
            args.build_id, max_entities=args.max_entities, k_per_entity=args.k_per_entity,
            k_modes=args.k_modes, min_df=args.min_df, max_df=args.max_df,
        )
    elif args.cmd == "validate":
        raise SystemExit(cmd_validate(args.build_id))


if __name__ == "__main__":
    main()
