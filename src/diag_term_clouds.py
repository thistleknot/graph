#!/usr/bin/env python3
"""diag_term_clouds.py -- Benchmark second-order literal/BPE PPMI vs ModernBERT token-span clouds vs WOT/wIGW_bar.

No incumbent found in src/ (checked entity_derive.py, section_sparse.py, .tmp/entity_edge_experiment.py).
Ports wIGW_bar math cleanly from ~/.skills/auto-encoder-schema-translation-wot/scripts/wigw_bar_bench.py,
replacing POT `ot.emd` with exact `scipy.optimize.linprog(..., method="highs")` (`emd_highs`).

Subcommands:
    ppmi   Build literal-token (±10) and BPE (±10) window PPMI + 1st-order entity PPMI on build_id=1163.
    embed  Extract ModernBERT-base token-span clouds (span_mean, endpoints, suffix_only, [CLS]) on rtx5000.
    eval   Run B1 (families/variants), B2a (bare "kernel" sense split), B2b (sense-anchor recovery),
           B3 (inflection-trap ablation), and B4 (cross-space unpaired wIGW_bar PPMI -> sense clouds).
    all    Run ppmi, embed, and eval in sequence.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog, minimize_scalar
from scipy.stats import pearsonr
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config
from src.entity_derive import _TOKEN

BUILD_ID = 1163
MODEL_ID = "answerdotai/ModernBERT-base"
SCHEDULER = r"C:\Users\user\Documents\ComfyUI\gpu_schedule.py"

CACHE_PPMI = ROOT / ".tmp" / "term_clouds_ppmi_1163.npz"
CACHE_MBERT = ROOT / ".tmp" / "term_clouds_modernbert_1163.npz"
OUT_JSON = ROOT / ".tmp" / "term_clouds_bench_20261225.json"
OUT_MD = ROOT / ".tmp" / "term_clouds_report_20261225.md"

AMBIGUOUS_20 = [
    "kernel", "attention", "ridge", "embedding", "head",
    "mask", "routing", "oracle", "anchor", "adapter",
    "manifold", "beam", "rollout", "quantization", "temperature",
    "drift", "pruning", "distillation", "rank", "bridge",
]

SENSE_ANCHORS: dict[str, list[str]] = {
    "kernel": [
        "CUDA kernel", "GPU kernel", "Triton kernel", "Linux kernel",
        "tangent kernel", "transition kernel", "convolutional kernel",
        "exponential kernel", "attention kernel", "Cognitive Kernel",
    ],
    "ridge": ["ridge regression"],
    "head": [
        "attention head", "LM head", "prediction head", "regression head",
        "classifier head", "induction head", "projection head", "talking head",
    ],
    "mask": ["attention mask", "causal mask", "segmentation mask", "sparse mask"],
    "attention": [
        "linear attention", "sparse attention", "cross attention",
        "FlashAttention", "PagedAttention", "Grouped-Query Attention", "Multi-Query Attention",
    ],
}

PARADIGM_FAMILIES: dict[str, list[str]] = {
    "peft": ["LoRA", "QLoRA", "DoRA"],
    "rl_opt": ["PPO", "GRPO", "DPO"],
    "norm": ["LayerNorm", "RMSNorm"],
    "act": ["ReLU", "SiLU", "SwiGLU"],
    "pos_enc": ["RoPE", "ALiBi"],
    "tokenizer": ["BPE", "SentencePiece", "WordPiece"],
    "classic_opt": ["SGD", "ridge regression", "lasso"],
    "reward_eval": ["verifier", "reward model"],
    "ir_metrics": ["BM25", "BLEU"],
    "surf_flash": ["FlashAttention", "Flash Attention"],
    "surf_gqa": ["Grouped-Query Attention", "Grouped Query Attention"],
    "surf_mha": ["multi-head attention", "multihead attention"],
}

INFLECTION_ATION = ["quantization", "regularization", "distillation", "generalization", "optimization"]
INFLECTION_ED = ["quantized", "regularized", "pretrained"]
INFLECTION_ER = ["regularizer"]
INFLECTION_STEM_GROUPS: dict[str, list[str]] = {
    "quantiz": ["quantization", "quantized"],
    "regulariz": ["regularization", "regularized", "regularizer"],
}

BARE_KERNEL_PROBES: dict[str, list[str]] = {
    "systems": ["CUDA kernel", "GPU kernel", "Linux kernel"],
    "math": ["tangent kernel", "convolutional kernel", "transition kernel"],
    "agent": ["Cognitive Kernel"],
}


def get_eval_terms() -> list[str]:
    terms: set[str] = set(AMBIGUOUS_20)
    for vals in SENSE_ANCHORS.values():
        terms.update(vals)
    for vals in PARADIGM_FAMILIES.values():
        terms.update(vals)
    terms.update(INFLECTION_ATION)
    terms.update(INFLECTION_ED)
    terms.update(INFLECTION_ER)
    return sorted(terms)


EVAL_TERMS = get_eval_terms()

# Terms matched case-sensitively (acronyms / mixed-case proper names) so they do not collide with prose.
_CASE_SENSITIVE_TERMS = {
    t for t in EVAL_TERMS
    if any(c.isupper() for c in t) and t not in ("Cognitive Kernel",)
}


def _term_pattern(term: str) -> re.Pattern[str]:
    escaped = re.escape(term)
    flags = 0 if term in _CASE_SENSITIVE_TERMS else re.IGNORECASE
    return re.compile(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])", flags)


def _compile_combined_pattern(terms: list[str]) -> tuple[re.Pattern[str], dict[str, list[str]]]:
    """Compile one longest-first case-insensitive alternation regex and a lowercase->exact-terms map.

    Case-sensitive terms are filtered on match hits via `if term in _CASE_SENSITIVE_TERMS and raw != term`.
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


def _norm_tok(tok: str) -> str:
    """Case-preserving for acronyms/mixed-case tokens; lowercase only if plain Title/lower."""
    if len(tok) >= 2 and (tok.isupper() or any(c.isupper() for c in tok[1:])):
        return tok
    return tok.lower()


def _l2_rows(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, eps)


def _l2_csr(mat: sp.csr_matrix) -> sp.csr_matrix:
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


def _tokenize_with_spans(text: str) -> list[tuple[str, int, int]]:
    return [(_norm_tok(m.group(0)), m.start(), m.end()) for m in _TOKEN.finditer(text)]


def _build_window_counts_from_tokens(
    docs_tokens: list[list[str]],
    term_token_seqs: list[tuple[str, ...]],
    vocab: dict[str, int],
    window: int = 10,
) -> sp.csr_matrix:
    """Count sliding-window (±window) context tokens around each term's token sequence."""
    n_terms = len(term_token_seqs)
    n_ctx = len(vocab)
    # Group multi-token and unigram terms by their first token for fast O(L) scanning
    by_first: dict[str, list[tuple[int, tuple[str, ...]]]] = collections.defaultdict(list)
    for tid, seq in enumerate(term_token_seqs):
        if seq:
            by_first[seq[0]].append((tid, seq))

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    acc: dict[tuple[int, int], int] = collections.Counter()

    for doc in docs_tokens:
        if not doc:
            continue
        ctx_ids = [vocab.get(t, -1) for t in doc]
        L = len(doc)
        for pos, tok in enumerate(doc):
            cands = by_first.get(tok)
            if not cands:
                continue
            for tid, seq in cands:
                slen = len(seq)
                if pos + slen <= L and tuple(doc[pos:pos + slen]) == seq:
                    lo = max(0, pos - window)
                    hi = min(L, pos + slen + window)
                    for j in range(lo, hi):
                        if pos <= j < pos + slen:
                            continue
                        cid = ctx_ids[j]
                        if cid >= 0:
                            acc[(tid, cid)] += 1

    if acc:
        for (r, c), v in acc.items():
            rows.append(r)
            cols.append(c)
            data.append(float(v))
    return sp.csr_matrix((data, (rows, cols)), shape=(n_terms, n_ctx), dtype=np.float32)


# --------------------------------------------------------------------------------------------- EMD & OT
_AEQ_CACHE: dict[tuple[int, int], sp.csr_matrix] = {}


def _get_transport_aeq(n: int, m: int) -> sp.csr_matrix:
    key = (n, m)
    cached = _AEQ_CACHE.get(key)
    if cached is not None:
        return cached
    rows_r = np.repeat(np.arange(n, dtype=np.int32), m)
    cols_r = np.arange(n * m, dtype=np.int32)
    rows_c = n + np.tile(np.arange(m, dtype=np.int32), n)
    cols_c = np.arange(n * m, dtype=np.int32)
    rows = np.concatenate([rows_r, rows_c])
    cols = np.concatenate([cols_r, cols_c])
    data = np.ones(rows.size, dtype=np.float64)
    A = sp.csr_matrix((data, (rows, cols)), shape=(n + m, n * m))
    if len(_AEQ_CACHE) < 128:
        _AEQ_CACHE[key] = A
    return A


def emd_highs(mu: np.ndarray, nu: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Exact optimal transport plan via scipy HiGHS LP solver (zero POT dependency).

    Guarantees pi >= 0, pi @ 1 = mu, pi.T @ 1 = nu (marginal error typically < 1e-12).
    """
    mu = np.asarray(mu, dtype=np.float64)
    nu = np.asarray(nu, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    n, m = C.shape
    assert mu.shape == (n,) and nu.shape == (m,)
    # Normalize slight floating drift in marginals
    mu = mu / mu.sum()
    nu = nu / nu.sum()
    A_eq = _get_transport_aeq(n, m)
    b_eq = np.concatenate([mu, nu])
    res = linprog(C.ravel(), A_eq=A_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
    if not res.success:
        raise RuntimeError(f"emd_highs failed (n={n}, m={m}): {res.message}")
    pi = res.x.reshape(n, m)
    pi[pi < 0.0] = 0.0
    return pi


def partial_emd_highs(mu: np.ndarray, nu: np.ndarray, C: np.ndarray, q: float = 0.25) -> float:
    """Exact partial OT transporting total mass q in (0, 1] from mu to nu via dummy sink node.

    Unmatched (1 - q) mass from source and target is discarded at zero cost, avoiding penalties
    when a polysemous cloud matches a monosemous sense anchor.
    """
    mu = np.asarray(mu, dtype=np.float64)
    nu = np.asarray(nu, dtype=np.float64)
    mu = mu / mu.sum()
    nu = nu / nu.sum()
    q = float(np.clip(q, 1e-6, 1.0))
    if q >= 1.0 - 1e-9:
        pi = emd_highs(mu, nu, C)
        return float(np.sum(pi * C))

    n, m = C.shape
    # Shift cost strictly negative offset so transported mass prefers real matches? No:
    # Enforce exact total mass q transported across real pairs by adding dummy row (mass 1-q) & dummy col (mass 1-q)
    # with dummy-to-dummy forbidden (big-M cost).
    max_c = float(np.max(C)) if C.size else 1.0
    big_m = max(10.0, 10.0 * max_c)
    C_aug = np.zeros((n + 1, m + 1), dtype=np.float64)
    C_aug[:n, :m] = C
    C_aug[n, m] = big_m
    mu_aug = np.append(mu, 1.0 - q)
    nu_aug = np.append(nu, 1.0 - q)
    pi_aug = emd_highs(mu_aug, nu_aug, C_aug)
    real_mass = float(pi_aug[:n, :m].sum())
    real_cost = float(np.sum(pi_aug[:n, :m] * C))
    return real_cost / max(real_mass, 1e-12)


def spherical_kmeans_modes(U: np.ndarray, k_modes: int = 3, max_iter: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic farthest-point spherical k-means into <= k_modes unit prototypes + mass weights."""
    n, d = U.shape
    Un = _l2_rows(np.asarray(U, dtype=np.float64))
    if n <= k_modes or n < 4:
        return Un, np.full(n, 1.0 / n, dtype=np.float64)

    # Farthest-point init starting from point furthest from mean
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

    # Keep non-empty clusters
    kept_c, kept_w = [], []
    for c in range(k):
        cnt = int((labels == c).sum())
        if cnt > 0:
            kept_c.append(centers[c])
            kept_w.append(cnt / n)
    return np.asarray(kept_c, dtype=np.float64), np.asarray(kept_w, dtype=np.float64)


def cloud_barycenter_cos(U: np.ndarray, V: np.ndarray) -> float:
    cu = _l2_rows(np.asarray(U, dtype=np.float64).mean(axis=0, keepdims=True))[0]
    cv = _l2_rows(np.asarray(V, dtype=np.float64).mean(axis=0, keepdims=True))[0]
    return float(np.dot(cu, cv))


def cloud_balanced_w2(U: np.ndarray, V: np.ndarray, mu: np.ndarray | None = None, nu: np.ndarray | None = None) -> float:
    """Balanced W2 distance sqrt(EMD(mu, nu, ||u-v||^2)) on unit-norm clouds."""
    Un = _l2_rows(np.asarray(U, dtype=np.float64))
    Vn = _l2_rows(np.asarray(V, dtype=np.float64))
    if mu is None:
        mu = np.full(Un.shape[0], 1.0 / Un.shape[0], dtype=np.float64)
    if nu is None:
        nu = np.full(Vn.shape[0], 1.0 / Vn.shape[0], dtype=np.float64)
    C = np.maximum(0.0, 2.0 - 2.0 * (Un @ Vn.T))
    pi = emd_highs(mu, nu, C)
    return float(math.sqrt(max(0.0, float(np.sum(pi * C)))))


def cloud_wot_asymmetric_subcloud(U: np.ndarray, V: np.ndarray, k_modes: int = 3) -> float:
    """Symmetricized best-mode sub-cloud similarity in [-1, 1] using <= k_modes sense prototypes.

    Matches the closest sense mode of a polysemous cloud against a monosemous sense anchor
    without penalizing mass sitting in unrelated senses:
        sim(U, V) = max( max_{u in U_modes} max_{v in V_modes} <u, v>, ... )
    Implemented via mode clustering (avoiding single-outlier noise) and exact max-mode cosine.
    """
    Um, _ = spherical_kmeans_modes(U, k_modes=k_modes)
    Vm, _ = spherical_kmeans_modes(V, k_modes=k_modes)
    sims = Um @ Vm.T
    return float(np.max(sims))


def cloud_wot_partial_sim(U: np.ndarray, V: np.ndarray, q: float = 0.25) -> float:
    """Partial/fractional OT similarity (1 - 0.5 * W2_partial^2) transporting mass q between clouds."""
    Un = _l2_rows(np.asarray(U, dtype=np.float64))
    Vn = _l2_rows(np.asarray(V, dtype=np.float64))
    mu = np.full(Un.shape[0], 1.0 / Un.shape[0], dtype=np.float64)
    nu = np.full(Vn.shape[0], 1.0 / Vn.shape[0], dtype=np.float64)
    C = np.maximum(0.0, 2.0 - 2.0 * (Un @ Vn.T))
    cost = partial_emd_highs(mu, nu, C, q=q)
    return float(1.0 - 0.5 * cost)


# --------------------------------------------------------------------------------------------- wIGW_bar (ported)
def center_weighted(Z: np.ndarray, w: np.ndarray) -> np.ndarray:
    return Z - (w @ Z)[None, :]


def wigw_bar_loss_and_grad(
    pi: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    mu: np.ndarray,
    Gx: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    if Gx is None:
        Gx = X @ X.T
    M = (pi @ Y) / mu[:, None]
    Gm = M @ M.T
    E = Gm - Gx
    w = np.outer(mu, mu)
    loss = float(np.sum(w * (E * E)))
    grad = 4.0 * ((E @ (mu[:, None] * M)) @ Y.T)
    return loss, grad


def wigw_bar_loss_only(pi: np.ndarray, Gx: np.ndarray, Y: np.ndarray, mu: np.ndarray) -> float:
    M = (pi @ Y) / mu[:, None]
    E = (M @ M.T) - Gx
    return float(np.sum(np.outer(mu, mu) * (E * E)))


def igw_loss(X: np.ndarray, Y: np.ndarray, pi: np.ndarray) -> float:
    mu = pi.sum(axis=1)
    nu = pi.sum(axis=0)
    Gx = X @ X.T
    Gy = Y @ Y.T
    t1 = float(np.sum(np.outer(mu, mu) * (Gx * Gx)))
    t2 = float(np.sum(np.outer(nu, nu) * (Gy * Gy)))
    t3 = -2.0 * float(np.sum((Gx @ pi) * (pi @ Gy)))
    return max(0.0, t1 + t2 + t3)


def gram_corr(X: np.ndarray, M: np.ndarray) -> float:
    Gx = X @ X.T
    Gm = M @ M.T
    iu = np.triu_indices(X.shape[0], k=1)
    vx = Gx[iu]
    vm = Gm[iu]
    if np.std(vm) < 1e-12 or np.std(vx) < 1e-12:
        return 0.0
    return float(pearsonr(vx, vm).statistic)


def random_coupling(mu: np.ndarray, nu: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    C = rng.normal(size=(len(mu), len(nu)))
    return emd_highs(mu, nu, C)


def _line_search_fw(
    pi: np.ndarray,
    pi_lmo: np.ndarray,
    Gx: np.ndarray,
    Y: np.ndarray,
    mu: np.ndarray,
) -> tuple[float, float]:
    d = pi_lmo - pi
    res = minimize_scalar(
        lambda a: wigw_bar_loss_only(pi + a * d, Gx, Y, mu),
        bounds=(0.0, 1.0),
        method="bounded",
        options={"xatol": 1e-7},
    )
    a_best = float(res.x)
    f_best = float(res.fun)
    f0 = wigw_bar_loss_only(pi, Gx, Y, mu)
    f1 = wigw_bar_loss_only(pi_lmo, Gx, Y, mu)
    if f0 <= f_best and f0 <= f1:
        return 0.0, f0
    if f1 <= f_best:
        return 1.0, f1
    return a_best, f_best


def _fw_from_init(
    pi0: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    mu: np.ndarray,
    nu: np.ndarray,
    Gx: np.ndarray,
    max_iter: int = 80,
    tol: float = 1e-8,
) -> tuple[np.ndarray, float, list[float]]:
    pi = pi0.copy()
    history: list[float] = []
    cur_loss = float("inf")
    for _ in range(max_iter):
        cur_loss, grad = wigw_bar_loss_and_grad(pi, X, Y, mu, Gx)
        history.append(cur_loss)
        if cur_loss < tol:
            break
        pi_lmo = emd_highs(mu, nu, grad)
        gap = float(np.sum(grad * (pi - pi_lmo)))
        if gap < tol:
            break
        alpha, new_loss = _line_search_fw(pi, pi_lmo, Gx, Y, mu)
        if alpha <= 0.0 or (cur_loss - new_loss) < 1e-12:
            cur_loss = new_loss
            break
        pi = (1.0 - alpha) * pi + alpha * pi_lmo
        cur_loss = new_loss
    history.append(cur_loss)
    return pi, cur_loss, history


def solve_wigw_bar(
    X: np.ndarray,
    Y: np.ndarray,
    mu: np.ndarray,
    nu: np.ndarray,
    max_iter: int = 80,
    tol: float = 1e-8,
) -> tuple[np.ndarray, float, list[float]]:
    """Unpaired wIGW_bar solver: weighted SVD sign-flip initialization + Frank-Wolfe via emd_highs."""
    Gx = X @ X.T
    Xw = np.sqrt(mu)[:, None] * X
    Yw = np.sqrt(nu)[:, None] * Y
    _, _, Vt_x = np.linalg.svd(Xw, full_matrices=False)
    _, _, Vt_y = np.linalg.svd(Yw, full_matrices=False)
    r = min(3, X.shape[1], Y.shape[1], Vt_x.shape[0], Vt_y.shape[0])
    Px = X @ Vt_x[:r].T
    Py = Y @ Vt_y[:r].T

    best_pi = None
    best_loss = float("inf")
    best_hist: list[float] = []
    for signs in itertools.product((-1.0, 1.0), repeat=r):
        s = np.array(signs, dtype=np.float64)
        Px_s = Px * s[None, :]
        cost = np.sum((Px_s[:, None, :] - Py[None, :, :]) ** 2, axis=-1)
        pi0 = emd_highs(mu, nu, cost)
        pi_c, loss_c, hist_c = _fw_from_init(pi0, X, Y, mu, nu, Gx, max_iter=15, tol=tol)
        if loss_c < best_loss:
            best_loss = loss_c
            best_pi = pi_c
            best_hist = hist_c
    assert best_pi is not None
    if best_loss >= tol:
        pi_f, loss_f, hist_f = _fw_from_init(best_pi, X, Y, mu, nu, Gx, max_iter=max_iter, tol=tol)
        return pi_f, loss_f, best_hist[:-1] + hist_f
    return best_pi, best_loss, best_hist


def solve_barycentric_wot_ab(
    X: np.ndarray,
    Y: np.ndarray,
    mu: np.ndarray,
    nu: np.ndarray,
    pi_init: np.ndarray,
    ridge: float = 1e-3,
    outer_iters: int = 8,
    inner_iters: int = 15,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    pi = pi_init.copy()
    d_x = X.shape[1]
    XtDX = X.T @ (mu[:, None] * X)
    inv_term = np.linalg.inv(XtDX + ridge * np.eye(d_x))
    losses: list[float] = []
    for _ in range(outer_iters):
        M = (pi @ Y) / mu[:, None]
        A = (M.T @ (mu[:, None] * X)) @ inv_term
        AX = X @ A.T
        for _ in range(inner_iters):
            M = (pi @ Y) / mu[:, None]
            R = M - AX
            grad = 2.0 * (R @ Y.T)
            pi_lmo = emd_highs(mu, nu, grad)
            dM = ((pi_lmo - pi) @ Y) / mu[:, None]
            denom = float(np.sum(mu[:, None] * (dM * dM)))
            if denom < 1e-18:
                break
            numer = -float(np.sum(mu[:, None] * (R * dM)))
            alpha = float(np.clip(numer / denom, 0.0, 1.0))
            if alpha <= 0.0:
                break
            pi = (1.0 - alpha) * pi + alpha * pi_lmo
        M = (pi @ Y) / mu[:, None]
        R = M - AX
        j_val = float(np.sum(mu[:, None] * (R * R)) + ridge * np.sum(A * A))
        losses.append(j_val)
    return pi, A, losses


def coverage_metrics(pi: np.ndarray) -> dict[str, float]:
    col = np.asarray(pi.sum(axis=0), dtype=np.float64)
    col = col / max(col.sum(), 1e-18)
    nz = col > 1e-9
    h = -float(np.sum(col[nz] * np.log(col[nz])))
    norm_ent = h / math.log(len(col)) if len(col) > 1 else 1.0
    return {"norm_entropy": norm_ent, "target_util": float(nz.mean())}


# --------------------------------------------------------------------------------------------- Step 1: PPMI
def build_ppmi_views(build_id: int = BUILD_ID, window: int = 10, max_ctx: int = 30_000) -> dict[str, Any]:
    import psycopg
    from transformers import AutoTokenizer

    t0 = time.time()
    def log(msg: str) -> None:
        print(f"[ppmi {time.time() - t0:6.1f}s] {msg}", flush=True)

    log(f"Connecting to Postgres and loading build_id={build_id} ...")
    with psycopg.connect(config.DSN) as con:
        with con.cursor() as cur:
            cur.execute("SELECT ent_id, surface, n, df FROM sect_entity WHERE build_id=%s ORDER BY ent_id", (build_id,))
            ent_rows = cur.fetchall()
            cur.execute("SELECT ord, doc_id, text FROM sect_node WHERE build_id=%s ORDER BY ord", (build_id,))
            node_rows = cur.fetchall()
            cur.execute("SELECT ord, ent_id, cnt FROM sect_mention WHERE build_id=%s", (build_id,))
            mention_rows = cur.fetchall()

    n_docs = len(node_rows)
    ent_id_to_idx = {r[0]: i for i, r in enumerate(ent_rows)}
    surfaces = [r[1] for r in ent_rows]
    ent_df_db = [int(r[3]) for r in ent_rows]
    surf_to_idx_exact: dict[str, int] = {}
    surf_to_idx_lower: dict[str, int] = {}
    for i, s in enumerate(surfaces):
        surf_to_idx_exact.setdefault(s, i)
        surf_to_idx_lower.setdefault(s.lower(), i)

    # Map eval terms to existing entities or add virtual rows
    eval_to_idx: dict[str, int] = {}
    virtual_terms: list[str] = []
    for t in EVAL_TERMS:
        if t in surf_to_idx_exact:
            eval_to_idx[t] = surf_to_idx_exact[t]
        elif t not in _CASE_SENSITIVE_TERMS and t.lower() in surf_to_idx_lower:
            eval_to_idx[t] = surf_to_idx_lower[t.lower()]
        else:
            idx = len(surfaces) + len(virtual_terms)
            virtual_terms.append(t)
            eval_to_idx[t] = idx

    all_surfaces = surfaces + virtual_terms
    n_ent = len(all_surfaces)
    n_eval = len(EVAL_TERMS)
    eval_indices = np.array([eval_to_idx[t] for t in EVAL_TERMS], dtype=np.int32)
    log(f"Loaded {n_docs} sections, {len(ent_rows)} DB entities + {len(virtual_terms)} virtual eval terms = {n_ent}; mentions={len(mention_rows)}")

    # Group DB mentions per section ord
    ord_to_pos = {r[0]: i for i, r in enumerate(node_rows)}
    doc_ents: list[list[int]] = [[] for _ in range(n_docs)]
    m_rows, m_cols, m_data = [], [], []
    for ord_v, ent_id, cnt in mention_rows:
        p = ord_to_pos.get(ord_v)
        ei = ent_id_to_idx.get(ent_id)
        if p is not None and ei is not None:
            doc_ents[p].append(ei)
            m_rows.append(p)
            m_cols.append(ei)
            m_data.append(float(cnt))

    # Build literal token sequences for every entity once
    ent_tok_seqs: list[tuple[str, ...]] = [tuple(_norm_tok(m.group(0)) for m in _TOKEN.finditer(s)) for s in all_surfaces]
    # Also lowercase-normalized fallback sequences for matching DB mentions
    ent_tok_lower: list[tuple[str, ...]] = [tuple(t.lower() for t in seq) for seq in ent_tok_seqs]

    # Pass 1: tokenize sections + build literal context vocabulary (top max_ctx with 5 <= df <= 0.5 * n_docs)
    # Single-pass combined regex & cached token normalization (~15x faster than 75 separate regex scans).
    log("Pass 1: literal-token DF census across all sections ...")
    tok_df: collections.Counter[str] = collections.Counter()
    norm_cache: dict[str, str] = {}
    eval_combo_re, eval_by_lower = _compile_combined_pattern(EVAL_TERMS)
    eval_section_mask = np.zeros(n_docs, dtype=bool)
    term_doc_lists: list[list[int]] = [[] for _ in EVAL_TERMS]
    term_name_to_pos = {t: i for i, t in enumerate(EVAL_TERMS)}
    virtual_set = set(virtual_terms)
    virtual_hits: list[list[int]] = [[] for _ in range(n_docs)]
    t_p1 = time.time()

    for di, (_, _, text) in enumerate(node_rows):
        raw_set = set(_TOKEN.findall(text))
        norm_set: set[str] = set()
        for rt in raw_set:
            nt = norm_cache.get(rt)
            if nt is None:
                nt = _norm_tok(rt)
                norm_cache[rt] = nt
            norm_set.add(nt)
        tok_df.update(norm_set)

        matched_terms: set[int] = set()
        for m in eval_combo_re.finditer(text):
            raw = m.group(0)
            for t in eval_by_lower[raw.lower()]:
                if t in _CASE_SENSITIVE_TERMS and raw != t:
                    continue
                t_pos = term_name_to_pos[t]
                if t_pos in matched_terms:
                    continue
                matched_terms.add(t_pos)
                eval_section_mask[di] = True
                term_doc_lists[t_pos].append(di)
                if t in virtual_set:
                    ei = eval_to_idx[t]
                    virtual_hits[di].append(ei)
                    m_rows.append(di)
                    m_cols.append(ei)
                    m_data.append(1.0)
        if (di + 1) % 10000 == 0 or (di + 1) == n_docs:
            dt = time.time() - t_p1
            eta = dt * (n_docs - (di + 1)) / max(di + 1, 1)
            log(f"  DF census {di + 1}/{n_docs} ({dt:.1f}s, eta={eta:.1f}s)")

    hi_df = int(0.5 * n_docs)
    eligible = [(tok, df) for tok, df in tok_df.items() if 5 <= df <= hi_df and len(tok) >= 2]
    eligible.sort(key=lambda x: (-x[1], x[0]))
    eligible = eligible[:max_ctx]
    ctx_vocab = {tok: i for i, (tok, _) in enumerate(eligible)}
    raw_to_cid: dict[str, int] = {rt: ctx_vocab[nt] for rt, nt in norm_cache.items() if nt in ctx_vocab}
    n_ctx = len(ctx_vocab)
    log(f"Literal context vocab: {n_ctx} tokens (from {len(tok_df)} unique, raw_map={len(raw_to_cid)}); sections with >=1 eval term: {int(eval_section_mask.sum())}")

    # First-order entity-entity section co-occurrence PPMI (syntagmatic baseline)
    M_bin = sp.csr_matrix((np.ones(len(m_rows), dtype=np.float32), (m_rows, m_cols)), shape=(n_docs, n_ent), dtype=np.float32)
    M_bin.sum_duplicates()
    M_bin.data[:] = 1.0
    # Compute eval-vs-all 1st-order co-occurrence matrix
    C1_eval_all = (M_bin[:, eval_indices].T @ M_bin).tocsr()
    # Zero self-co-occurrence
    for r_i, e_i in enumerate(eval_indices):
        C1_eval_all[r_i, e_i] = 0.0
    C1_eval_all.eliminate_zeros()
    # Proper marginal using full M_bin df
    col_df = np.asarray(M_bin.sum(axis=0)).ravel().astype(np.float64)
    row_df = col_df[eval_indices]
    coo1 = C1_eval_all.tocoo()
    denom1 = (row_df[coo1.row] / n_docs) * (col_df[coo1.col] / n_docs)
    pij1 = coo1.data.astype(np.float64) / n_docs
    valid1 = (coo1.data > 0) & (denom1 > 0)
    v1 = np.zeros_like(pij1)
    v1[valid1] = np.log(pij1[valid1] / denom1[valid1])
    pos1 = v1 > 0
    P1_eval_all = _l2_csr(sp.csr_matrix((v1[pos1].astype(np.float32), (coo1.row[pos1], coo1.col[pos1])), shape=(n_eval, n_ent)))
    P1_eval_eval = P1_eval_all[:, eval_indices].toarray()
    log(f"1st-order entity PPMI done: eval_all nnz={P1_eval_all.nnz}")

    # Pass 2: Literal-token sliding-window (±window) counts across ALL 81,473 sections for ALL 39,265 entities
    log(f"Pass 2: Literal-token window (±{window}) counts for {n_ent} entities ...")
    parts: list[sp.csr_matrix] = []
    batch_acc: dict[int, int] = collections.defaultdict(int)
    t_p2 = time.time()

    for di, (_, _, text) in enumerate(node_rows):
        toks = _TOKEN.findall(text)
        L = len(toks)
        if L == 0:
            continue
        toks_l = [t.lower() for t in toks]
        cids = [raw_to_cid.get(t, -1) for t in toks]
        pos_map: dict[str, list[int]] = collections.defaultdict(list)
        for p, tl in enumerate(toks_l):
            pos_map[tl].append(p)

        seen_e_spans: set[int] = set()
        # DB entities known present in this section
        for ei in doc_ents[di]:
            seq_l = ent_tok_lower[ei]
            if not seq_l:
                continue
            hits = pos_map.get(seq_l[0])
            if not hits:
                continue
            slen = len(seq_l)
            row_off = ei * n_ctx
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
            seen_e_spans.add(ei)

        # Eval terms (virtual or DB misses)
        if virtual_hits[di]:
            for ei in virtual_hits[di]:
                if ei in seen_e_spans:
                    continue
                seq_l = ent_tok_lower[ei]
                if not seq_l:
                    continue
                hits = pos_map.get(seq_l[0])
                if not hits:
                    continue
                slen = len(seq_l)
                row_off = ei * n_ctx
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

    lit_counts = sum(parts[1:], parts[0]).tocsr() if parts else sp.csr_matrix((n_ent, n_ctx), dtype=np.float32)
    lit_counts.sum_duplicates()
    log(f"Literal count matrix: shape={lit_counts.shape}, nnz={lit_counts.nnz}")

    # Compute raw & smoothed (alpha=0.75) PPMI over ALL entities
    ppmi_lit_raw = compute_ppmi_csr(lit_counts, alpha=1.0)
    ppmi_lit_s075 = compute_ppmi_csr(lit_counts, alpha=0.75)
    log(f"PPMI computed: raw nnz={ppmi_lit_raw.nnz}, s075 nnz={ppmi_lit_s075.nnz}")

    # Eval x Eval exact 2nd-order cosine matrices
    E_raw = ppmi_lit_raw[eval_indices]
    E_s075 = ppmi_lit_s075[eval_indices]
    sim_lit_raw = (E_raw @ E_raw.T).toarray().astype(np.float32)
    sim_lit_s075 = (E_s075 @ E_s075.T).toarray().astype(np.float32)

    # Global top-15 neighbors among ALL 39,265 entities for qualitative inspection
    S_global = (E_s075 @ ppmi_lit_s075.T).toarray()
    top_k = 15
    top_nbr_idx = np.zeros((n_eval, top_k), dtype=np.int32)
    top_nbr_sim = np.zeros((n_eval, top_k), dtype=np.float32)
    for r_i in range(n_eval):
        S_global[r_i, eval_indices[r_i]] = -1.0
        idx = np.argpartition(-S_global[r_i], top_k)[:top_k]
        idx = idx[np.argsort(-S_global[r_i, idx])]
        top_nbr_idx[r_i] = idx
        top_nbr_sim[r_i] = S_global[r_i, idx]
    del S_global

    # SVD-128 on smoothed PPMI over active entities (for cross-space wIGW_bar)
    log("Computing TruncatedSVD(128) on smoothed PPMI ...")
    svd = TruncatedSVD(n_components=128, random_state=42)
    Z_all = svd.fit_transform(ppmi_lit_s075).astype(np.float32)
    Z_all = _l2_rows(Z_all)
    svd_eval_128 = Z_all[eval_indices]
    sim_svd_128 = (svd_eval_128 @ svd_eval_128.T).astype(np.float32)
    log(f"SVD-128 done (explained_var={float(svd.explained_variance_ratio_.sum()):.3f})")

    # Pass 3: BPE-token window (±window) PPMI on stratified eval sections (up to 400 sections per eval term)
    log("Pass 3: BPE-token window (±10) PPMI using ModernBERT-base tokenizer (<=400 sections/term) ...")
    tok_mb = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    rng_bpe = np.random.default_rng(42)
    bpe_doc_set: set[int] = set()
    for t_pos, dlist in enumerate(term_doc_lists):
        if len(dlist) <= 400:
            bpe_doc_set.update(dlist)
        else:
            pick = rng_bpe.choice(dlist, size=400, replace=False)
            bpe_doc_set.update(int(x) for x in pick)
    eval_doc_ids = np.array(sorted(bpe_doc_set), dtype=np.int32)
    log(f"  BPE subset: {len(eval_doc_ids)} unique sections (stratified <=400/term)")

    bpe_acc: dict[int, int] = collections.defaultdict(int)
    bpe_vocab_size = int(len(tok_mb))
    t_bpe = time.time()
    batch_size = 512
    for start in range(0, len(eval_doc_ids), batch_size):
        chunk_idx = eval_doc_ids[start:start + batch_size]
        texts = [node_rows[int(di)][2][:24000] for di in chunk_idx]
        enc = tok_mb(
            texts,
            add_special_tokens=False,
            truncation=True,
            max_length=2048,
            return_offsets_mapping=True,
        )
        for local_i, di in enumerate(chunk_idx):
            ids = enc["input_ids"][local_i]
            offs = enc["offset_mapping"][local_i]
            txt = texts[local_i]
            if not ids:
                continue
            L = len(ids)
            for m in eval_combo_re.finditer(txt):
                raw = m.group(0)
                matched = [t for t in eval_by_lower[raw.lower()] if not (t in _CASE_SENSITIVE_TERMS and raw != t)]
                if not matched:
                    continue
                cs, ce = m.start(), m.end()
                t_start, t_end = -1, -1
                for j, (os_, oe_) in enumerate(offs):
                    if oe_ <= cs:
                        continue
                    if os_ >= ce:
                        break
                    if t_start == -1:
                        t_start = j
                    t_end = j + 1
                if t_start < 0:
                    continue
                lo = 0 if t_start < window else t_start - window
                hi = L if t_end + window > L else t_end + window
                for t_str in matched:
                    row_off = term_name_to_pos[t_str] * bpe_vocab_size
                    for j in range(lo, hi):
                        if t_start <= j < t_end:
                            continue
                        bpe_acc[row_off + ids[j]] += 1
        if (start + batch_size) % 2048 == 0 or start + batch_size >= len(eval_doc_ids):
            log(f"  BPE {min(start + batch_size, len(eval_doc_ids))}/{len(eval_doc_ids)} ({time.time() - t_bpe:.1f}s)")

    if bpe_acc:
        keys = np.fromiter(bpe_acc.keys(), dtype=np.int64, count=len(bpe_acc))
        vv = np.fromiter(bpe_acc.values(), dtype=np.float32, count=len(bpe_acc))
        rr = (keys // bpe_vocab_size).astype(np.int32)
        cc = (keys % bpe_vocab_size).astype(np.int32)
        bpe_counts = sp.csr_matrix((vv, (rr, cc)), shape=(n_eval, bpe_vocab_size), dtype=np.float32)
    else:
        bpe_counts = sp.csr_matrix((n_eval, bpe_vocab_size), dtype=np.float32)
    ppmi_bpe_s075 = compute_ppmi_csr(bpe_counts, alpha=0.75)
    sim_bpe_s075 = (ppmi_bpe_s075 @ ppmi_bpe_s075.T).toarray().astype(np.float32)
    log(f"BPE PPMI done: nnz={ppmi_bpe_s075.nnz}")

    # Occurrence counts for eval terms
    eval_row_nnz = np.diff(lit_counts[eval_indices].indptr).astype(np.int32)
    eval_doc_df = np.asarray(M_bin[:, eval_indices].sum(axis=0)).ravel().astype(np.int32)

    CACHE_PPMI.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE_PPMI,
        eval_terms=np.array(EVAL_TERMS, dtype=object),
        all_surfaces=np.array(all_surfaces, dtype=object),
        eval_indices=eval_indices,
        eval_doc_df=eval_doc_df,
        eval_row_nnz=eval_row_nnz,
        sim_first_order=P1_eval_eval.astype(np.float32),
        sim_lit_raw=sim_lit_raw,
        sim_lit_s075=sim_lit_s075,
        sim_bpe_s075=sim_bpe_s075,
        sim_svd_128=sim_svd_128,
        svd_eval_128=svd_eval_128,
        top_nbr_idx=top_nbr_idx,
        top_nbr_sim=top_nbr_sim,
    )
    log(f"Saved {CACHE_PPMI} ({CACHE_PPMI.stat().st_size / 1e6:.2f} MB)")

    # Print quick sanity check for key terms
    for probe in ("LoRA", "SGD", "kernel", "LayerNorm", "PPO"):
        if probe in EVAL_TERMS:
            ti = EVAL_TERMS.index(probe)
            nbrs = [(all_surfaces[int(top_nbr_idx[ti, k])], round(float(top_nbr_sim[ti, k]), 3)) for k in range(5)]
            print(f"  top-5 2nd-order PPMI ({probe}, df={int(eval_doc_df[ti])}): {nbrs}", flush=True)

    return {"n_docs": n_docs, "n_ent": n_ent, "n_eval": n_eval, "elapsed_s": round(time.time() - t0, 2)}


# --------------------------------------------------------------------------------------------- Step 2: ModernBERT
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


def _gpu_lease_acquire(job: str, eta_s: int = 180) -> str | None:
    job_id = f"term-clouds-{int(time.time())}"
    cmd = [
        sys.executable, SCHEDULER, "acquire",
        "--resource", "rtx5000", "--repo", "rl_v2",
        "--priority", "burst", "--job", job,
        "--eta", str(eta_s), "--job-id", job_id,
        "--note", "graph repo: diag_term_clouds.py",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"GPU lease denied (rc={res.returncode}): {res.stdout} {res.stderr}")
    return job_id


def _gpu_lease_release(job_id: str | None, note: str = "done") -> None:
    if not job_id:
        return
    cmd = [sys.executable, SCHEDULER, "release", "--job-id", job_id, "--note", note]
    subprocess.run(cmd, capture_output=True, text=True)


def extract_modernbert_clouds(
    build_id: int = BUILD_ID,
    k_per_term: int = 48,
    k_bare: int = 32,
    half_window_chars: int = 256,
    batch_size: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    import psycopg
    import torch
    from transformers import AutoModel, AutoTokenizer

    t0 = time.time()
    rng = np.random.default_rng(seed)

    def log(msg: str) -> None:
        print(f"[embed {time.time() - t0:6.1f}s] {msg}", flush=True)

    log("Loading sections from Postgres ...")
    with psycopg.connect(config.DSN) as con:
        with con.cursor() as cur:
            cur.execute("SELECT ord, doc_id, text FROM sect_node WHERE build_id=%s ORDER BY ord", (build_id,))
            rows = cur.fetchall()

    # Shuffle section order deterministically so first match per doc_id is stratified across documents
    order = rng.permutation(len(rows))
    log(f"Sampling up to {k_per_term} distinct-doc occurrences for {len(EVAL_TERMS)} terms (combined regex) ...")

    term_name_to_pos = {t: i for i, t in enumerate(EVAL_TERMS)}
    eval_combo_re, eval_by_lower = _compile_combined_pattern(EVAL_TERMS)
    term_docs_seen: list[set[str]] = [set() for _ in EVAL_TERMS]
    term_samples: list[list[tuple[str, int, int]]] = [[] for _ in EVAL_TERMS]  # (passage, cs, ce)
    remaining_terms = set(range(len(EVAL_TERMS)))

    # Bare "kernel" modifier-controlled probe
    bare_phrase_list: list[str] = []
    bare_sense_map: dict[str, str] = {}
    for sense, phrases in BARE_KERNEL_PROBES.items():
        for ph in phrases:
            bare_phrase_list.append(ph)
            bare_sense_map[ph] = sense
    bare_combo_re, bare_by_lower = _compile_combined_pattern(bare_phrase_list)
    bare_samples: dict[str, list[tuple[str, int, int, str]]] = {ph: [] for ph in bare_phrase_list}
    bare_docs_seen: dict[str, set[str]] = {ph: set() for ph in bare_phrase_list}
    bare_remaining = set(bare_phrase_list)
    kernel_word_re = re.compile(r"(?<![A-Za-z0-9_])kernel(?![A-Za-z0-9_])", re.IGNORECASE)

    for di in order:
        if not remaining_terms and not bare_remaining:
            break
        _, doc_id, text = rows[int(di)]
        tlen = len(text)
        if tlen < 20:
            continue

        if remaining_terms:
            hit_now: set[int] = set()
            for m in eval_combo_re.finditer(text):
                raw = m.group(0)
                for t in eval_by_lower[raw.lower()]:
                    if t in _CASE_SENSITIVE_TERMS and raw != t:
                        continue
                    ti = term_name_to_pos[t]
                    if ti not in remaining_terms or ti in hit_now or doc_id in term_docs_seen[ti]:
                        continue
                    s, e = m.start(), m.end()
                    lo = max(0, s - half_window_chars)
                    hi = min(tlen, e + half_window_chars)
                    term_samples[ti].append((text[lo:hi], s - lo, e - lo))
                    term_docs_seen[ti].add(doc_id)
                    hit_now.add(ti)
                    if len(term_samples[ti]) >= k_per_term:
                        remaining_terms.discard(ti)

        if bare_remaining:
            bhit_now: set[str] = set()
            for m in bare_combo_re.finditer(text):
                raw = m.group(0)
                for ph in bare_by_lower[raw.lower()]:
                    if ph in _CASE_SENSITIVE_TERMS and raw != ph:
                        continue
                    if ph not in bare_remaining or ph in bhit_now or doc_id in bare_docs_seen[ph]:
                        continue
                    km = kernel_word_re.search(raw)
                    if not km:
                        continue
                    ks = m.start() + km.start()
                    ke = m.start() + km.end()
                    lo = max(0, ks - half_window_chars)
                    hi = min(tlen, ke + half_window_chars)
                    bare_samples[ph].append((text[lo:hi], ks - lo, ke - lo, bare_sense_map[ph]))
                    bare_docs_seen[ph].add(doc_id)
                    bhit_now.add(ph)
                    if len(bare_samples[ph]) >= k_bare:
                        bare_remaining.discard(ph)

    # Flatten jobs: (kind, group_id, passage, cs, ce, extra_label)
    jobs: list[tuple[int, int, str, int, int, str]] = []
    for ti, slist in enumerate(term_samples):
        for p, cs, ce in slist:
            jobs.append((0, ti, p, cs, ce, ""))
    for bi, ph in enumerate(bare_phrase_list):
        for p, cs, ce, sense in bare_samples[ph]:
            jobs.append((1, bi, p, cs, ce, sense))

    counts = [len(s) for s in term_samples]
    bare_counts = {ph: len(bare_samples[ph]) for ph in bare_phrase_list}
    log(f"Sampled {len(jobs)} total passages (eval min={min(counts)}, med={int(np.median(counts))}, max={max(counts)}; bare={bare_counts})")

    lease_id = _gpu_lease_acquire("ModernBERT term-cloud extraction", eta_s=180)
    log(f"Acquired GPU lease: {lease_id}")
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
        mdl = AutoModel.from_pretrained(MODEL_ID, local_files_only=True)
        mdl.eval().to(device)
        d = int(mdl.config.hidden_size)
        log(f"Loaded {MODEL_ID} on {device} (hidden={d}, layers={mdl.config.num_hidden_layers})")

        n_jobs = len(jobs)
        out_mean_last = np.zeros((n_jobs, d), dtype=np.float32)
        out_mean_top4 = np.zeros((n_jobs, d), dtype=np.float32)
        out_endp_top4 = np.zeros((n_jobs, 2 * d), dtype=np.float32)
        out_suff_top4 = np.zeros((n_jobs, d), dtype=np.float32)
        out_cls_top4 = np.zeros((n_jobs, d), dtype=np.float32)
        out_valid = np.zeros(n_jobs, dtype=bool)
        out_subwords = np.zeros(n_jobs, dtype=np.int16)

        with torch.inference_mode():
            for st in range(0, n_jobs, batch_size):
                ed = min(st + batch_size, n_jobs)
                batch = jobs[st:ed]
                texts = [b[2] for b in batch]
                enc = tok(
                    texts,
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
                h_last = outputs.hidden_states[-1].float().cpu().numpy()
                h_top4 = torch.stack(outputs.hidden_states[-4:], dim=0).mean(dim=0).float().cpu().numpy()

                for li in range(ed - st):
                    gi = st + li
                    cs, ce = batch[li][3], batch[li][4]
                    span = align_char_span_to_tokens(offsets[li], cs, ce)
                    if span is None:
                        continue
                    ts, te = span
                    out_valid[gi] = True
                    out_subwords[gi] = te - ts
                    out_mean_last[gi] = h_last[li, ts:te].mean(axis=0)
                    out_mean_top4[gi] = h_top4[li, ts:te].mean(axis=0)
                    out_endp_top4[gi] = np.concatenate([h_top4[li, ts], h_top4[li, te - 1]])
                    out_suff_top4[gi] = h_top4[li, te - 1]
                    out_cls_top4[gi] = h_top4[li, 0]

                if (ed % (batch_size * 10) == 0) or ed == n_jobs:
                    log(f"  encoded {ed}/{n_jobs} (valid={int(out_valid[:ed].sum())})")

        del mdl
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        _gpu_lease_release(lease_id, note="ModernBERT extraction complete")
        log(f"Released GPU lease: {lease_id}")

    # L2-normalize all valid vectors
    out_mean_last = _l2_rows(out_mean_last)
    out_mean_top4 = _l2_rows(out_mean_top4)
    out_endp_top4 = _l2_rows(out_endp_top4)
    out_suff_top4 = _l2_rows(out_suff_top4)
    out_cls_top4 = _l2_rows(out_cls_top4)

    kind_arr = np.array([j[0] for j in jobs], dtype=np.int8)
    group_arr = np.array([j[1] for j in jobs], dtype=np.int32)
    sense_arr = np.array([j[5] for j in jobs], dtype=object)

    CACHE_MBERT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE_MBERT,
        eval_terms=np.array(EVAL_TERMS, dtype=object),
        bare_phrases=np.array(bare_phrase_list, dtype=object),
        kind=kind_arr,
        group=group_arr,
        sense=sense_arr,
        valid=out_valid,
        subwords=out_subwords,
        span_mean_last=out_mean_last,
        span_mean_top4=out_mean_top4,
        span_endpoints_top4=out_endp_top4,
        suffix_only_top4=out_suff_top4,
        cls_only_top4=out_cls_top4,
    )
    log(f"Saved {CACHE_MBERT} ({CACHE_MBERT.stat().st_size / 1e6:.2f} MB), total valid={int(out_valid.sum())}/{len(jobs)}")
    return {"n_jobs": len(jobs), "n_valid": int(out_valid.sum()), "elapsed_s": round(time.time() - t0, 2), "bare_counts": bare_counts}


# --------------------------------------------------------------------------------------------- Step 3: Eval
def _retrieval_metrics(sim: np.ndarray, term_to_idx: dict[str, int], groups: dict[str, list[str]]) -> dict[str, float]:
    """Compute MRR, Recall@5, Recall@10 over leave-one-out query->mate retrieval inside groups."""
    mrrs, r5s, r10s = [], [], []
    n_q = 0
    for _, members in groups.items():
        idxs = [term_to_idx[m] for m in members if m in term_to_idx]
        if len(idxs) < 2:
            continue
        for q in idxs:
            targets = {x for x in idxs if x != q}
            row = sim[q].copy()
            row[q] = -1e9
            order = np.argsort(-row)
            ranks = [int(np.where(order == t)[0][0]) + 1 for t in targets]
            best_rank = min(ranks)
            mrrs.append(1.0 / best_rank)
            r5s.append(sum(1 for r in ranks if r <= 5) / len(targets))
            r10s.append(sum(1 for r in ranks if r <= 10) / len(targets))
            n_q += 1
    return {
        "n_queries": n_q,
        "MRR": round(float(np.mean(mrrs)), 4) if mrrs else 0.0,
        "R@5": round(float(np.mean(r5s)), 4) if r5s else 0.0,
        "R@10": round(float(np.mean(r10s)), 4) if r10s else 0.0,
    }


def _sense_anchor_metrics(sim: np.ndarray, term_to_idx: dict[str, int], anchors: dict[str, list[str]]) -> dict[str, Any]:
    """For each polysemous term, measure MRR, R@5, R@10 for recovering ALL its disambiguated sense anchors."""
    mrrs, r5s, r10s = [], [], []
    per_term: dict[str, dict[str, Any]] = {}
    for head_term, sens_list in anchors.items():
        if head_term not in term_to_idx:
            continue
        q = term_to_idx[head_term]
        targets = [term_to_idx[s] for s in sens_list if s in term_to_idx]
        if not targets:
            continue
        row = sim[q].copy()
        row[q] = -1e9
        order = np.argsort(-row)
        ranks = {sens_list[k]: int(np.where(order == t)[0][0]) + 1 for k, t in enumerate(targets)}
        rvals = list(ranks.values())
        mrr = float(np.mean([1.0 / r for r in rvals]))
        r5 = sum(1 for r in rvals if r <= 5) / len(rvals)
        r10 = sum(1 for r in rvals if r <= 10) / len(rvals)
        mrrs.append(mrr)
        r5s.append(r5)
        r10s.append(r10)
        per_term[head_term] = {"mean_mrr": round(mrr, 4), "R@5": round(r5, 4), "R@10": round(r10, 4), "worst_rank": max(rvals)}
    return {
        "macro_MRR": round(float(np.mean(mrrs)), 4) if mrrs else 0.0,
        "macro_R@5": round(float(np.mean(r5s)), 4) if r5s else 0.0,
        "macro_R@10": round(float(np.mean(r10s)), 4) if r10s else 0.0,
        "per_term": per_term,
    }


def _bare_kernel_probe(vecs: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """1-NN leave-one-out accuracy and silhouette score on bare 'kernel' contextual vectors."""
    Vn = _l2_rows(np.asarray(vecs, dtype=np.float64))
    # Mean-center inside the bare-kernel probe to remove shared word vector
    Vc = _l2_rows(Vn - Vn.mean(axis=0, keepdims=True))
    S = Vc @ Vc.T
    np.fill_diagonal(S, -1e9)
    nn = np.argmax(S, axis=1)
    acc = float(np.mean(labels[nn] == labels))
    sil = float(silhouette_score(Vc, labels, metric="cosine")) if len(set(labels.tolist())) > 1 else 0.0
    # Majority-class baseline
    _, cnts = np.unique(labels, return_counts=True)
    maj = float(cnts.max() / cnts.sum())
    return {"n": int(len(labels)), "loo_1nn_acc": round(acc, 4), "silhouette_cos": round(sil, 4), "majority_baseline": round(maj, 4)}


def _inflection_ablation(sim: np.ndarray, term_to_idx: dict[str, int]) -> dict[str, float]:
    """Measure same-stem cosine minus same-suffix-different-stem cosine (higher = less inflection bias)."""
    same_stem = []
    for _, members in INFLECTION_STEM_GROUPS.items():
        idxs = [term_to_idx[m] for m in members if m in term_to_idx]
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                same_stem.append(float(sim[idxs[i], idxs[j]]))

    same_suffix_diff_stem = []
    for grp in (INFLECTION_ATION, INFLECTION_ED):
        idxs = [term_to_idx[m] for m in grp if m in term_to_idx]
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                a = next(k for k, v in term_to_idx.items() if v == idxs[i])
                b = next(k for k, v in term_to_idx.items() if v == idxs[j])
                if a[:6] != b[:6]:
                    same_suffix_diff_stem.append(float(sim[idxs[i], idxs[j]]))

    mean_stem = float(np.mean(same_stem)) if same_stem else 0.0
    mean_suff = float(np.mean(same_suffix_diff_stem)) if same_suffix_diff_stem else 0.0
    return {
        "same_stem_cos": round(mean_stem, 4),
        "same_suffix_diff_stem_cos": round(mean_suff, 4),
        "margin": round(mean_stem - mean_suff, 4),
    }


def _check_fd_grad_mini() -> float:
    rng = np.random.default_rng(7)
    n, m, dx, dy = 5, 8, 3, 4
    mu = rng.dirichlet(np.ones(n))
    nu = rng.dirichlet(np.ones(m))
    X = center_weighted(rng.normal(size=(n, dx)), mu)
    Y = center_weighted(rng.normal(size=(m, dy)), nu)
    pi = emd_highs(mu, nu, rng.uniform(size=(n, m)))
    _, grad = wigw_bar_loss_and_grad(pi, X, Y, mu)
    eps = 1e-6
    max_err = 0.0
    for i in range(n):
        for j in range(m):
            pp = pi.copy(); pp[i, j] += eps
            pm = pi.copy(); pm[i, j] -= eps
            fp, _ = wigw_bar_loss_and_grad(pp, X, Y, mu)
            fm, _ = wigw_bar_loss_and_grad(pm, X, Y, mu)
            max_err = max(max_err, abs(float(grad[i, j]) - (fp - fm) / (2.0 * eps)))
    return float(max_err)


def evaluate_term_clouds() -> dict[str, Any]:
    t0 = time.time()
    print("[eval] Loading cached PPMI and ModernBERT artifacts ...", flush=True)
    ppmi_z = np.load(CACHE_PPMI, allow_pickle=True)
    mb_z = np.load(CACHE_MBERT, allow_pickle=True)

    eval_terms = [str(x) for x in ppmi_z["eval_terms"]]
    all_surfaces = [str(x) for x in ppmi_z["all_surfaces"]]
    term_to_idx = {t: i for i, t in enumerate(eval_terms)}
    n_eval = len(eval_terms)

    kind = mb_z["kind"]
    group = mb_z["group"]
    sense = mb_z["sense"]
    valid = mb_z["valid"]
    subwords = mb_z["subwords"]

    # Build per-term occurrence clouds (centered optionally by global eval mean to reduce MLM anisotropy)
    rep_names = ["span_mean_top4", "span_mean_last", "span_endpoints_top4", "suffix_only_top4", "cls_only_top4"]
    clouds_raw: dict[str, list[np.ndarray]] = {}
    clouds_ctr: dict[str, list[np.ndarray]] = {}
    sim_bary: dict[str, np.ndarray] = {}

    for rn in rep_names:
        arr = mb_z[rn].astype(np.float64)
        eval_mask = (kind == 0) & valid
        gmean = arr[eval_mask].mean(axis=0, keepdims=True)
        arr_c = _l2_rows(arr - gmean)
        raw_list, ctr_list = [], []
        bary = np.zeros((n_eval, arr.shape[1]), dtype=np.float64)
        for ti in range(n_eval):
            m = (kind == 0) & (group == ti) & valid
            if m.any():
                raw_list.append(arr[m])
                ctr_list.append(arr_c[m])
                bary[ti] = arr_c[m].mean(axis=0)
            else:
                raw_list.append(np.zeros((1, arr.shape[1]), dtype=np.float64))
                ctr_list.append(np.zeros((1, arr.shape[1]), dtype=np.float64))
        clouds_raw[rn] = raw_list
        clouds_ctr[rn] = ctr_list
        bary_n = _l2_rows(bary)
        sim_bary[rn] = (bary_n @ bary_n.T).astype(np.float32)

    # Cloud OT similarities using centered span_mean_top4 (capped at <=24 occurrences per term for crisp speed)
    print("[eval] Computing pairwise balanced W2, WOT partial (q=0.25), and WOT sub-cloud proto similarities ...", flush=True)
    c_span = [u[:24] for u in clouds_ctr["span_mean_top4"]]
    sim_w2 = np.zeros((n_eval, n_eval), dtype=np.float32)
    sim_wot_proto = np.zeros((n_eval, n_eval), dtype=np.float32)
    sim_wot_partial = np.zeros((n_eval, n_eval), dtype=np.float32)
    # Precompute modes once per term for speed
    modes_3 = [spherical_kmeans_modes(u, k_modes=3)[0] for u in c_span]
    for i in range(n_eval):
        sim_w2[i, i] = 1.0
        sim_wot_proto[i, i] = 1.0
        sim_wot_partial[i, i] = 1.0
        for j in range(i + 1, n_eval):
            w2 = cloud_balanced_w2(c_span[i], c_span[j])
            s_w2 = 1.0 - 0.5 * (w2 * w2)
            s_proto = float(np.max(modes_3[i] @ modes_3[j].T))
            s_part = cloud_wot_partial_sim(c_span[i], c_span[j], q=0.25)
            sim_w2[i, j] = sim_w2[j, i] = s_w2
            sim_wot_proto[i, j] = sim_wot_proto[j, i] = s_proto
            sim_wot_partial[i, j] = sim_wot_partial[j, i] = s_part

    all_sims: dict[str, np.ndarray] = {
        "ppmi_1st_order": ppmi_z["sim_first_order"].astype(np.float32),
        "ppmi_lit_raw": ppmi_z["sim_lit_raw"].astype(np.float32),
        "ppmi_lit_s075": ppmi_z["sim_lit_s075"].astype(np.float32),
        "ppmi_bpe_s075": ppmi_z["sim_bpe_s075"].astype(np.float32),
        "ppmi_svd_128": ppmi_z["sim_svd_128"].astype(np.float32),
        "mbert_cls_top4": sim_bary["cls_only_top4"],
        "mbert_suffix_top4": sim_bary["suffix_only_top4"],
        "mbert_span_mean_last": sim_bary["span_mean_last"],
        "mbert_span_mean_top4": sim_bary["span_mean_top4"],
        "mbert_span_endpoints_top4": sim_bary["span_endpoints_top4"],
        "cloud_balanced_w2": sim_w2,
        "cloud_wot_proto_k3": sim_wot_proto,
        "cloud_wot_partial_q25": sim_wot_partial,
    }

    # B1: Paradigmatic family & surface-variant retrieval
    b1 = {name: _retrieval_metrics(s, term_to_idx, PARADIGM_FAMILIES) for name, s in all_sims.items()}

    # B2a: Same-string bare "kernel" sense separation
    bare_mask = (kind == 1) & valid
    bare_labels = np.array([str(x) for x in sense[bare_mask]])
    b2a: dict[str, Any] = {"ppmi_static_baseline": {"n": int(len(bare_labels)), "loo_1nn_acc": "N/A (single string)", "silhouette_cos": 0.0}}
    for rn in rep_names:
        b2a[rn] = _bare_kernel_probe(mb_z[rn][bare_mask], bare_labels)

    # B2b: Polysemous term -> disambiguated sense-anchor recovery
    b2b = {name: _sense_anchor_metrics(s, term_to_idx, SENSE_ANCHORS) for name, s in all_sims.items()}

    # B3: Inflection-trap ablation
    b3 = {name: _inflection_ablation(s, term_to_idx) for name, s in all_sims.items()}

    # B4: Cross-space unpaired wIGW_bar (N=20 ambiguous terms PPMI-SVD -> M=~55 ModernBERT sense-cluster prototypes)
    print("[eval] Running B4 unpaired wIGW_bar (PPMI-SVD -> ModernBERT sense clouds) ...", flush=True)
    b4_terms = [t for t in AMBIGUOUS_20 if t in term_to_idx]
    b4_idx = [term_to_idx[t] for t in b4_terms]
    X_raw = ppmi_z["svd_eval_128"][b4_idx].astype(np.float64)
    y_proto_list = []
    y_owner = []
    for k_i, ti in enumerate(b4_idx):
        ms, mw = spherical_kmeans_modes(clouds_ctr["span_mean_top4"][ti], k_modes=3)
        for j in range(ms.shape[0]):
            y_proto_list.append(ms[j])
            y_owner.append(k_i)
    Y_raw = np.asarray(y_proto_list, dtype=np.float64)
    y_owner_arr = np.asarray(y_owner, dtype=np.int32)

    n_b4 = X_raw.shape[0]
    m_b4 = Y_raw.shape[0]
    mu_b4 = np.full(n_b4, 1.0 / n_b4, dtype=np.float64)
    nu_b4 = np.full(m_b4, 1.0 / m_b4, dtype=np.float64)

    # Reduce both spaces to 12d PCA independently (incomparable coordinate bases, zero pairing!)
    d_proj = min(12, n_b4 - 1, m_b4 - 1)
    X_p = PCA(n_components=d_proj, random_state=42).fit_transform(X_raw)
    Y_p = PCA(n_components=d_proj, random_state=42).fit_transform(Y_raw)
    # Shuffle Y so no positional pairing exists
    rng = np.random.default_rng(42)
    perm = rng.permutation(m_b4)
    Y_p = Y_p[perm]
    y_owner_shuf = y_owner_arr[perm]

    # Match global variance scale so inner-product Gram matrices are commensurable
    X_c = center_weighted(X_p, mu_b4)
    Y_c = center_weighted(Y_p, nu_b4)
    X_c = X_c / max(float(np.sqrt(np.sum(mu_b4[:, None] * (X_c * X_c)))), 1e-12)
    Y_c = Y_c / max(float(np.sqrt(np.sum(nu_b4[:, None] * (Y_c * Y_c)))), 1e-12)

    fd_err = _check_fd_grad_mini()
    pi_wigw, loss_wigw, _ = solve_wigw_bar(X_c, Y_c, mu_b4, nu_b4, max_iter=400, tol=1e-7)
    pi_ab, _, ab_losses = solve_barycentric_wot_ab(X_c, Y_c, mu_b4, nu_b4, pi_wigw, ridge=1e-2, outer_iters=6, inner_iters=12)
    pi_rand = random_coupling(mu_b4, nu_b4, rng)

    M_wigw = (pi_wigw @ Y_c) / mu_b4[:, None]
    M_ab = (pi_ab @ Y_c) / mu_b4[:, None]
    M_rand = (pi_rand @ Y_c) / mu_b4[:, None]

    # Self-sense recall: fraction of coupling mass from term i's PPMI node landing on term i's own sense clusters
    def _self_mass(pi: np.ndarray) -> float:
        tot = 0.0
        for i in range(n_b4):
            tot += float(pi[i, y_owner_shuf == i].sum())
        return tot / float(pi.sum())

    # Hubness comparison vs greedy kNN (k=3) inside Y's own space on a subset? Compare OT coverage vs greedy kNN on normalized Gram distance
    C_cross = np.sum((X_c[:, None, :] - Y_c[None, :, :]) ** 2, axis=-1)
    pi_knn = np.zeros_like(C_cross)
    for i in range(n_b4):
        nn = np.argsort(C_cross[i])[:3]
        pi_knn[i, nn] = mu_b4[i] / 3.0

    b4 = {
        "N_terms": int(n_b4),
        "M_sense_clusters": int(m_b4),
        "gate0_fd_grad_max_err": fd_err,
        "gate1_row_marg_err": float(np.max(np.abs(pi_wigw.sum(axis=1) - mu_b4))),
        "gate1_col_marg_err": float(np.max(np.abs(pi_wigw.sum(axis=0) - nu_b4))),
        "gate2_wigw_bar_sq": round(float(loss_wigw), 6),
        "gate2_classical_igw_sq": round(float(igw_loss(X_c, Y_c, pi_wigw)), 6),
        "gate3_gram_corr_wigw": round(gram_corr(X_c, M_wigw), 4),
        "gate3_gram_corr_ab": round(gram_corr(X_c, M_ab), 4),
        "gate3_gram_corr_random": round(gram_corr(X_c, M_rand), 4),
        "gate4_cov_wigw": {k: round(v, 4) for k, v in coverage_metrics(pi_wigw).items()},
        "gate4_cov_knn_k3": {k: round(v, 4) for k, v in coverage_metrics(pi_knn).items()},
        "self_sense_mass_wigw": round(_self_mass(pi_wigw), 4),
        "self_sense_mass_ab": round(_self_mass(pi_ab), 4),
        "self_sense_mass_random": round(_self_mass(pi_rand), 4),
        "chance_self_sense_mass": round(1.0 / n_b4, 4),
        "ab_final_loss": round(float(ab_losses[-1]), 6) if ab_losses else None,
    }

    # Qualitative top-8 neighbors for the 20 ambiguous terms across key methods
    all_surfaces_arr = ppmi_z["all_surfaces"]
    top_nbr_idx = ppmi_z["top_nbr_idx"]
    top_nbr_sim = ppmi_z["top_nbr_sim"]
    qualitative: dict[str, dict[str, list[str]]] = {}
    for t in AMBIGUOUS_20:
        if t not in term_to_idx:
            continue
        ti = term_to_idx[t]
        def _top8(mat: np.ndarray) -> list[str]:
            r = mat[ti].copy(); r[ti] = -1e9
            idx = np.argsort(-r)[:8]
            return [f"{eval_terms[j]} ({r[j]:.2f})" for j in idx]

        qualitative[t] = {
            "ppmi_global_top8": [f"{all_surfaces_arr[int(top_nbr_idx[ti, k])]} ({top_nbr_sim[ti, k]:.2f})" for k in range(8)],
            "ppmi_eval_top8": _top8(all_sims["ppmi_lit_s075"]),
            "mbert_span_mean_top8": _top8(all_sims["mbert_span_mean_top4"]),
            "wot_proto_top8": _top8(all_sims["cloud_wot_proto_k3"]),
            "wot_partial_top8": _top8(all_sims["cloud_wot_partial_q25"]),
        }

    # Multi-subword diagnostics for inflection terms
    subword_stats: dict[str, float] = {}
    for t in INFLECTION_ATION + INFLECTION_ED + INFLECTION_ER:
        if t in term_to_idx:
            ti = term_to_idx[t]
            m = (kind == 0) & (group == ti) & valid
            if m.any():
                subword_stats[t] = round(float(subwords[m].mean()), 2)

    report = {
        "build_id": BUILD_ID,
        "model_id": MODEL_ID,
        "n_eval_terms": n_eval,
        "elapsed_s": round(time.time() - t0, 2),
        "B1_paradigmatic_families": b1,
        "B2a_bare_kernel_sense_split": b2a,
        "B2b_sense_anchor_recovery": b2b,
        "B3_inflection_ablation": b3,
        "B4_wigw_bar_cross_space": b4,
        "inflection_mean_subwords": subword_stats,
        "qualitative_top8": qualitative,
    }

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_markdown_report(report)
    print(f"[eval] Saved {OUT_JSON} and {OUT_MD} in {time.time() - t0:.1f}s", flush=True)
    return report


def _write_markdown_report(r: dict[str, Any]) -> None:
    lines = [
        f"# Term Clouds Benchmark Report (`build_id={r['build_id']}`, `{r['model_id']}`)",
        "",
        f"Evaluated `{r['n_eval_terms']}` ML terms across B1–B4 (`elapsed_s={r['elapsed_s']}`).",
        "",
        "## B1 — Paradigmatic Family & Surface-Variant Retrieval",
        "| Method | Queries | MRR | R@5 | R@10 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, m in r["B1_paradigmatic_families"].items():
        lines.append(f"| `{name}` | {m['n_queries']} | {m['MRR']:.4f} | {m['R@5']:.4f} | {m['R@10']:.4f} |")

    lines += [
        "",
        "## B2a — Bare `\"kernel\"` Modifier-Controlled Sense Split (systems vs math vs agent)",
        "| Method | n | LOO 1-NN Acc | Silhouette (cos) | Majority Baseline |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, m in r["B2a_bare_kernel_sense_split"].items():
        acc = m["loo_1nn_acc"]
        acc_s = f"{acc:.4f}" if isinstance(acc, (int, float)) else str(acc)
        maj = m.get("majority_baseline", "-")
        maj_s = f"{maj:.4f}" if isinstance(maj, (int, float)) else str(maj)
        lines.append(f"| `{name}` | {m['n']} | {acc_s} | {m['silhouette_cos']:.4f} | {maj_s} |")

    lines += [
        "",
        "## B2b — Polysemous Term → Disambiguated Sense-Anchor Recovery",
        "| Method | Macro MRR | Macro R@5 | Macro R@10 |",
        "|---|---:|---:|---:|",
    ]
    for name, m in r["B2b_sense_anchor_recovery"].items():
        lines.append(f"| `{name}` | {m['macro_MRR']:.4f} | {m['macro_R@5']:.4f} | {m['macro_R@10']:.4f} |")

    lines += [
        "",
        "## B3 — Inflection-Trap Ablation (`same_stem_cos - same_suffix_diff_stem_cos`)",
        "| Method | Same-Stem Cos | Same-Suffix Diff-Stem Cos | Margin ↑ |",
        "|---|---:|---:|---:|",
    ]
    for name, m in r["B3_inflection_ablation"].items():
        lines.append(f"| `{name}` | {m['same_stem_cos']:.4f} | {m['same_suffix_diff_stem_cos']:.4f} | {m['margin']:.4f} |")

    b4 = r["B4_wigw_bar_cross_space"]
    lines += [
        "",
        "## B4 — Cross-Space Unpaired `wIGW_bar` (PPMI-SVD → ModernBERT Sense Prototypes)",
        f"- `N_terms = {b4['N_terms']}`, `M_sense_clusters = {b4['M_sense_clusters']}`",
        f"- Gate 0 (FD grad max err): `{b4['gate0_fd_grad_max_err']:.3e}`",
        f"- Gate 1 (row / col marginal err): `{b4['gate1_row_marg_err']:.3e}` / `{b4['gate1_col_marg_err']:.3e}`",
        f"- Gate 2 (`wIGW_bar^2` vs classical `IGW^2`): `{b4['gate2_wigw_bar_sq']:.6f}` vs `{b4['gate2_classical_igw_sq']:.6f}`",
        f"- Gate 3 (Gram corr `wIGW_bar` / `A-B` / random): `{b4['gate3_gram_corr_wigw']:.4f}` / `{b4['gate3_gram_corr_ab']:.4f}` / `{b4['gate3_gram_corr_random']:.4f}`",
        f"- Gate 4 (coverage `norm_entropy` / `target_util`): `wIGW_bar` = `{b4['gate4_cov_wigw']}` vs `kNN(k=3)` = `{b4['gate4_cov_knn_k3']}`",
        f"- Self-sense mass (`wIGW_bar` / `A-B` / random / chance): `{b4['self_sense_mass_wigw']:.4f}` / `{b4['self_sense_mass_ab']:.4f}` / `{b4['self_sense_mass_random']:.4f}` / `{b4['chance_self_sense_mass']:.4f}`",
        "",
        "## Qualitative Top-8 Neighbors (Key Ambiguous Terms)",
    ]
    for t in ("kernel", "head", "mask", "ridge", "attention", "routing"):
        if t in r["qualitative_top8"]:
            q = r["qualitative_top8"][t]
            lines += [
                f"### `{t}`",
                f"- **PPMI global:** {', '.join(q['ppmi_global_top8'])}",
                f"- **PPMI eval:** {', '.join(q['ppmi_eval_top8'])}",
                f"- **ModernBERT `span_mean_top4`:** {', '.join(q['mbert_span_mean_top8'])}",
                f"- **WOT `proto_k3`:** {', '.join(q['wot_proto_top8'])}",
                f"- **WOT `partial_q25`:** {', '.join(q['wot_partial_top8'])}",
                "",
            ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark 2nd-order PPMI vs ModernBERT token-span clouds vs WOT/wIGW_bar.")
    ap.add_argument("cmd", choices=["ppmi", "embed", "eval", "all"])
    ap.add_argument("--build-id", type=int, default=BUILD_ID)
    args = ap.parse_args()
    if args.cmd in ("ppmi", "all"):
        build_ppmi_views(build_id=args.build_id)
    if args.cmd in ("embed", "all"):
        extract_modernbert_clouds(build_id=args.build_id)
    if args.cmd in ("eval", "all"):
        evaluate_term_clouds()


if __name__ == "__main__":
    main()
