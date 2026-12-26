"""Deterministic unit tests for src/diag_term_clouds.py (zero GPU, zero DB)."""
from __future__ import annotations

import numpy as np

from src.diag_term_clouds import (
    _build_window_counts_from_tokens,
    _check_fd_grad_mini,
    align_char_span_to_tokens,
    center_weighted,
    cloud_balanced_w2,
    cloud_barycenter_cos,
    cloud_wot_asymmetric_subcloud,
    compute_ppmi_csr,
    emd_highs,
    gram_corr,
    igw_loss,
    random_coupling,
    solve_wigw_bar,
)


def test_ppmi_second_order_recovers_non_cooccurring_synonyms() -> None:
    """SGD and AdamW never co-occur in the same doc, yet share identical contexts -> 2nd-order cos > 0.90."""
    ctx_a = ["learning", "rate", "momentum", "gradient", "loss", "step"]
    ctx_b = ["batch", "size", "epoch", "warmup", "decay", "weight"]
    docs = [
        ["sgd"] + ctx_a + ctx_b + ["alpha"],
        ["adamw"] + ctx_a + ctx_b + ["beta"],
        ["unrelated", "kernel", "linux", "driver", "syscall", "page", "table"],
        ["unrelated", "kernel", "linux", "memory", "sched", "interrupt", "page"],
        ["matrix", "rank", "eigenvalue", "singular", "value", "norm", "trace"],
    ]
    terms = [("sgd",), ("adamw",), ("kernel",), ("rank",)]
    vocab = {w: i for i, w in enumerate(sorted({t for d in docs for t in d}))}
    counts = _build_window_counts_from_tokens(docs, terms, vocab, window=10)
    ppmi = compute_ppmi_csr(counts, alpha=1.0)
    sim = (ppmi @ ppmi.T).toarray()
    assert sim[0, 1] > 0.90, f"Expected SGD<->AdamW 2nd-order cos > 0.90, got {sim[0, 1]:.4f}"
    assert sim[0, 2] < 0.25, f"Expected SGD<->kernel cos < 0.25, got {sim[0, 2]:.4f}"


def test_span_alignment_matches_subwords_not_specials() -> None:
    """Special (0, 0) tokens are ignored and all overlapping subword pieces are captured."""
    # "Use quantization now" -> [CLS](0,0), "Use"(0,3), "quant"(4,9), "iz"(9,11), "ation"(11,16), "now"(17,20), [SEP](0,0)
    offsets = [(0, 0), (0, 3), (4, 9), (9, 11), (11, 16), (17, 20), (0, 0)]
    span = align_char_span_to_tokens(offsets, 4, 16)
    assert span == (2, 5), f"Expected (2, 5), got {span}"
    # Edge: zero-length match at (0, 0) should not match [CLS]
    assert align_char_span_to_tokens(offsets, 0, 3) == (1, 2)


def test_emd_highs_exact_marginals_and_cost() -> None:
    """Verify exact marginals (< 1e-10) and known analytic transport cost."""
    mu = np.array([0.4, 0.6], dtype=np.float64)
    nu = np.array([0.2, 0.5, 0.3], dtype=np.float64)
    C = np.array([[0.0, 1.0, 5.0], [3.0, 0.0, 1.0]], dtype=np.float64)
    pi = emd_highs(mu, nu, C)
    assert np.max(np.abs(pi.sum(axis=1) - mu)) < 1e-10
    assert np.max(np.abs(pi.sum(axis=0) - nu)) < 1e-10
    # Analytic optimum: 0.2*(0->0) + 0.2*(0->1) + 0.3*(1->1) + 0.3*(1->2) = 0 + 0.2 + 0 + 0.3 = 0.5
    assert abs(float(np.sum(pi * C)) - 0.5) < 1e-9


def test_wigw_bar_gates_zero_through_three() -> None:
    """Verify Gates 0-3 (FD grad, marginals, mean-preserving spread vs IGW^2, Gram corr vs random)."""
    fd_err = _check_fd_grad_mini()
    assert fd_err < 1e-5, f"FD grad err too high: {fd_err:.3e}"

    rng = np.random.default_rng(11)
    n, k, dx, dy = 12, 3, 3, 5
    mu = np.full(n, 1.0 / n)
    X = center_weighted(rng.normal(scale=1.5, size=(n, dx)), mu)
    Q, _ = np.linalg.qr(rng.normal(size=(dy, dx)))
    R = Q[:, :dx]
    y_blocks, nu_blocks = [], []
    for i in range(n):
        base = R @ X[i]
        deltas = rng.normal(scale=1.2, size=(k, dy))
        deltas -= deltas.mean(axis=0, keepdims=True)
        y_blocks.append(base[None, :] + deltas)
        nu_blocks.append(np.full(k, mu[i] / k))
    Y = np.vstack(y_blocks)
    nu = np.concatenate(nu_blocks)
    perm = rng.permutation(Y.shape[0])
    Y = center_weighted(Y[perm], nu[perm])
    nu = nu[perm]

    pi, loss_wigw, _ = solve_wigw_bar(X, Y, mu, nu, max_iter=1000, tol=1e-8)
    assert np.max(np.abs(pi.sum(axis=1) - mu)) < 1e-9
    assert np.max(np.abs(pi.sum(axis=0) - nu)) < 1e-9
    assert loss_wigw < 1e-3, f"Expected wIGW_bar^2 < 1e-3, got {loss_wigw:.3e}"
    igw2 = igw_loss(X, Y, pi)
    assert igw2 > 1.0, f"Expected classical IGW^2 > 1.0, got {igw2:.4f}"

    M = (pi @ Y) / mu[:, None]
    r_wigw = gram_corr(X, M)
    pi_rand = random_coupling(mu, nu, rng)
    r_rand = gram_corr(X, (pi_rand @ Y) / mu[:, None])
    assert r_wigw > 0.99, f"Expected Gram corr > 0.99, got {r_wigw:.4f}"
    assert r_rand < 0.45, f"Expected random Gram corr < 0.45, got {r_rand:.4f}"


def test_asymmetric_wot_beats_barycenter_on_bimodal_polysemy() -> None:
    """Bimodal cloud (50% A + 50% B, orthogonal) matches both A and B near 1.0 under asymmetric WOT."""
    rng = np.random.default_rng(23)
    d = 16
    a = np.zeros(d); a[0] = 1.0
    b = np.zeros(d); b[1] = 1.0
    noise = 0.02
    cloud_a = a[None, :] + rng.normal(scale=noise, size=(12, d))
    cloud_b = b[None, :] + rng.normal(scale=noise, size=(12, d))
    poly = np.vstack([
        a[None, :] + rng.normal(scale=noise, size=(10, d)),
        b[None, :] + rng.normal(scale=noise, size=(10, d)),
    ])
    bary_a = cloud_barycenter_cos(poly, cloud_a)
    bary_b = cloud_barycenter_cos(poly, cloud_b)
    wot_a = cloud_wot_asymmetric_subcloud(poly, cloud_a, k_modes=3)
    wot_b = cloud_wot_asymmetric_subcloud(poly, cloud_b, k_modes=3)
    w2_a = cloud_balanced_w2(poly, cloud_a)
    assert abs(bary_a - 0.707) < 0.06 and abs(bary_b - 0.707) < 0.06
    assert wot_a > 0.97 and wot_b > 0.97
    assert w2_a > 0.90, f"Balanced W2 should penalize unrelated sense mass (>0.90), got {w2_a:.4f}"


def test_match_question_entities_longest_first_non_overlapping_and_capped() -> None:
    """Whole-word/phrase matching respects longest-first, non-overlap, case-insensitivity, max_df, and cap."""
    from src.term_clouds import match_question_entities

    inventory = [
        (1, "kernel", 850),
        (2, "CUDA kernel", 34),
        (3, "attention", 1500),
        (4, "attention head", 225),
        (5, "model", 5000),        # over max_df
        (6, "LoRA", 1343),
        (7, "head", 400),
        (8, "ridge", 76),
    ]
    q = "How does a cuda kernel speed up attention head projections with lora, not model kernels?"
    hits = match_question_entities(q, inventory, cap=3, max_df=2500)
    assert [h["surface"] for h in hits] == ["attention head", "CUDA kernel", "LoRA"]
    # Verify exact character offsets match substrings in question
    for h in hits:
        assert q[h["char_start"]:h["char_end"]].lower() == h["surface"].lower()
    # Uncapped: bare "kernel" and "head" remain excluded because spans were already occupied by longer phrases
    hits_all = match_question_entities(q, inventory, cap=10, max_df=2500)
    assert [h["surface"] for h in hits_all] == ["attention head", "CUDA kernel", "LoRA"]
    assert "model" not in [h["surface"] for h in hits_all]


def test_cluster_entity_senses_merges_singletons_and_orders_by_weight() -> None:
    """Bimodal cloud with 1 outlier yields 2 surviving senses (outlier merged), ordered dominant-first."""
    from src.term_clouds import cluster_entity_senses

    rng = np.random.default_rng(7)
    d = 16
    a = np.zeros(d); a[0] = 1.0
    b = np.zeros(d); b[1] = 1.0
    c = np.zeros(d); c[2] = 1.0  # single outlier
    vecs = np.vstack([
        a[None, :] + rng.normal(scale=0.02, size=(7, d)),
        b[None, :] + rng.normal(scale=0.02, size=(4, d)),
        c[None, :] + 0.3 * a[None, :],  # closer to A than B
    ])
    ords = list(range(len(vecs)))
    clusters = cluster_entity_senses(vecs, ords, k_modes=3, min_cluster_size=2, max_exemplars=5)
    assert len(clusters) == 2
    assert clusters[0][0] == 0 and clusters[1][0] == 1
    assert clusters[0][2] == 8 and clusters[1][2] == 4
    assert abs(clusters[0][1] + clusters[1][1] - 1.0) < 1e-9
    assert len(clusters[0][3]) == 5 and len(clusters[1][3]) == 4
