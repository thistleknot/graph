"""diag_breadbowl.py -- Checkpointed Stage B comparison: MiniLM CE vs MiniLM+T3 vs BreadBowl HAS_CHILD.

Two-step design keeps `model2vec` (graph runtime) and `breadbowl-embed` (Py3.12 venv)
isolated while scoring the exact same 60 Stage B questions and `CE_POOL=50` candidates:
  1. `F:\\Python\\mcp\\graph\\Scripts\\python.exe src/diag_breadbowl.py --export-pools`
     -> writes `.tmp/stage_b_pools.json` with exact gold section, `ranked[:50]`,
        and MiniLM head-clip vs MiniLM+T3 span-pruned recall@k + latency.
  2. `C:\\Users\\user\\breadbowl-venv\\Scripts\\python.exe src/diag_breadbowl.py --eval-breadbowl --limit 60`
     -> scores the same `ranked[:50]` sections via `chunk_child_windows(max_tokens=384)`
        and `dotproductx/breadbowl-embed-v1.3`, checkpointing to `.tmp/breadbowl_stage_b_result.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

POOLS_PATH = os.path.join(ROOT, ".tmp", "stage_b_pools.json")
OUT_PATH = os.path.join(ROOT, ".tmp", "breadbowl_stage_b_result.json")


def export_pools(limit: int = 60) -> None:
    for n in ("torchvision", "torchaudio"):
        sys.modules[n] = None  # type: ignore[assignment]
    import config
    import grounding
    import ingest_arxiv_sparsevec as ing
    import section_corpus as sc
    import section_graphrag as g
    import section_store as st
    import sparsevec_store as ss

    conn = ss.connect()
    bm25_conn = ss.connect(config.ARXIV_BM25_DSN)
    sg = g.SectionGraph(conn, "xpa", bm25_conn=bm25_conn)
    recs = sc.load()
    _, body = ing.gold(recs)

    qs = []
    for q, rel in body:
        exact = [o for o in rel if " ".join(q.split()) in " ".join(recs[o]["text"].split())]
        if exact:
            qs.append((q, sorted(set(rel)), exact[0]))
        if len(qs) == limit:
            break

    items_out = []
    t_base = 0.0
    t_t3 = 0.0
    for i, (q, rel, exact) in enumerate(qs):
        got = sg.ranked(q)
        pool = got["ranked"][: g.CE_POOL]
        rows = st.sections(conn, sg.build, pool)
        head_texts = [" ".join(rows[o]["text"].split())[: g.CE_CHARS] for o in pool]
        t0 = time.perf_counter()
        base_scores = g.cross_scores(q, head_texts)
        t_base += time.perf_counter() - t0

        t1 = time.perf_counter()
        t3_texts = [
            " ".join(
                grounding.render_spans_text(
                    grounding.select_relevant_spans(q, rows[o]["text"], source_id=o, max_chars=g.CE_CHARS)
                ).split()
            )
            for o in pool
        ]
        t3_scores = g.cross_scores(q, t3_texts)
        t_t3 += time.perf_counter() - t1

        items_out.append(
            {
                "idx": i,
                "question": q,
                "exact": exact,
                "paper_set": rel,
                "pool": pool,
                "texts": {str(o): rows[o]["text"] for o in pool},
                "hybrid_rank": {str(o): r for r, o in enumerate(pool)},
                "minilm_head": {str(o): float(s) for o, s in zip(pool, base_scores)},
                "minilm_t3": {str(o): float(s) for o, s in zip(pool, t3_scores)},
            }
        )
        if (i + 1) % 10 == 0 or i + 1 == len(qs):
            print(f"[export] {i + 1}/{len(qs)} done", flush=True)

    os.makedirs(os.path.dirname(POOLS_PATH), exist_ok=True)
    with open(POOLS_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "n": len(items_out),
                "minilm_head_sec": round(t_base, 3),
                "minilm_t3_sec": round(t_t3, 3),
                "items": items_out,
            },
            f,
        )
    print(f"Wrote {POOLS_PATH} (n={len(items_out)}, head={t_base:.2f}s, t3={t_t3:.2f}s)")


def _recall_at(ranked_ords: list[int], target: int, k: int) -> int:
    return int(target in ranked_ords[:k])


def eval_breadbowl(limit: int = 60, model_id: str = "dotproductx/breadbowl-embed-v1.3") -> None:
    import breadbowl_embed as bb
    import torch
    import grounding

    with open(POOLS_PATH, encoding="utf-8") as f:
        data = json.load(f)
    items = data["items"][:limit]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {model_id} on {device}...", flush=True)
    model = bb.BreadBowl.from_pretrained(model_id, device=device)

    results = {}
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, encoding="utf-8") as f:
            results = json.load(f).get("per_question", {})

    t_bb = 0.0
    for it in items:
        key = str(it["idx"])
        if key in results:
            continue
        q = it["question"]
        pool = it["pool"]
        child_texts: list[str] = []
        child_parent: list[int] = []
        for o in pool:
            txt = it["texts"][str(o)]
            wins = grounding.chunk_child_windows(txt, source_id=o, max_tokens=384)
            if not wins:
                child_texts.append(txt[: 384 * 3])
                child_parent.append(o)
            else:
                for w in wins:
                    child_texts.append(w.text)
                    child_parent.append(o)

        t0 = time.perf_counter()
        q_emb = model.encode_queries([q], batch_size=1)
        d_emb = model.encode_documents(child_texts, batch_size=16)
        sc = bb.score(q_emb, d_emb).final[0].tolist()
        t_bb += time.perf_counter() - t0

        parent_best: dict[int, float] = {}
        for p_ord, score_val in zip(child_parent, sc):
            if p_ord not in parent_best or score_val > parent_best[p_ord]:
                parent_best[p_ord] = float(score_val)

        bb_order = sorted(pool, key=lambda o: -parent_best.get(o, -1e9))
        hyb_order = pool
        head_order = sorted(pool, key=lambda o: -it["minilm_head"][str(o)])
        t3_order = sorted(pool, key=lambda o: -it["minilm_t3"][str(o)])

        exact = it["exact"]
        results[key] = {
            "n_children": len(child_texts),
            "hyb_r13": _recall_at(hyb_order, exact, 13),
            "hyb_r18": _recall_at(hyb_order, exact, 18),
            "head_r13": _recall_at(head_order, exact, 13),
            "head_r18": _recall_at(head_order, exact, 18),
            "t3_r13": _recall_at(t3_order, exact, 13),
            "t3_r18": _recall_at(t3_order, exact, 18),
            "bb_r13": _recall_at(bb_order, exact, 13),
            "bb_r18": _recall_at(bb_order, exact, 18),
        }
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            json.dump({"per_question": results}, f)
        if (len(results)) % 5 == 0 or len(results) == len(items):
            print(f"[breadbowl] {len(results)}/{len(items)} done ({t_bb:.1f}s)", flush=True)

    n = len(items)
    summary = {
        "n": n,
        "device": device,
        "breadbowl_sec": round(t_bb, 3),
        "minilm_head_sec": data["minilm_head_sec"],
        "minilm_t3_sec": data["minilm_t3_sec"],
    }
    for arm in ("hyb", "head", "t3", "bb"):
        for k in (13, 18):
            hits = sum(results[str(it["idx"])][f"{arm}_r{k}"] for it in items)
            summary[f"{arm}_r{k}"] = f"{hits}/{n} ({hits / n:.3f})"
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_question": results}, f, indent=2)
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-pools", action="store_true")
    ap.add_argument("--eval-breadbowl", action="store_true")
    ap.add_argument("--limit", type=int, default=60)
    args = ap.parse_args()
    if args.export_pools:
        export_pools(limit=args.limit)
    if args.eval_breadbowl:
        eval_breadbowl(limit=args.limit)


if __name__ == "__main__":
    main()
