"""embed_chunks.py -- SQLite-checkpointed section encoder for nomic-embed-text:latest (192d).

Resumable section encoder for `section_map.py` (81,473 sections in `.tmp/arxiv_sections.pkl`).
Every batch of `batch_size` sections is written to SQLite immediately so a break
or timeout loses at most one batch and resumes from disk on restart.

Contracts:
- Require: `.tmp/arxiv_sections.pkl` (81,473 ordered sections) and Ollama at `127.0.0.1:11434`.
- Guarantee: `.tmp/arxiv_emb_nomic192.sqlite` stores `(idx INTEGER PRIMARY KEY, vec BLOB)` keyed by corpus
  + model + dims fingerprint in `meta`; validates finite values, nonzero norms, and `DIMS` before
  checkpointing, removes stale `.npy` on reset, and atomically exports `(N, 192)` float32 L2-normalised
  `.tmp/arxiv_emb_nomic192.npy`.
- Maintain: Matryoshka `[:192]` slice + L2 normalization and document prefix `"search_document: "`.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import sqlite3
import sys
import time
from pathlib import Path
from typing import Callable

import httpx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arxiv_community_map as acm

OLLAMA_EMBED_URL = "http://127.0.0.1:11434/api/embed"
MODEL = "nomic-embed-text:latest"
DOC_PREFIX = "search_document: "
DIMS = 192
DEFAULT_CORPUS = ".tmp/arxiv_sections.pkl"
DEFAULT_DB = ".tmp/arxiv_emb_nomic192.sqlite"
DEFAULT_NPY = ".tmp/arxiv_emb_nomic192.npy"


def corpus_fingerprint(texts: list[str]) -> str:
    """Return a deterministic SHA-256 fingerprint over ordered chunk texts."""
    h = hashlib.sha256()
    h.update(f"{MODEL}|{DIMS}|{DOC_PREFIX}|{len(texts)}\n".encode("utf-8"))
    for t in texts:
        h.update(t.encode("utf-8", "replace"))
        h.update(b"\x00")
    return h.hexdigest()


def l2_normalize(arr: np.ndarray) -> np.ndarray:
    """Validate finite, nonzero rows and return float32 L2-normalized rows."""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2 or not np.isfinite(arr).all():
        raise ValueError("embeddings must be a finite 2D float32 array")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if not np.all(norms > 0):
        raise ValueError("embeddings contain zero-norm row(s)")
    return arr / norms


def ollama_embed_batch(texts: list[str], timeout: float = 180.0) -> np.ndarray:
    """Embed one batch of texts through local Ollama `/api/embed` and slice to `DIMS` (192d)."""
    try:
        r = httpx.post(
            OLLAMA_EMBED_URL,
            json={"model": MODEL, "input": [DOC_PREFIX + t for t in texts]},
            timeout=timeout,
        )
        r.raise_for_status()
        embs = np.asarray(r.json()["embeddings"], dtype=np.float32)[:, :DIMS]
        return l2_normalize(embs)
    except httpx.ReadTimeout:
        if len(texts) <= 1:
            raise
        mid = len(texts) // 2
        return np.vstack([ollama_embed_batch(texts[:mid], timeout=timeout), ollama_embed_batch(texts[mid:], timeout=timeout)])


def open_checkpoint(db_path: Path, fp: str, total: int, npy_path: Path | None = None) -> sqlite3.Connection:
    """Open or initialize the SQLite checkpoint, resetting (and removing stale `.npy`) if fingerprint changed."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute("CREATE TABLE IF NOT EXISTS emb (idx INTEGER PRIMARY KEY, vec BLOB NOT NULL)")
    row = conn.execute("SELECT value FROM meta WHERE key = 'fingerprint'").fetchone()
    if row is None or row[0] != fp:
        conn.execute("DELETE FROM emb")
        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('fingerprint', ?)", (fp,))
        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('total', ?)", (str(total),))
        conn.commit()
        if npy_path is not None and npy_path.exists():
            npy_path.unlink()
    return conn


def encode_resumable(
    texts: list[str],
    db_path: Path = Path(DEFAULT_DB),
    npy_path: Path = Path(DEFAULT_NPY),
    batch_size: int = 16,
    max_chunks: int | None = None,
    dims: int = DIMS,
    embed_fn: Callable[[list[str]], np.ndarray] = ollama_embed_batch,
) -> dict:
    """Encode up to `max_chunks` missing sections into SQLite and atomically export `.npy` when complete."""
    fp = corpus_fingerprint(texts)
    conn = open_checkpoint(db_path, fp, len(texts), npy_path=npy_path)
    try:
        done_rows = conn.execute("SELECT idx FROM emb").fetchall()
        done = {r[0] for r in done_rows}
        missing = [i for i in range(len(texts)) if i not in done]
        target = missing[:max_chunks] if max_chunks is not None else missing
        started = time.monotonic()
        encoded_now = 0
        for pos in range(0, len(target), batch_size):
            batch_ids = target[pos:pos + batch_size]
            vecs = l2_normalize(embed_fn([texts[i] for i in batch_ids]))
            if vecs.shape != (len(batch_ids), dims):
                raise ValueError(f"expected shape {(len(batch_ids), dims)}, got {vecs.shape}")
            conn.executemany(
                "INSERT OR REPLACE INTO emb (idx, vec) VALUES (?, ?)",
                [(idx, vecs[j].astype(np.float32).tobytes()) for j, idx in enumerate(batch_ids)],
            )
            conn.commit()
            encoded_now += len(batch_ids)
            if encoded_now % (batch_size * 20) == 0 or pos + batch_size >= len(target):
                elapsed = time.monotonic() - started
                rate = encoded_now / max(elapsed, 1e-6)
                rem = len(missing) - encoded_now
                eta_min = (rem / rate) / 60.0 if rate > 0 else 0.0
                print(
                    f"progress={len(done) + encoded_now}/{len(texts)} "
                    f"batch_done={encoded_now}/{len(target)} "
                    f"rate={rate:.2f} chunks/s eta_full={eta_min:.1f}m",
                    flush=True,
                )
        total_done = conn.execute("SELECT COUNT(*) FROM emb").fetchone()[0]
        exported = False
        if total_done == len(texts):
            rows = conn.execute("SELECT idx, vec FROM emb ORDER BY idx").fetchall()
            mat = np.vstack([np.frombuffer(v, dtype=np.float32) for _, v in rows])
            if mat.shape != (len(texts), dims) or not np.isfinite(mat).all():
                raise ValueError(f"invalid exported matrix shape={mat.shape}")
            npy_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_npy = npy_path.with_name(npy_path.name + ".tmp.npy")
            np.save(str(tmp_npy), mat)
            os.replace(str(tmp_npy), str(npy_path))
            exported = True
        return {
            "total": len(texts),
            "completed": total_done,
            "encoded_this_run": encoded_now,
            "exported": exported,
            "db": str(db_path),
            "npy": str(npy_path) if exported else None,
        }
    finally:
        conn.close()


def load_texts(corpus_path: Path = Path(DEFAULT_CORPUS)) -> list[str]:
    """Load ordered text strings from the section/chunk pickle cache."""
    with open(corpus_path, "rb") as fh:
        data = pickle.load(fh)
    if isinstance(data, dict) and "records" in data:
        return [r["text"] for r in data["records"]]
    if isinstance(data, dict) and "texts" in data:
        return list(data["texts"])
    raise ValueError(f"Unsupported corpus cache shape in {corpus_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=DEFAULT_CORPUS)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-chunks", type=int, default=10000)
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--npy", default=DEFAULT_NPY)
    args = ap.parse_args()
    texts = load_texts(Path(args.corpus))
    res = encode_resumable(
        texts,
        db_path=Path(args.db),
        npy_path=Path(args.npy),
        batch_size=args.batch_size,
        max_chunks=args.max_chunks if args.max_chunks > 0 else None,
    )
    print("SUMMARY:", res, flush=True)


if __name__ == "__main__":
    main()
