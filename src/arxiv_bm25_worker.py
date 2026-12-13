"""Watch the live section build and rebuild its BM25 companion index when it changes.

| Stage | Mechanism | Tag | Ref |
|---|---|---|---|
| CHECK | Compare the live graph build ID with the BM25 build's recorded source ID. | [mandatory] | R1 |
| BUILD | Validate vector/metadata coverage and run the live-source BM25 ingester when stale. | [mandatory] | R2-R3 |
| WATCH | Repeat the check at a bounded interval under a scheduled task. | [opt] | R4 |

R1 A missing graph or BM25 endpoint is an error; an existing BM25 build is current only when its source build matches `xpa` and its scoped metadata, vocabulary, and vectors are complete.
R2 Sparse vectors are counted by joining their record_id to metadata for the requested BM25 build.
R3 The worker delegates actual construction to `ingest_arxiv_sparsevec.py --from-live-graph`; it never reads the legacy cache.
R4 Polling defaults to 60 seconds. Each check either exits or sleeps, so the process does not spin while idle.

CLOSED: NSSM service hosting is not used; Task Scheduler launches the same persistent polling worker at user logon.

Preconditions: both database DSNs are configured and the graph build is complete before its ID changes. Failure modes: a failed index build is logged and retried on the next poll.

Run: `python -u src\\arxiv_bm25_worker.py --watch`; register the user-logon task with `scripts/register_arxiv_bm25_task.ps1`.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import re
import subprocess
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import config
import sparsevec_store as ss
import section_store

LOG = logging.getLogger("arxiv_bm25_worker")
LABEL = "arxiv_sect_bpe"
PAPERS_DIR = Path(r"D:\c\arxiv_id_lists\papers\post_processed")
METHODS_PROMPT_PATH = Path(r"C:\Users\user\arxiv_id_lists\methods_sspv2.md")
LOCAL_METHODS_MODEL = "qwen4-9b-128k:latest"


def index_needed(graph_conn, bm25_conn, tag: str = "xpa", label: str = LABEL) -> tuple[bool, int]:
    """Return whether the lexical index source build differs from the graph's live build.

    Args:
        graph_conn: Connection to the section graph database.
        bm25_conn: Connection to the BM25 index database.
        tag: Live graph build tag.
        label: BM25 build label.

    Returns:
        A pair containing the rebuild decision and current graph build ID.

    Raises:
        RuntimeError: If no graph build is available to index.
    """
    graph_live = section_store.live_build(graph_conn, tag)
    if graph_live is None:
        raise RuntimeError("no live section graph build for %r" % tag)
    bm25_live = ss.live_build(bm25_conn, label)
    source_build = bm25_live[2].get("source_graph_build") if bm25_live else None
    complete = False
    if bm25_live:
        build_id, chunk_count, params = bm25_live
        dim = int(params.get("bm25", {}).get("dim", 0))
        table = ss._table(label, "sparse")
        counts = bm25_conn.execute(
            f"SELECT (SELECT count(*) FROM lex_chunk_meta WHERE label=%s AND build_id=%s), "
            f"(SELECT count(*) FROM {table} v JOIN lex_chunk_meta m ON m.record_id=v.record_id WHERE m.label=%s AND m.build_id=%s), "
            "(SELECT count(*) FROM lex_build_vocab WHERE build_id=%s)",
            (label, build_id, label, build_id, build_id),
        ).fetchone()
        complete = counts == (chunk_count, chunk_count, dim)
    return source_build != graph_live[0] or not complete, graph_live[0]


def rebuild(graph_build: int, python: str = sys.executable) -> None:
    """Run a full BM25 build and assert it recorded the requested source build.

    Args:
        graph_build: Active graph build ID observed by the caller.
        python: Interpreter that owns the graph/BM25 dependencies.

    Raises:
        RuntimeError: If the builder exits unsuccessfully or publishes another source build.
    """
    cmd = [python, "-u", str(ROOT / "src" / "ingest_arxiv_sparsevec.py"), "--from-live-graph",
           "--label", LABEL, "--bpe", "10000", "--no-battery"]
    result = subprocess.run(cmd, cwd=ROOT, check=False)
    if result.returncode:
        raise RuntimeError("BM25 ingest failed with exit %d" % result.returncode)
    with ss.connect(config.ARXIV_BM25_DSN) as bm25_conn:
        live = ss.live_build(bm25_conn, LABEL)
    if live is None or live[2].get("source_graph_build") != graph_build:
        raise RuntimeError("BM25 build did not publish source graph build %d" % graph_build)


def _has_new_store(bm25_conn) -> bool:
    row = bm25_conn.execute(
        "SELECT to_regclass('public.arxiv_sections') IS NOT NULL AND to_regclass('public.lex_build') IS NULL"
    ).fetchone()
    return bool(row and row[0])


def _deoverlap(chunks: list[str]) -> list[str]:
    out = list(chunks)
    for i in range(len(out) - 1):
        a, b = out[i], out[i + 1]
        for k in range(min(len(a), len(b)), 0, -1):
            if a.endswith(b[:k]):
                out[i] = a[:-k]
                break
    return [c for c in out if c.strip()]


def sync_arxiv_sections(graph_conn, bm25_conn, tag: str = "xpa", batch_size: int = 64) -> int:
    """Incrementally sync live `sect_node` rows into `public.arxiv_sections` and `public.arxiv_methods`."""
    import numpy as np
    import requests
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from tokenizers import Tokenizer

    graph_live = section_store.live_build(graph_conn, tag)
    if graph_live is None:
        raise RuntimeError("no live section graph build for %r" % tag)
    build_id = int(graph_live[0])

    meta = dict(bm25_conn.execute("SELECT key, value FROM public.arxiv_meta").fetchall())
    tok = Tokenizer.from_str(meta["tokenizer"])
    avgdl = float(meta["avgdl"])
    m_val, t_val = float(meta["M"]), float(meta["T"])
    splitter = RecursiveCharacterTextSplitter(chunk_size=int(t_val), chunk_overlap=int(m_val))
    word_re = re.compile(r"[a-z0-9]+")
    blob_re = re.compile(r"data:[\w/+.-]+;base64,[A-Za-z0-9+/=]+|[A-Za-z0-9+/=]{200,}")

    existing = {}
    for tbl in ("public.arxiv_sections", "public.arxiv_methods"):
        existing[tbl] = {
            (r[0], r[1]): (r[2], r[3])
            for r in bm25_conn.execute(f"SELECT record_id, part_idx, source_sha, chunk_sha FROM {tbl}").fetchall()
        }

    pending = {"public.arxiv_sections": [], "public.arxiv_methods": []}
    committed = 0

    def flush(tbl: str) -> None:
        nonlocal committed
        batch = pending[tbl]
        if not batch:
            return
        payloads = ["search_document: " + blob_re.sub(" ", row[6]) for row in batch]
        resp = requests.post(
            "http://localhost:11434/api/embed",
            json={"model": "nomic-embed-text:latest", "input": payloads, "options": {"num_ctx": 2048}, "truncate": False},
            timeout=(10, 180),
        )
        resp.raise_for_status()
        embs = resp.json()["embeddings"]
        sql = (
            f"INSERT INTO {tbl} (record_id, part_idx, doc_id, section_idx, source_sha, chunk_sha, text, sparse, dense) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s::sparsevec,%s::halfvec) "
            "ON CONFLICT (record_id, part_idx) DO UPDATE SET "
            "doc_id=EXCLUDED.doc_id, section_idx=EXCLUDED.section_idx, source_sha=EXCLUDED.source_sha, "
            "chunk_sha=EXCLUDED.chunk_sha, text=EXCLUDED.text, sparse=EXCLUDED.sparse, dense=EXCLUDED.dense"
        )
        with bm25_conn.cursor() as cur:
            for row, emb in zip(batch, embs):
                vec = np.asarray(emb[:192], dtype=np.float32)
                vec = (vec / np.linalg.norm(vec)).astype(np.float16)
                dn_lit = "[" + ",".join(f"{float(x):.6g}" for x in vec) + "]"
                cur.execute(sql, (*row, dn_lit))
        committed += len(batch)
        batch.clear()

    rows = graph_conn.execute(
        "SELECT record_id, doc_id, section_idx, text FROM sect_node WHERE build_id=%s ORDER BY record_id",
        (build_id,),
    ).fetchall()
    for rid, doc_id, sec_idx, text in rows:
        tbl = "public.arxiv_methods" if doc_id.endswith("_methods") else "public.arxiv_sections"
        src_sha = hashlib.sha256(text.encode("utf8")).hexdigest()
        pieces = [text] if len(text) <= t_val else _deoverlap(splitter.split_text(text))
        for part_idx, chunk in enumerate(pieces):
            chk_sha = hashlib.sha256(chunk.encode("utf8")).hexdigest()
            if existing[tbl].get((rid, part_idx)) == (src_sha, chk_sha):
                continue
            ids_ = tok.encode(" ".join(word_re.findall(chunk.lower()))).ids
            dl = len(ids_)
            if dl == 0:
                sp_lit = "{}/26340"
            else:
                cnts = Counter(ids_)
                sp_lit = "{" + ",".join(
                    f"{tid + 1}:{c * 2.5 / (c + 1.5 * (0.25 + 0.75 * dl / avgdl)):.8g}"
                    for tid, c in sorted(cnts.items())
                ) + "}/26340"
            pending[tbl].append((rid, part_idx, doc_id, sec_idx, src_sha, chk_sha, chunk, sp_lit))
            if len(pending[tbl]) >= batch_size:
                flush(tbl)
    for tbl in pending:
        flush(tbl)
    return committed


def ensure_methods_pending_schema(bm25_conn) -> None:
    """Create public.arxiv_methods_pending if missing."""
    bm25_conn.execute(
        """
        CREATE TABLE IF NOT EXISTS public.arxiv_methods_pending (
            doc_id TEXT PRIMARY KEY,
            source_path TEXT NOT NULL,
            source_sha TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            attempts INT NOT NULL DEFAULT 0,
            last_error TEXT NOT NULL DEFAULT '',
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )


def _strip_post_references(text: str) -> str:
    m = re.search(r"(?im)^#{1,3}\s*(?:\d+(?:\.\d+)*\.?\s+)?references\b.*$", text)
    return text[: m.start()].rstrip() if m else text


def _strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def sync_pending_methods(
    bm25_conn,
    papers_dir: Path = PAPERS_DIR,
    limit: int = 2,
    model: str = LOCAL_METHODS_MODEL,
) -> int:
    """Track papers missing methods in public.arxiv_methods_pending and auto-extract via local 9B."""
    if not papers_dir.is_dir():
        return 0
    import numpy as np
    import requests
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from tokenizers import Tokenizer

    ensure_methods_pending_schema(bm25_conn)
    ingested = {
        r[0] for r in bm25_conn.execute("SELECT DISTINCT doc_id FROM public.arxiv_methods").fetchall()
    }
    tracked = {
        r[0]: (r[1], r[2])
        for r in bm25_conn.execute("SELECT doc_id, status, source_sha FROM public.arxiv_methods_pending").fetchall()
    }

    upserts: list[tuple[str, str, str, str]] = []
    for src in sorted(papers_dir.glob("*.md")):
        if src.name.endswith("_methods.md"):
            continue
        m_doc_id = f"arxiv/{src.stem}_methods"
        m_path = src.with_name(f"{src.stem}_methods.md")
        size = src.stat().st_size
        desired = "skipped" if size > 1_000_000 else ("done" if m_path.exists() and m_doc_id in ingested else "pending")
        cur = tracked.get(m_doc_id)
        if cur is not None and cur[0] == desired:
            continue
        sha = hashlib.sha256(src.read_bytes()).hexdigest() if size <= 1_000_000 else f"size:{size}"
        upserts.append((m_doc_id, str(src), sha, desired))

    if upserts:
        with bm25_conn.cursor() as cur:
            for m_doc_id, src_p, sha, desired in upserts:
                cur.execute(
                    "INSERT INTO public.arxiv_methods_pending (doc_id, source_path, source_sha, status) "
                    "VALUES (%s, %s, %s, %s) "
                    "ON CONFLICT (doc_id) DO UPDATE SET source_path=EXCLUDED.source_path, "
                    "source_sha=EXCLUDED.source_sha, status=EXCLUDED.status, updated_at=now()",
                    (m_doc_id, src_p, sha, desired),
                )

    todo = bm25_conn.execute(
        "SELECT doc_id, source_path FROM public.arxiv_methods_pending "
        "WHERE status='pending' AND attempts < 3 ORDER BY updated_at ASC LIMIT %s",
        (limit,),
    ).fetchall()
    if not todo:
        return 0

    meta = dict(bm25_conn.execute("SELECT key, value FROM public.arxiv_meta").fetchall())
    tok = Tokenizer.from_str(meta["tokenizer"])
    avgdl = float(meta["avgdl"])
    m_val, t_val = float(meta["M"]), float(meta["T"])
    splitter = RecursiveCharacterTextSplitter(chunk_size=int(t_val), chunk_overlap=int(m_val))
    word_re = re.compile(r"[a-z0-9]+")
    blob_re = re.compile(r"data:[\w/+.-]+;base64,[A-Za-z0-9+/=]+|[A-Za-z0-9+/=]{200,}")
    sys_prompt = METHODS_PROMPT_PATH.read_text(encoding="utf-8") if METHODS_PROMPT_PATH.is_file() else "Extract the methods in pseudocode."

    processed = 0
    for m_doc_id, src_p in todo:
        src = Path(src_p)
        m_path = src.with_name(f"{src.stem}_methods.md")
        try:
            if not m_path.exists():
                body = _strip_post_references(src.read_text(encoding="utf-8", errors="replace"))
                resp = requests.post(
                    "http://127.0.0.1:11434/api/chat",
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": body},
                        ],
                        "stream": False,
                        "think": False,
                        "keep_alive": 0,
                        "options": {"temperature": 0.2, "num_ctx": 24576, "num_predict": 4096},
                    },
                    timeout=(10, 300),
                )
                resp.raise_for_status()
                extracted = _strip_thinking((resp.json().get("message") or {}).get("content", ""))
                if len(extracted) < 100:
                    raise ValueError(f"empty/short extraction ({len(extracted)} chars)")
                tmp = m_path.with_suffix(".md.tmp")
                tmp.write_text(extracted + "\n", encoding="utf-8")
                tmp.replace(m_path)

            m_text = m_path.read_text(encoding="utf-8", errors="replace").strip()
            src_sha = hashlib.sha256(m_text.encode("utf8")).hexdigest()
            rid = -(int(zlib.crc32(m_doc_id.encode("utf8")) % 2_000_000_000) + 1)
            pieces = [m_text] if len(m_text) <= t_val else _deoverlap(splitter.split_text(m_text))
            payloads = ["search_document: " + blob_re.sub(" ", c) for c in pieces]
            er = requests.post(
                "http://localhost:11434/api/embed",
                json={"model": "nomic-embed-text:latest", "input": payloads, "options": {"num_ctx": 2048}, "truncate": False},
                timeout=(10, 180),
            )
            er.raise_for_status()
            embs = er.json()["embeddings"]
            with bm25_conn.cursor() as cur:
                cur.execute("DELETE FROM public.arxiv_methods WHERE doc_id=%s", (m_doc_id,))
                for part_idx, (chunk, emb) in enumerate(zip(pieces, embs)):
                    chk_sha = hashlib.sha256(chunk.encode("utf8")).hexdigest()
                    ids_ = tok.encode(" ".join(word_re.findall(chunk.lower()))).ids
                    dl = len(ids_)
                    if dl == 0:
                        sp_lit = "{}/26340"
                    else:
                        cnts = Counter(ids_)
                        sp_lit = "{" + ",".join(
                            f"{tid + 1}:{c * 2.5 / (c + 1.5 * (0.25 + 0.75 * dl / avgdl)):.8g}"
                            for tid, c in sorted(cnts.items())
                        ) + "}/26340"
                    vec = np.asarray(emb[:192], dtype=np.float32)
                    vec = (vec / np.linalg.norm(vec)).astype(np.float16)
                    dn_lit = "[" + ",".join(f"{float(x):.6g}" for x in vec) + "]"
                    cur.execute(
                        "INSERT INTO public.arxiv_methods (record_id, part_idx, doc_id, section_idx, source_sha, chunk_sha, text, sparse, dense) "
                        "VALUES (%s,%s,%s,0,%s,%s,%s,%s::sparsevec,%s::halfvec)",
                        (rid, part_idx, m_doc_id, src_sha, chk_sha, chunk, sp_lit, dn_lit),
                    )
                cur.execute(
                    "UPDATE public.arxiv_methods_pending SET status='done', last_error='', updated_at=now() WHERE doc_id=%s",
                    (m_doc_id,),
                )
            processed += 1
        except Exception as exc:
            with bm25_conn.cursor() as cur:
                cur.execute(
                    "UPDATE public.arxiv_methods_pending SET attempts=attempts+1, "
                    "status=CASE WHEN attempts+1 >= 3 THEN 'failed' ELSE 'pending' END, "
                    "last_error=%s, updated_at=now() WHERE doc_id=%s",
                    (str(exc)[:500], m_doc_id),
                )
    return processed


def check_once() -> bool:
    """Check the database pair and build BM25 when the graph build is not indexed.

    Returns:
        True when a build ran, otherwise False.
    """
    with ss.connect(config.DSN) as graph_conn, ss.connect(config.ARXIV_BM25_DSN) as bm25_conn:
        if _has_new_store(bm25_conn):
            added = sync_arxiv_sections(graph_conn, bm25_conn)
            m_added = sync_pending_methods(bm25_conn)
            LOG.info("Synced %d new/updated pseudo-sections and %d pending methods", added, m_added)
            return (added + m_added) > 0
        ss.ensure_generation_schema(bm25_conn, LABEL)
        needed, graph_build = index_needed(graph_conn, bm25_conn)
    if not needed:
        LOG.info("BM25 index already matches graph build %d", graph_build)
        return False
    LOG.info("BM25 index is stale; building source graph ID %d", graph_build)
    rebuild(graph_build)
    LOG.info("BM25 index now matches graph build %d", graph_build)
    return True


def main() -> None:
    """Run one synchronization check or poll until stopped."""
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true", help="check and build once")
    mode.add_argument("--watch", action="store_true", help="poll until stopped")
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args()
    if args.poll_seconds < 10:
        parser.error("--poll-seconds must be at least 10")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    if args.once:
        check_once()
        return
    while True:
        try:
            check_once()
        except Exception:
            LOG.exception("BM25 synchronization failed; retrying in %d seconds", args.poll_seconds)
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
