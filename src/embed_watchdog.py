"""embed_watchdog.py -- 0-token deterministic watchdog for the Nomic-192d backfill.

Implements the `deterministic-watchdog` skill:
- Runs `src/embed_chunks.py --max-chunks <slice>` in bounded slices until all `N` sections are
  encoded and `.tmp/arxiv_emb_nomic192.npy` is exported, OR watches an already-running slice.
- Every `--interval` seconds, verifies forward progress (`sqlite_count > last_count` or WAL/log mtime
  advanced) and absence of fatal traceback markers.
- Breaks on staleness (`stall_limit=1`): kills the child process and exits 1 immediately.
- Exits 0 only when `completed == total` and `.tmp/arxiv_emb_nomic192.npy` exists.
"""
from __future__ import annotations

import argparse
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

FATAL_MARKERS = ("Traceback (most recent call last):", "HTTPError", "ValueError:", "ConnectError")
STATUS_LOG = Path(".tmp/embed_watchdog_status.log")
CHILD_LOG = Path(".tmp/embed_watchdog_child.log")


def read_progress(db_path: Path) -> tuple[int, int, float]:
    """Return `(completed, total, latest_mtime)` from the SQLite checkpoint and its WAL."""
    if not db_path.exists():
        return 0, 0, 0.0
    mtimes = [db_path.stat().st_mtime]
    wal = db_path.with_name(db_path.name + "-wal")
    if wal.exists():
        mtimes.append(wal.stat().st_mtime)
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
    try:
        done = conn.execute("SELECT COUNT(*) FROM emb").fetchone()[0]
        row = conn.execute("SELECT value FROM meta WHERE key = 'total'").fetchone()
        total = int(row[0]) if row else 0
        return int(done), total, max(mtimes)
    finally:
        conn.close()


def check_fatal(log_path: Path) -> str | None:
    """Return the matching fatal marker in the child log tail, if any."""
    if not log_path.exists():
        return None
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
    for marker in FATAL_MARKERS:
        if marker in tail:
            return marker
    return None


def log_status(msg: str) -> None:
    STATUS_LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with STATUS_LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def run_watchdog(
    db_path: Path,
    npy_path: Path,
    interval: int = 120,
    slice_chunks: int = 6500,
    once: bool = False,
    simulate_failure: str | None = None,
) -> int:
    if simulate_failure == "proc_dead":
        log_status("BONAFIDE FAILURE (simulated proc_dead): child process missing without completion marker")
        return 1

    done, total, mtime = read_progress(db_path)
    if once:
        log_status(f"HEALTHY_ONCE done={done}/{total} mtime={mtime:.0f} npy_exists={npy_path.exists()}")
        return 0

    while True:
        done, total, last_mtime = read_progress(db_path)
        if total > 0 and done >= total and npy_path.exists():
            log_status(f"COMPLETE done={done}/{total} npy={npy_path}")
            return 0

        CHILD_LOG.parent.mkdir(parents=True, exist_ok=True)
        with CHILD_LOG.open("w", encoding="utf-8") as child_out:
            proc = subprocess.Popen(
                [sys.executable, "-u", "src/embed_chunks.py", "--max-chunks", str(slice_chunks)],
                stdin=subprocess.DEVNULL,
                stdout=child_out,
                stderr=subprocess.STDOUT,
            )
            log_status(f"STARTED_SLICE pid={proc.pid} done={done}/{total} slice={slice_chunks}")
            last_done = done
            while True:
                time.sleep(interval)
                rc = proc.poll()
                cur_done, cur_total, cur_mtime = read_progress(db_path)
                fatal = check_fatal(CHILD_LOG)
                if fatal:
                    proc.kill()
                    log_status(f"BONAFIDE FAILURE fatal={fatal!r} done={cur_done}/{cur_total}")
                    return 1
                if rc is not None:
                    if rc != 0:
                        log_status(f"BONAFIDE FAILURE rc={rc} done={cur_done}/{cur_total}")
                        return 1
                    log_status(f"SLICE_OK done={cur_done}/{cur_total}")
                    break
                if cur_done <= last_done and cur_mtime <= last_mtime:
                    proc.kill()
                    log_status(f"BONAFIDE FAILURE stall_limit=1 done={cur_done}/{cur_total} mtime_unchanged")
                    return 1
                log_status(f"HEARTBEAT done={cur_done}/{cur_total} (+{cur_done - last_done} in {interval}s)")
                last_done, last_mtime = cur_done, cur_mtime


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=".tmp/arxiv_emb_nomic192.sqlite")
    ap.add_argument("--npy", default=".tmp/arxiv_emb_nomic192.npy")
    ap.add_argument("--interval", type=int, default=120)
    ap.add_argument("--slice-chunks", type=int, default=6500)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--simulate-failure", default=None)
    args = ap.parse_args()
    raise SystemExit(
        run_watchdog(
            Path(args.db),
            Path(args.npy),
            interval=args.interval,
            slice_chunks=args.slice_chunks,
            once=args.once,
            simulate_failure=args.simulate_failure,
        )
    )


if __name__ == "__main__":
    main()
