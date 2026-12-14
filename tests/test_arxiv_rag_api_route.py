"""Unit test for T5: explicit route_mode & bypass warnings on new_arxiv_store."""
from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient
import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import arxiv_rag_api as api


class _FakeResult:
    def __init__(self, row=None, rows=None):
        self._row = row
        self._rows = rows or []

    def fetchone(self):
        return self._row

    def fetchall(self):
        return self._rows


class _FakeConn:
    def execute(self, sql, *_a, **_kw):
        if "to_regclass('public.arxiv_sections')" in str(sql):
            return _FakeResult(row=(True,))
        return _FakeResult(row=None, rows=[])

    def close(self):
        return None


def test_agent_ep_new_arxiv_store_reports_explicit_route_mode_and_bypass_warnings(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(psycopg, "connect", lambda *_a, **_kw: _FakeConn())
    monkeypatch.setattr(
        api,
        "search_arxiv_sections",
        lambda _conn, _q, **_kw: {
            "results": [
                {
                    "doc_id": "arxiv/2401_00001",
                    "url": "https://arxiv.org/abs/2401.00001",
                    "section_idx": 2,
                    "score": 0.91,
                    "matched_by": ["dense"],
                    "text": "Section body",
                }
            ],
            "warnings": [],
        },
    )
    app = api.create_app(warm_start=False, aggregate_jobs_path=tmp_path / "jobs.db")
    client = TestClient(app)
    resp = client.post(
        "/agent",
        json={
            "question": "test?",
            "answer_kind": "retrieval",
            "graph_backend": "age",
            "certified_terms": True,
            "include_community_map": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer_kind"] == "retrieval"
    assert body["route_mode"] == "retrieval_only_new_arxiv_store"
    assert any("retrieval_only_new_arxiv_store" in w for w in body["warnings"])
    assert any("certified_terms ignored" in w for w in body["warnings"])
    assert any("include_community_map ignored" in w for w in body["warnings"])
