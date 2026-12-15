"""tests/test_embed_chunks.py -- unit tests for SQLite-checkpointed Nomic 192d section encoder."""
from __future__ import annotations

import numpy as np
import pytest

import embed_chunks as ec


def test_encode_resumable_checkpoints_resumes_and_exports_192d(tmp_path):
    texts = [f"section text {i}" for i in range(10)]
    db_path = tmp_path / "emb.sqlite"
    npy_path = tmp_path / "emb.npy"
    calls = []

    def fake_embed(batch: list[str]) -> np.ndarray:
        calls.append(len(batch))
        out = np.zeros((len(batch), ec.DIMS), dtype=np.float32)
        for j, t in enumerate(batch):
            idx = int(t.rsplit(" ", 1)[-1])
            out[j, idx % ec.DIMS] = 2.0
        return out

    first = ec.encode_resumable(texts, db_path=db_path, npy_path=npy_path, batch_size=3, max_chunks=4, embed_fn=fake_embed)
    assert first["completed"] == 4 and first["exported"] is False and not npy_path.exists()
    assert sum(calls) == 4

    second = ec.encode_resumable(texts, db_path=db_path, npy_path=npy_path, batch_size=3, max_chunks=None, embed_fn=fake_embed)
    assert second["completed"] == 10 and second["encoded_this_run"] == 6 and second["exported"] is True
    assert sum(calls) == 10
    mat = np.load(npy_path)
    assert mat.shape == (10, ec.DIMS)
    assert np.allclose(np.linalg.norm(mat, axis=1), 1.0)


def test_encode_resumable_resets_and_removes_stale_npy_on_fingerprint_change(tmp_path):
    db_path = tmp_path / "emb.sqlite"
    npy_path = tmp_path / "emb.npy"

    def fake_embed(batch: list[str]) -> np.ndarray:
        return np.ones((len(batch), ec.DIMS), dtype=np.float32)

    ec.encode_resumable(["a", "b"], db_path=db_path, npy_path=npy_path, batch_size=2, max_chunks=None, embed_fn=fake_embed)
    assert npy_path.exists()
    res = ec.encode_resumable(["a", "CHANGED"], db_path=db_path, npy_path=npy_path, batch_size=2, max_chunks=1, embed_fn=fake_embed)
    assert res["completed"] == 1 and res["encoded_this_run"] == 1
    assert not npy_path.exists()


def test_encode_resumable_rejects_zero_norm_and_bad_dims(tmp_path):
    db_path = tmp_path / "emb.sqlite"
    npy_path = tmp_path / "emb.npy"

    with pytest.raises(ValueError, match="zero-norm"):
        ec.encode_resumable(["a"], db_path=db_path, npy_path=npy_path, embed_fn=lambda b: np.zeros((len(b), ec.DIMS), dtype=np.float32))

    with pytest.raises(ValueError, match="expected shape"):
        ec.encode_resumable(["a"], db_path=db_path, npy_path=npy_path, embed_fn=lambda b: np.ones((len(b), 4), dtype=np.float32))
