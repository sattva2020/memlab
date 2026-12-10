"""Lazy, two-part server index: what each tool builds, retry after a failure, release when idle."""
import math
import subprocess
import threading
import time
from collections import Counter

import numpy as np
import pytest

from memlab import embedder, retrieve, serve


class FakeClient:
    def __init__(self, model, max_len=None, port=0):
        self.model = model

    def encode(self, texts, **_):
        return np.array([[len(t) % 7 + 1, 1.0] for t in texts], np.float32)

    def rerank(self, query, texts):
        return np.arange(len(texts), dtype=np.float32)


@pytest.fixture
def index(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMLAB_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(serve, "LOG", tmp_path / "calls.jsonl")
    monkeypatch.setattr(embedder, "Client", FakeClient)
    root = tmp_path / "repo"
    (root / "docs" / "notes").mkdir(parents=True)
    (root / "a.py").write_text("def alpha():\n    return make_beta()\n")
    (root / "b.py").write_text("def make_beta():\n    return 1\n")
    (root / "docs" / "notes" / "n.md").write_text("# why beta\nbecause\n")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    return serve.Index(root, {})


def test_nothing_is_built_before_the_first_call(index):
    assert index.dec is None and index.code is None


def test_decision_tools_never_build_the_code_index(index):
    assert "docs/notes/n.md" in index.search_decisions("why", 5)
    assert "saved" in index.add_note("use gamma", "body", "decision", [])
    assert "use-gamma" in index.search_decisions("gamma", 5)
    assert index.code is None and {c.path.split("/")[0] for c in index.dec.chunks} == {"docs"}


def test_code_tools(index):
    assert "a.py" in index.search_code("alpha", 1000) and index.dec is None
    assert "1 hops" in index.find_path("a.py", "b.py")


def test_a_failed_build_is_retried_by_the_next_call(index, monkeypatch):
    real = serve.corpus.build
    monkeypatch.setattr(serve.corpus, "build", lambda *a: 1 / 0)
    with pytest.raises(RuntimeError, match="failed to build"):
        index.search_decisions("why", 5)
    monkeypatch.setattr(serve.corpus, "build", real)
    assert "n.md" in index.search_decisions("why", 5)


def test_the_code_index_is_released_when_idle_and_comes_back(index, monkeypatch):
    monkeypatch.setattr(serve, "CODE_IDLE", 1)
    before = index.search_code("alpha", 1000)
    with index.lock:                                # a call in progress holds the index
        time.sleep(2.5)
        assert index.code is not None
    for _ in range(50):
        if index.code is None:
            break
        time.sleep(0.1)
    assert index.code is None
    assert index.search_code("alpha", 1000) == before


def test_bm25_equals_the_textbook_formula():
    rng = np.random.default_rng(0)
    docs = [[f"t{i}" for i in rng.integers(0, 30, size=rng.integers(0, 40))] for _ in range(200)]
    bm, q = retrieve.BM25(iter(docs)), ["t1", "t2", "t2", "t29", "absent"]
    avg, want = sum(map(len, docs)) / len(docs), []
    for d in docs:
        c, s = Counter(d), 0.0
        for t in dict.fromkeys(q):
            if c[t]:
                df = sum(t in x for x in docs)
                s += math.log(1 + (200 - df + 0.5) / (df + 0.5)) * c[t] * 2.5 / (c[t] + 1.5 * (0.25 + 0.75 * len(d) / avg))
        want.append(s)
    assert np.allclose(bm.scores(q), want, rtol=1e-12)
    text = "getUserName get user_name HTTPServer ПовторныйЗапрос x x"
    assert retrieve.token_counts(text) == Counter(retrieve.tokenize(text))
    assert retrieve.BM25([]).scores(["x"]).shape == (0,)


def test_two_servers_saving_one_embedding_cache(tmp_path):
    """A server may hold the file mapped while another one writes the same corpus's vectors."""
    chunks = [serve.corpus.Chunk("a.py", "a.py", "", "x")]
    held = retrieve.Dense(chunks, "m", tmp_path, encoder=FakeClient("m"))
    assert isinstance(held.emb, np.memmap)
    ts = [threading.Thread(target=retrieve.Dense, args=(chunks, "m", tmp_path), kwargs={"encoder": FakeClient("m")})
          for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert held.emb.shape == (1, 2) and not list(tmp_path.glob("*.tmp.npy"))
