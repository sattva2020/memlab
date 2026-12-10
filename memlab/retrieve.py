"""Baseline retrievers: BM25, dense embeddings, and their reciprocal-rank fusion.

Each retriever maps a query to a full ranking of chunk indices. Budgeting (how
many of them fit into the context) is the evaluator's job, not the retriever's.
"""
from __future__ import annotations

import math
import os
import re
import threading
import time
import zipfile
from array import array
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np

from .corpus import Chunk, fingerprint

WORD = re.compile(r"[^\W_]+", re.UNICODE)
CAMEL = re.compile(r"(?<=[a-zа-яё0-9])(?=[A-ZА-ЯЁ])")


STOPWORDS = frozenset("""
a an and are as at be but by can do does for from how i in is it its not of on or so that the
this to was what when where which who why will with you your
а без бы в во вот все всё где да для до если есть еще ещё же за и из или им их к как ко когда
кто ли либо мне мы на над не нет ни но о об он она они от по под при про с со так там то тоже
у уже чем что чтобы это эта эти этот я
""".split())


CYRILLIC = re.compile(r"[а-яё]")
_RU = None


def _stem_ru(tok: str) -> str:
    """Snowball Russian stem for Cyrillic tokens (H12); Latin tokens — identifiers — stay as is."""
    global _RU
    if not CYRILLIC.search(tok):
        return tok
    if _RU is None:
        import snowballstemmer
        _RU = snowballstemmer.stemmer("russian")
    return _RU.stemWord(tok)


def query_tokens(text: str, drop_stopwords: bool = False, stem: bool = False) -> list[str]:
    """Query-side tokenization; stopword removal is a query-only step (documents keep them).
    Stopwords are matched before stemming, so the list stays in surface forms."""
    toks = tokenize(text)
    if drop_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return [_stem_ru(t) for t in toks] if stem else toks


def tokenize(text: str, stem: bool = False) -> list[str]:
    """Words, with camelCase/snake_case identifiers split into parts (parts + whole)."""
    out = []
    for w in WORD.findall(text):
        out += _word_tokens(w)
    return [_stem_ru(t) for t in out] if stem else out


@lru_cache(maxsize=1 << 16)
def _word_tokens(w: str) -> tuple[str, ...]:
    parts = CAMEL.sub(" ", w).lower().split()
    return (*parts, w.lower()) if len(parts) > 1 else tuple(parts)


def token_counts(text: str) -> Counter:
    """Counter(tokenize(text)), splitting each distinct word once (half the time of a BM25 build)."""
    out = Counter()
    for w, n in Counter(WORD.findall(text)).items():
        for t in _word_tokens(w):
            out[t] += n
    return out


class BM25:
    """Postings in flat numpy arrays. A Counter per chunk kept every token as its own Python object:
    1.2 GB for 78k chunks (2026-12-10) against ~80 MB here."""

    def __init__(self, docs: Iterable[list[str] | Counter], k1: float = 1.5, b: float = 0.75):
        """docs: token lists or token_counts; a generator keeps one document in memory at a time."""
        self.k1, self.b = k1, b
        self.vocab: dict[str, int] = {}
        terms, tfs, uniq, lens = array("i"), array("i"), array("i"), array("i")
        for d in docs:
            c = d if isinstance(d, Counter) else Counter(d)
            terms.extend([self.vocab.setdefault(t, len(self.vocab)) for t in c])
            tfs.extend(c.values())
            uniq.append(len(c))
            lens.append(c.total())
        self.len = np.array(lens, dtype=float)
        self.avg = float(self.len.mean()) if len(lens) else 0.0
        terms = np.array(terms, dtype=np.int32)
        order = np.argsort(terms, kind="stable")             # by term, documents ascending inside a term
        self.docs = np.repeat(np.arange(len(lens), dtype=np.int32), np.array(uniq, dtype=np.int64))[order]
        self.tf = np.array(tfs, dtype=np.int32)[order]
        self.ptr = np.concatenate([[0], np.cumsum(np.bincount(terms, minlength=len(self.vocab)))])

    def scores(self, query: list[str]) -> np.ndarray:
        n = len(self.len)
        s = np.zeros(n)
        norm = self.k1 * (1 - self.b + self.b * self.len / (self.avg or 1))
        for t in dict.fromkeys(query):
            j = self.vocab.get(t)
            if j is None:
                continue
            lo, hi = self.ptr[j], self.ptr[j + 1]
            i, f = self.docs[lo:hi], self.tf[lo:hi]
            idf = math.log(1 + (n - (hi - lo) + 0.5) / ((hi - lo) + 0.5))
            s[i] += idf * f * (self.k1 + 1) / (f + norm[i])
        return s


def load_store(path: Path) -> dict[str, np.ndarray]:
    """Read the per-model store; a damaged file counts as empty (it is only a cache, rewritten on the
    next save) instead of failing every build — a bad CRC in vecs.npy took memlab down on 2026-11-11."""
    if not path.exists():
        return {}
    try:
        with np.load(path) as z:
            return dict(zip(z["keys"].tolist(), z["vecs"]))
    except (zipfile.BadZipFile, ValueError, EOFError, KeyError, OSError):
        return {}


def save_store(path: Path, new: dict[str, np.ndarray]) -> None:
    """Add vectors to the shared per-model store. Servers of every project build at the same time:
    re-read the file just before writing and replace it atomically, so one build does not drop
    the vectors another one wrote since it loaded the store (that cost Cryonick a full re-embed)."""
    store = load_store(path)
    store.update(new)
    path.parent.mkdir(parents=True, exist_ok=True)
    # pid + thread: one server builds several roots (repo + worktrees) in parallel threads; a pid-only
    # name let two of them write the same tmp file and replace the store with a mix (2026-11-09)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.{threading.get_ident()}.tmp.npz")
    np.savez(tmp, keys=np.array(list(store)), vecs=np.stack(list(store.values())))
    # ponytail: no lock, two writers in the same instant can still lose one batch
    for attempt in range(10):   # Windows refuses the replace while another server is reading the store
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.2 * (attempt + 1))
    tmp.unlink(missing_ok=True)  # the store is only a cache: the vectors stay in memory, the build goes on


class Dense:
    """Sentence-transformer embeddings, cached on disk per corpus fingerprint."""

    def __init__(self, chunks: list[Chunk], model: str, cache_dir: Path,
                 query_prefix: str = "", doc_prefix: str = "", max_len: int | None = None,
                 encoder=None):
        """query_prefix/doc_prefix: instruction prefixes some models need (e5: "query: " /
        "passage: "; Qwen3: an instruction on the query only); the doc prefix and max_len are
        part of the cache key. Uses CUDA in fp16 when available, else Apple's MPS, else the CPU. `encoder`: anything with a
        SentenceTransformer-style `.encode` (the shared embedder client); then no model is loaded here."""
        import hashlib
        if encoder is not None:
            self.model, cuda = encoder, True
        else:
            import torch
            from sentence_transformers import SentenceTransformer
            from .embedder import device, load_kwargs
            cuda = torch.cuda.is_available()
            mk, ck = load_kwargs(model, cuda)
            self.model = SentenceTransformer(model, device=device(torch), model_kwargs=mk, config_kwargs=ck)
            if max_len:
                self.model.max_seq_length = max_len
        self.query_prefix = query_prefix
        self.reembedded = 0
        tag = f"-{hashlib.sha1(doc_prefix.encode()).hexdigest()[:6]}" if doc_prefix else ""
        tag += f"-L{max_len}" if max_len else ""
        if not chunks:                           # e.g. a repository with no decision documents yet
            self.emb = np.zeros((0, 0), np.float32)
            return
        cache = cache_dir / f"emb-{fingerprint(chunks)}-{model.replace('/', '_')}{tag}.npy"
        try:                                     # a damaged cache file is rebuilt from the store below
            self.emb = np.load(cache, mmap_mode="r")   # pages shared by every server on this corpus
            if len(self.emb) == len(chunks):
                return
        except (FileNotFoundError, ValueError, EOFError, OSError):
            pass
        # Per-chunk store keyed by text hash: after an edit only the changed chunks are re-embedded.
        texts = [f"{doc_prefix}{c.path} {c.symbol}\n{c.text}" for c in chunks]
        keys = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
        store_path = cache_dir / f"vecstore-{model.replace('/', '_')}{tag}.npz"
        store = load_store(store_path)
        todo = [i for i, k in enumerate(keys) if k not in store]
        if todo:
            vecs = self.model.encode([texts[i] for i in todo], batch_size=16 if cuda else 64,
                                     normalize_embeddings=True, show_progress_bar=len(todo) > 500)
            new = {keys[i]: v.astype(np.float32) for i, v in zip(todo, vecs)}
            store.update(new)
            save_store(store_path, new)
        self.emb = np.stack([store[k] for k in keys]).astype(np.float32)
        self.reembedded = len(todo)
        tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.{threading.get_ident()}.tmp.npy")
        np.save(tmp, self.emb)
        try:                                     # atomic: no server maps a half-written file
            os.replace(tmp, cache)
        except PermissionError:                  # Windows: another server has mapped the same file already
            tmp.unlink(missing_ok=True)
        try:
            emb = np.load(cache, mmap_mode="r")
            if emb.shape == self.emb.shape:      # else a damaged file someone holds: keep our copy
                self.emb = emb
        except (ValueError, EOFError, OSError):
            pass

    def scores(self, query: str) -> np.ndarray:
        if not len(self.emb):
            return np.zeros(0, np.float32)
        q = self.model.encode([self.query_prefix + query], normalize_embeddings=True)[0]
        return self.emb @ q


def rank(scores: np.ndarray) -> np.ndarray:
    return np.argsort(-scores, kind="stable")


def rrf_scores(*rankings: np.ndarray, k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion scores (Cormack et al., 2009)."""
    fused = np.zeros(len(rankings[0]))
    for r in rankings:
        pos = np.empty(len(r)); pos[r] = np.arange(len(r))
        fused += 1.0 / (k + 1 + pos)
    return fused


def rrf(*rankings: np.ndarray, k: int = 60) -> np.ndarray:
    return rank(rrf_scores(*rankings, k=k))
