"""MCP server (stdio, JSON-RPC 2.0, newline-delimited) with two project-memory tools.

  search_code      — the stage 3 system: hybrid (BM25 + dense) seed → graphify-style seeds →
                     PPR over df-capped symbol references with hubs blocked as transit →
                     code only → top 50 re-ordered by a multilingual cross-encoder (H15; GPU only).
  search_decisions — Qwen3 dense over decision memory (session notes, ADRs, postmortems);
                     BM25 dropped: it buried paraphrased answers (H13).

Two tools instead of one shared ranking: every fixed or automatic split of one budget
between code and decisions lost in the experiments (H3, H4, H7); the agent knows which kind
of context it needs. Nothing is built at start-up: 4 of 5 servers never got a query (2026-12-10).
The first search_decisions reads the decision records only; the first code tool builds the code
index, which is dropped again after CODE_IDLE seconds without use.
"""
from __future__ import annotations

import datetime
import fnmatch
import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import config, corpus, embedder, evaluate, explore, graph, retrieve

E5 = "intfloat/multilingual-e5-small"
QWEN = "Qwen/Qwen3-Embedding-0.6B"
RERANKER = "BAAI/bge-reranker-v2-m3"
RERANK_TOP = 50
CODE_IDLE = int(os.environ.get("MEMLAB_INDEX_IDLE", "900"))
QWEN_INSTRUCT = ("Instruct: Given a question about a software project, retrieve the notes, "
                 "decision records and postmortems that answer it\nQuery: ")

ROOT = {"type": "string", "description": (
    "absolute path of the git worktree you work in, when it differs from the server's root (e.g. a "
    "desktop-app worktree session); the first call builds that worktree's index. Default: server root")}

TOOLS = [
    {"name": "search_code",
     "description": ("Find the code in this repository relevant to a task or question: files, "
                     "classes and functions with path:line. Use for 'where is X implemented', "
                     "'what calls Y', 'which files does this change touch'."),
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string", "description": "the task or question, any language"},
         "budget_tokens": {"type": "integer", "description": "context to return (default 6000, max 20000)"},
         "root": ROOT},
         "required": ["query"]}},
    {"name": "search_decisions",
     "description": ("Find past decisions, session notes, ADRs and postmortems about this project: "
                     "why something was done, what was decided, what broke and how it was fixed."),
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string"},
         "k": {"type": "integer", "description": "documents to return (default 5, max 15)"},
         "root": ROOT},
         "required": ["query"]}},
    {"name": "add_note",
     "description": ("Record a decision, conclusion or postmortem so later sessions find it with "
                     "search_decisions. Writes a new markdown file under docs/notes/ (never edits an "
                     "existing one, so worktrees merge cleanly); commit it with your change."),
     "inputSchema": {"type": "object", "properties": {
         "summary": {"type": "string", "description": "one line: what was decided and why"},
         "body": {"type": "string", "description": "details: context, alternatives, file paths"},
         "type": {"type": "string", "enum": ["decision", "note", "postmortem"]},
         "tags": {"type": "array", "items": {"type": "string"}},
         "supersedes": {"type": "array", "items": {"type": "string"}, "description": (
             "repo-relative paths of earlier decision records this one replaces; they stay searchable, "
             "marked superseded and ranked after current ones")},
         "root": ROOT},
         "required": ["summary"]}},
    {"name": "explain",
     "description": ("Explain a symbol or file: where it is defined, which files use it and what it uses, "
                     "its code/doc/decision neighbours in the project graph, and related decisions."),
     "inputSchema": {"type": "object", "properties": {
         "name": {"type": "string", "description": "symbol (class/function) name, file path or file name"},
         "root": ROOT},
         "required": ["name"]}},
    {"name": "find_path",
     "description": "Shortest chain of imports/symbol references connecting two symbols or files.",
     "inputSchema": {"type": "object", "properties": {
         "a": {"type": "string"}, "b": {"type": "string"}, "root": ROOT}, "required": ["a", "b"]}},
]


NOTES_DIR = "docs/notes"
# Sent in `initialize`; MCP clients put it into the session's system prompt, so every project
# that has the server connected gets the usage rules without a line in its CLAUDE.md.
INSTRUCTIONS = (
    "memlab is this project's memory: an index of the repository's code and of its decision records "
    "(docs/adr, docs/notes, .ai-factory/patches). Use it before searching files by hand.\n"
    "- Starting a task or entering an unfamiliar area: search_decisions for prior decisions, ADRs and "
    "postmortems on the topic, and search_code to find the files and symbols (path:line); open sources "
    "point-wise from there. explain NAME shows a symbol's or file's neighbours; find_path A B links two.\n"
    "- Before stating a code fact from a result, read the source: the index is built from the working tree "
    "on the first call that needs it, so files changed later in the session are not in it (results from such files "
    "are marked ⟨stale⟩ or ⟨deleted⟩).\n"
    "- When a decision, conclusion or postmortem about the project emerges, record it with add_note "
    "(one line summary + body with context and file paths) and commit the new docs/notes file with the change; "
    "when it replaces an earlier decision from search_decisions, list that file in supersedes. "
    "If you work in a git worktree other than the server's root, pass it as root to every memlab tool.")
# One JSON line per server start, index build and tool call: which servers hang, what agents
# actually ask, what came back. Outside every served project; user data, never committed.
LOG = Path(os.environ.get("MEMLAB_LOG") or config.home() / "logs" / "calls.jsonl")
_log_lock = threading.Lock()


def journal(event: str, **fields) -> None:
    rec = {"ts": datetime.datetime.now().isoformat(timespec="seconds"), "pid": os.getpid(), "event": event, **fields}
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with _log_lock, open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        pass                     # the journal must never break a tool call


def write_note(root: Path, summary: str, body: str = "", kind: str = "decision",
               tags: list[str] | None = None, now: datetime.datetime | None = None,
               supersedes: list[str] | None = None) -> str:
    """A new note file, one per call: date + slug + content hash, created exclusively."""
    now = now or datetime.datetime.now()
    slug = "-".join(re.findall(r"[^\W_]+", summary.lower()))[:60].strip("-") or "note"
    br = subprocess.run(["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True,
                        text=True, stdin=subprocess.DEVNULL)
    branch = br.stdout.strip() if br.returncode == 0 and br.stdout.strip() != "HEAD" else ""  # which worktree line wrote it
    text = (f"---\ntype: {kind}\ncreated: '{now.isoformat(timespec='seconds')}'\n"
            + (f"branch: {json.dumps(branch, ensure_ascii=False)}\n" if branch else "")
            + f"tags: {json.dumps(tags or [], ensure_ascii=False)}\n"
            + (f"supersedes: {json.dumps(supersedes, ensure_ascii=False)}\n" if supersedes else "")
            + f"summary: {json.dumps(summary, ensure_ascii=False)}\n---\n# {summary}\n\n{body}".rstrip() + "\n")
    h = hashlib.sha1(text.encode()).hexdigest()[:8]
    rel = f"{NOTES_DIR}/{now:%Y-%m-%d}-{slug}-{h}.md"
    (root / NOTES_DIR).mkdir(parents=True, exist_ok=True)
    with open(root / rel, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return rel


def supersessions(root: Path, paths) -> dict[str, str]:
    """{old record: the record whose frontmatter `supersedes:` lists it}. Notes are append-only,
    so the replacement is declared by the new record, never written into the old one."""
    out = {}
    for p in paths:
        try:
            with open(root / p, encoding="utf-8", errors="replace") as f:
                head = [next(f, "") for _ in range(12)]
        except OSError:
            continue
        for ln in head:
            if ln.startswith("supersedes:"):
                try:
                    olds = json.loads(ln[11:])
                except ValueError:
                    olds = []
                for old in olds if isinstance(olds, list) else []:
                    out[str(old).replace("\\", "/").removeprefix("./")] = p
    return out


def note_root(root: Path, target: str | None) -> Path:
    """Where add_note writes: the server root, or a worktree of the same repository. The desktop app
    starts the server in the main checkout while the session works in a worktree, and its roots/list
    answers with the same main checkout, so the agent names the worktree itself."""
    if not target:
        return root
    t = Path(target).resolve()
    common = lambda p: subprocess.run(["git", "-C", str(p), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                      capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout.strip()
    if not t.is_dir() or not common(t) or Path(common(t)).resolve() != Path(common(root)).resolve():
        raise ValueError(f"root {target} is not a worktree of {root}")
    return t


def log(msg: str) -> None:
    print(f"[memlab] {msg}", file=sys.stderr, flush=True)


def _warm(*calls) -> None:
    """Start the shared embedder and load the models while the index is being built."""
    def run():
        for call in calls:
            try:
                call()
            except Exception:
                return           # the tool call itself reports the error
    threading.Thread(target=run, daemon=True).start()


class Index:
    """Two parts, each built by the first call that needs it: `dec` (decision records: seconds, tens
    of MB) and `code` (every chunk, BM25, e5, graph: about a minute, hundreds of MB)."""

    def __init__(self, root: Path, cfg: dict):
        self.root, self.cfg = root, cfg
        self.dec: SimpleNamespace | None = None
        self.code: SimpleNamespace | None = None
        self.used = 0.0               # last use of the code part
        self.lock = threading.RLock()  # a tool call against the idle release
        self.fresh: set[str] = set()  # notes added through add_note: newer than the build, yet indexed
        self.superseded: dict[str, str] = {}
        self.globs = cfg.get("channels", {}).get("decisions", []) + [f"{NOTES_DIR}/*"]
        self.cache = config.home() / cfg.get("cache", ".cache")   # never inside the served project
        self.reranker = None if os.environ.get("MEMLAB_RERANK") == "0" else embedder.Client(RERANKER)

    def _build(self, part: str, make) -> SimpleNamespace:
        """Run one build; a failure reaches the caller and the next call tries again."""
        t = time.time()              # files read after this; a newer mtime means the chunk may be out of date
        journal("build", root=str(self.root), part=part)
        gc.disable()                 # millions of live objects, no garbage: full collections only cost time
        try:
            p = make()
        except Exception as e:
            log(f"{part} index build failed: {type(e).__name__}: {e}")
            journal("build_failed", root=str(self.root), part=part, error=f"{type(e).__name__}: {e}")
            raise RuntimeError(f"memlab index failed to build: {type(e).__name__}: {e}") from e
        finally:
            gc.enable()
        p.built = t
        log(f"{part} index ready: {len(p.chunks)} chunks, re-embedded {p.dense.reembedded}, {time.time() - t:.0f}s")
        journal("ready", root=str(self.root), part=part, chunks=len(p.chunks), seconds=round(time.time() - t, 1),
                reembedded=p.dense.reembedded)
        return p

    def _chunks(self, only: list[str] | None = None) -> list[corpus.Chunk]:
        c = self.cfg.get("corpus", {})
        return corpus.build(self.root, c.get("include", []), c.get("exclude", []),
                            c.get("max_bytes", 400_000), c.get("keep_always", []), only)

    def decisions(self) -> SimpleNamespace:
        if self.dec is None:
            self.dec = self._build("decisions", self._make_decisions)
        return self.dec

    def _make_decisions(self) -> SimpleNamespace:
        enc = embedder.Client(QWEN, max_len=512)
        _warm(lambda: enc.encode(["warm up"]))
        chunks = self._chunks(self.globs)
        self.superseded = supersessions(self.root, dict.fromkeys(c.path for c in chunks))
        return SimpleNamespace(chunks=chunks, dense=retrieve.Dense(
            chunks, QWEN, self.cache, query_prefix=QWEN_INSTRUCT, max_len=512, encoder=enc))

    def code_index(self) -> SimpleNamespace:
        self.used = time.time()
        if self.code is None:
            self.code = self._build("code", self._make_code)
            self.used = time.time()
            threading.Thread(target=self._release_when_idle, daemon=True).start()
        return self.code

    def _make_code(self) -> SimpleNamespace:
        enc = embedder.Client(E5)
        _warm(lambda: enc.encode(["warm up"]), lambda: self.reranker and self.reranker.rerank("warm up", ["warm up"]))
        chunks = self._chunks()
        bm25 = retrieve.BM25(retrieve.token_counts(f"{x.path} {x.symbol} {x.text}") for x in chunks)
        retrieve._word_tokens.cache_clear()
        dense = retrieve.Dense(chunks, E5, self.cache, query_prefix="query: ", doc_prefix="passage: ", encoder=enc)
        g = self.cfg.get("graph", {})
        return SimpleNamespace(
            chunks=chunks, bm25=bm25, dense=dense, files=None,
            is_code=np.array([Path(x.path).suffix.lower() in corpus.CODE_EXT for x in chunks]),
            graph=graph.Graph(chunks, g.get("dart_package", ""), g.get("dart_root", ""), aliases=g.get("aliases", {})))

    def _release_when_idle(self) -> None:
        while True:
            time.sleep(max(1.0, self.used + CODE_IDLE - time.time()))
            with self.lock:
                if time.time() - self.used >= CODE_IDLE:
                    self.code = None
                    gc.collect()
                    journal("released", root=str(self.root))
                    return

    def _with_files(self) -> SimpleNamespace:
        c = self.code_index()
        if c.files is None:
            c.files = explore.file_graph(c.chunks, c.graph, self.globs)
        return c

    def warm(self) -> None:
        self.decisions()
        self.code_index()

    # ------------------------------------------------------------------ tools
    def search_code(self, query: str, budget: int) -> str:
        c = self.code_index()
        if not c.chunks:
            return f"search_code: 0 chunks — nothing is indexed under {self.root}"
        qt = retrieve.query_tokens(query, True)
        bs = c.bm25.scores(qt)
        rb, rd = retrieve.rank(bs), retrieve.rank(c.dense.scores(query))
        seed = retrieve.rrf_scores(rb, rd)
        rh = retrieve.rank(seed)
        seeds = self._gfy_seeds(c, qt, bs, rd, rh)
        ranking = c.graph.ppr(seed, {"refs"}, transit_block=True, seed_ids=seeds)
        ranking = ranking[c.is_code[ranking]]                         # code only (H8); prose has its own tool
        if self.reranker:
            head = ranking[:RERANK_TOP]
            s = self.reranker.rerank(query, [f"{x.path} {x.symbol}\n{x.text}" for x in (c.chunks[i] for i in head)])
            if s is None:
                self.reranker = None                                  # no GPU: keep the plain ranking
            else:
                ranking = np.concatenate([head[np.argsort(-s, kind="stable")], ranking[RERANK_TOP:]])
        picked = evaluate.select(ranking, c.chunks, budget)
        return self._render(picked, f"search_code: {len(picked)} chunks, ~{budget} tokens budget", c.built)

    def search_decisions(self, query: str, k: int) -> str:
        d = self.decisions()
        order = retrieve.rank(d.dense.scores(query))                  # dense only (H13)
        out, seen = [], set()
        for j in order:                                               # one best chunk per document
            c = d.chunks[j]
            if c.path not in seen:
                seen.add(c.path)
                out.append(c)
                if len(out) == k:
                    break
        out.sort(key=lambda c: c.path in self.superseded)              # stable: superseded go last
        return self._render(out, f"search_decisions: {len(out)} documents", d.built, max_chars=1600)

    def add_note(self, summary: str, body: str, kind: str, tags: list[str], target: str | None = None,
                 supersedes: list[str] | None = None) -> str:
        """Write the note and make it searchable at once (decision channel only; the code
        index picks it up at its next build)."""
        d = self.decisions()
        dest = note_root(self.root, target)
        rel = write_note(dest, summary, body, kind, tags, supersedes=supersedes)
        self.fresh.add(rel)
        self.superseded.update(supersessions(dest, [rel]))
        new = corpus.chunk_file(rel, (dest / rel).read_text(encoding="utf-8"))
        vecs = d.dense.model.encode([f"{c.path} {c.symbol}\n{c.text}" for c in new], normalize_embeddings=True)
        d.chunks = d.chunks + new
        d.dense.emb = np.vstack([d.dense.emb, vecs]) if len(d.dense.emb) else vecs
        return f"saved {dest / rel} (searchable now; commit it with your change)"

    def explain(self, name: str) -> str:
        c = self._with_files()
        heads = lambda q: chr(10).join(l for l in self.search_decisions(q, 3).splitlines() if l.startswith("### "))
        return explore.explain(c.files, c.graph, c.chunks, name, decisions=heads)

    def find_path(self, a: str, b: str) -> str:
        c = self._with_files()
        return explore.path(c.files, c.graph, c.chunks, a, b)

    def _gfy_seeds(self, c, qt, bs, rd, rh) -> list[int]:
        mx, dense5 = bs.max(), set(rd[:5].tolist())
        out, labels = [], set()
        for i in rh[:50]:
            i = int(i)
            if not (bs[i] >= 0.2 * mx or i in dense5):
                continue
            lab = c.chunks[i].symbol.split("~")[0]
            if lab and lab in labels:
                continue
            labels.add(lab); out.append(i)
        for tok in dict.fromkeys(qt):
            s = c.bm25.scores([tok])
            if s.max() > 0 and int(s.argmax()) not in out:
                out.append(int(s.argmax()))
        return out

    def _mark(self, path: str, built: float) -> str:
        """⟨deleted⟩ / ⟨stale⟩ when the file changed after the index read it: read it before relying on the chunk."""
        try:
            changed = (self.root / path).stat().st_mtime > built and path not in self.fresh
        except OSError:
            return "  ⟨deleted⟩"
        mark = f"  ⟨superseded by {self.superseded[path]}⟩" if path in self.superseded else ""
        return mark + ("  ⟨stale: file changed after indexing⟩" if changed else "")

    def _render(self, chunks: list[corpus.Chunk], header: str, built: float, max_chars: int | None = None) -> str:
        parts = [header]
        for c in chunks:
            title = f"{c.path}:{c.line}" + (f"  {c.symbol}" if c.symbol else "") + self._mark(c.path, built)
            body = c.text if max_chars is None else c.text[:max_chars]
            parts.append(f"### {title}\n{body.rstrip()}")
        return "\n\n".join(parts)


def serve(config_path: Path | None, root: Path) -> None:
    cfg = config.load(root.resolve(), config_path)
    # Read JSON-RPC from a private duplicate of stdin and point fd 0 at NUL before any work starts.
    # On Windows a thread that touches the process stdin (a DLL loading, a child `git`) blocks
    # while our main thread has a read pending on that pipe: the index never finished building.
    stdin = os.fdopen(os.dup(0), "rb")
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    sys.stdin = open(os.devnull)
    journal("start", root=str(root.resolve()), config=str(config_path) if config_path else None)
    index = Index(root.resolve(), cfg)
    worktrees: dict[Path, Index] = {}
    out = sys.stdout.buffer

    def pick(a: dict, build: bool = True) -> Index:
        """The index for the call's `root`: the server's, or a worktree's (validated by note_root,
        built on first use; the shared vector store keeps unchanged chunks)."""
        dest = note_root(index.root, a.get("root"))
        if dest == index.root:
            return index
        if dest not in worktrees and build:
            journal("start", root=str(dest), config=str(config_path) if config_path else None, worktree_of=str(index.root))
            worktrees[dest] = Index(dest, config.load(dest, config_path))
        return worktrees.get(dest, index)

    def journal_call(name, a, t0, text=None, error=None, root=None):
        try:
            args = {k: (v[:300] if isinstance(v, str) else v) for k, v in a.items() if k != "body"}
            top = [ln[4:].split()[0] for ln in (text or "").splitlines() if ln.startswith("### ")][:10]
            journal("call", root=str(root or index.root), tool=name, args=args, ms=round(1000 * (time.time() - t0)),
                    top=top, error=error)
        except Exception:
            pass                 # malformed arguments are the caller's error, not a reason to stop serving

    def send(msg: dict) -> None:
        out.write((json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8"))
        out.flush()

    for raw in stdin:
        if not raw.strip():
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError:
            continue
        rid, method, params = req.get("id"), req.get("method"), req.get("params") or {}
        if rid is None:                                               # notification
            continue
        try:
            if method == "initialize":
                result = {"protocolVersion": params.get("protocolVersion", "2025-06-18"),
                          "capabilities": {"tools": {}},
                          "serverInfo": {"name": "memlab", "version": "0.1.0"},
                          "instructions": INSTRUCTIONS}
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                name, a = params.get("name"), params.get("arguments") or {}
                t0, ix = time.time(), index
                ix = pick(a, build=name != "add_note")   # a note alone does not justify building an index
                with ix.lock:
                    if name == "search_code":
                        text = ix.search_code(a["query"], min(int(a.get("budget_tokens", 6000)), 20000))
                    elif name == "search_decisions":
                        text = ix.search_decisions(a["query"], min(int(a.get("k", 5)), 15))
                    elif name == "add_note":
                        text = ix.add_note(a["summary"], a.get("body", ""), a.get("type", "decision"),
                                           a.get("tags") or [], a.get("root"), a.get("supersedes") or None)
                    elif name == "explain":
                        text = ix.explain(a["name"])
                    elif name == "find_path":
                        text = ix.find_path(a["a"], a["b"])
                    else:
                        raise ValueError(f"unknown tool {name}")
                result = {"content": [{"type": "text", "text": text}], "isError": False}
                journal_call(name, a, t0, text, root=ix.root)
            elif method == "ping":
                result = {}
            else:
                send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"no method {method}"}})
                continue
            send({"jsonrpc": "2.0", "id": rid, "result": result})
        except Exception as e:
            if method == "tools/call":
                journal_call(params.get("name"), params.get("arguments") or {}, t0, error=f"{type(e).__name__}: {e}")
                send({"jsonrpc": "2.0", "id": rid,
                      "result": {"content": [{"type": "text", "text": f"error: {e}"}], "isError": True}})
            else:
                send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32603, "message": str(e)}})
    journal("exit", root=str(index.root))     # the client closed the session: a start without ready was not a hang
