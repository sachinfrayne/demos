"""The page: one text box. Run it with `uv run movie.py serve`, then open http://localhost:8091.

It uses the same searches as the command line (search.py), and adds which signals found each movie.
"""

import errno
import json
import re
import threading
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from qdrant_client import models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

import config
import search

HERE = Path(__file__).resolve().parent
SHOWN = ["reranked", "popular", "hybrid", "dialogue", "dialogue_keywords", "plot", "title", "tags", "tag_keywords"]
SIGNALS = ["dialogue", "dialogue_keywords", "plot", "title", "tags", "tag_keywords"]  # the order of search.prefetches()
lock = threading.Lock()  # the models take one question at a time


def trouble(error):
    """What to do about an error from Qdrant, in plain words. None if it is some other error."""
    if isinstance(error, ResponseHandlingException):
        return f"Can't reach Qdrant at {config.QDRANT_URL}. Start it with: docker compose up -d (or podman compose up -d)"
    if isinstance(error, UnexpectedResponse) and error.status_code == 404:
        return "Qdrant is running, but the movies are not loaded yet. Load them with: uv run movie.py ingest"
    return None


@lru_cache
def options():
    """What the page needs before the first search: how many movies there are, and the genres and names to filter by."""
    def common(key, limit):
        return [h.value for h in search.client().facet(config.COLLECTION, key=key, limit=limit).hits]

    return {"count": search.client().count(config.COLLECTION, count_filter=search.only("movie")).count,
            "genres": sorted(set(common("genres", 40)) - {"Adult", "News", "Reality-TV"}), "actors": common("actors", 3000), "directors": common("directors", 1500)}


def excerpt(text, question, size=220):
    """The part of a passage that shares the most words with the question."""
    text = " ".join((text or "").split())
    if len(text) <= size:
        return text
    asked = {w for w in re.findall(r"\w+", question.lower()) if len(w) > 3}
    starts = [0] + [m.end() for m in re.finditer(r"[.!?]\s+", text)]
    best = max(starts, key=lambda s: len(asked & set(re.findall(r"\w+", text[s:s + size].lower()))))
    cut = text[best:best + size]
    return ("…" if best else "") + (cut.rsplit(" ", 1)[0] + "…" if best + size < len(text) else cut)


def found_by(question, flt):
    """For each signal, the place of every movie it found: {"plot": {"tt0109830": 1}}. One request with six searches."""
    requests = [models.QueryRequest(query=p.query, using=p.using, filter=p.filter, limit=p.limit, params=p.params, with_payload=["imdb_id"])
                for p in search.prefetches(question, flt)]
    places = {}
    for name, answer in zip(SIGNALS, search.client().query_batch_points(config.COLLECTION, requests)):
        ids = dict.fromkeys(p.payload["imdb_id"] for p in answer.points)
        places[name] = {movie: place for place, movie in enumerate(ids, 1)}
    return places


def cards(hits):
    """The movie card of each hit: genres, votes, and people."""
    ids = [h["id"] // config.ID_STRIDE * config.ID_STRIDE for h in hits]
    found = search.client().retrieve(config.COLLECTION, ids, with_payload=["genres", "votes", "rating", "actors", "directors", "tags"])
    by_id = {p.id: p.payload for p in found}
    return [by_id.get(i, {}) for i in ids]


def answer(asked):
    """One question from the page. `like` is an IMDb id: movies like that one, instead of a search."""
    start = time.time()
    question = " ".join(str(asked.get("question", "")).split())[:300]
    year = {k: int(asked[k]) if str(asked.get(k) or "").isdigit() else None for k in ("year_from", "year_to")}
    flt = search.movie_filter(asked.get("genre") or None, year["year_from"], year["year_to"], asked.get("actor") or None, asked.get("director") or None)
    method = asked.get("method") if asked.get("method") in SHOWN else "reranked"
    with lock:
        if asked.get("like"):
            hits, places = search.more_like([str(asked["like"])], flt=flt), {}
        elif question:
            hits, places = search.METHODS[method](question, flt=flt), found_by(question, flt)
        else:
            hits, places = [], {}
    used = {"reranked": SIGNALS, "popular": SIGNALS, "hybrid": SIGNALS}.get(method, [method])
    results = []
    for hit, card in zip(hits, cards(hits) if hits else []):
        results.append({"imdb_id": hit["imdb_id"], "title": hit["title"], "year": hit.get("year"), "kind": hit.get("section") or hit["kind"],
                        "text": excerpt(hit.get("text"), question), "tags": (card.get("tags") or [])[:8], "genres": card.get("genres") or [],
                        "votes": card.get("votes", 0), "rating": card.get("rating"), "actors": (card.get("actors") or [])[:4], "directors": card.get("directors") or [],
                        "found": {name: places[name][hit["imdb_id"]] for name in used if hit["imdb_id"] in places.get(name, {})}})
    return {"question": question, "results": results, "ms": round((time.time() - start) * 1000)}


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, kind, body):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, make):
        try:
            status, value = 200, make()
        except Exception as error:  # the page shows it, instead of an empty list
            status, value = 503 if trouble(error) else 500, {"error": trouble(error) or f"{type(error).__name__}: {error}"}
        self.reply(status, "application/json", json.dumps(value).encode())

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            self.reply(200, "text/html; charset=utf-8", (HERE / "page.html").read_bytes())
        elif path == "/options":
            self.send_json(options)
        else:
            self.reply(404, "text/plain", b"Not found")

    def do_POST(self):
        body = self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 10_000))
        self.send_json(lambda: answer(json.loads(body)))

    def log_message(self, *_):
        pass


def run():
    try:
        server = ThreadingHTTPServer(("127.0.0.1", config.PORT), Handler)
    except OSError as error:
        if error.errno != errno.EADDRINUSE:
            raise
        raise SystemExit(f"Port {config.PORT} is already in use. The page may be running already: open http://localhost:{config.PORT}\n"
                         "To use another port: PORT=8095 uv run movie.py serve") from None
    try:
        answer({"question": "warm up"})  # load the models before the first question
    except Exception as error:
        if not trouble(error):
            raise
        raise SystemExit(trouble(error)) from None
    print(f"Open http://localhost:{config.PORT}  (Ctrl+C stops it)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
