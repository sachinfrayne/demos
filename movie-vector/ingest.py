"""Step 2: load every movie into one Qdrant collection.

One collection holds three kinds of points, so one query can mix them, filter
on any field, and group the results by movie:

  kind=movie     one per movie: title and tags.       vectors: title_bm25 (sparse), tags (dense), tags_bm25 (sparse)
  kind=dialogue  one per ~150 words of subtitles.     vectors: dialogue (dense), dialogue_bm25 (sparse)
  kind=plot      one per ~150 words of the Wikipedia plot.   vectors: plot (dense)

Every point carries the movie's payload (imdb_id, title, year, genres, votes,
rating, actors, directors), with payload indexes for filtering.

Safe to rerun: movies already loaded are skipped (see data/indexed_movies.txt).
"""

import queue
import re
import threading

import numpy as np
import pandas as pd
from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models
from tqdm import tqdm

import config
from download import load_movies, read_subtitles

MOVIES_PER_BATCH = 8


def client():
    return QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY, timeout=120)


def dense_model(name=None):
    return TextEmbedding(name or config.DENSE_MODEL, providers=config.PROVIDERS)


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_dialogue(lines):
    """Whole subtitle lines, about DIALOGUE_WORDS words per chunk, with a small overlap."""
    chunks, current, words = [], [], 0
    for line in lines:
        current.append(line)
        words += len(line.split())
        if words >= config.DIALOGUE_WORDS:
            chunks.append(" ".join(current))
            current = current[-config.OVERLAP_LINES:]
            words = sum(len(x.split()) for x in current)
    if words > 20 or (current and not chunks):
        chunks.append(" ".join(current))
    return chunks[: config.PLOT_ID_OFFSET - 1]


def chunk_plot(text):
    """Whole sentences, about PLOT_WORDS words per chunk, overlapping by one sentence."""
    sentences = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    chunks, current, words = [], [], 0
    for s in sentences:
        current.append(s)
        words += len(s.split())
        if words >= config.PLOT_WORDS:
            chunks.append(" ".join(current))
            current, words = current[-1:], len(current[-1].split())
    if words > 30 or not chunks:
        chunks.append(" ".join(current))
    return chunks


def has_plot(m):
    return isinstance(m.plot, str) and m.plot.strip() != ""


def has_summary(m):
    return isinstance(getattr(m, "summary", None), str) and m.summary.strip() != ""


def has_tags(m):
    return isinstance(getattr(m, "tags", None), (list, np.ndarray)) and len(m.tags) > 0


def tag_vectors(movies, dense, sparse):
    """Per movie: its most used tags embedded together (meaning), and all of its tags as keywords."""
    tagged = [m for m in movies if has_tags(m)]
    meaning = dense.embed([", ".join(m.tags[: config.TAGS_EMBEDDED]) for m in tagged], batch_size=16)
    words = sparse.embed([", ".join(m.tags) for m in tagged], batch_size=256)
    return {m.imdb_id: {"tags": d.tolist(), "tags_bm25": s.as_object()} for m, d, s in zip(tagged, meaning, words)}


def payload(m):
    return {
        "imdb_id": m.imdb_id,
        "title": m.title,
        "year": None if pd.isna(m.year) else int(m.year),
        "genres": list(m.genres),
        "votes": int(m.votes),
        "rating": None if pd.isna(m.rating) else float(m.rating),
        "actors": list(m.actors)[: config.MAX_ACTORS],
        "directors": list(m.directors),
    }


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------

def create_collection(qdrant, name, dim, plots_only=False):
    if qdrant.collection_exists(name):
        return
    if plots_only:  # a small collection for trying another embedding model on the plots
        qdrant.create_collection(name, vectors_config={"plot": models.VectorParams(size=dim, distance=models.Distance.COSINE)})
    else:
        qdrant.create_collection(
            name,
            vectors_config={
                # Two million dialogue vectors: keep the originals on disk and an int8 copy in RAM.
                "dialogue": models.VectorParams(size=dim, distance=models.Distance.COSINE, on_disk=True),
                "plot": models.VectorParams(size=dim, distance=models.Distance.COSINE),
                "tags": models.VectorParams(size=dim, distance=models.Distance.COSINE),
            },
            sparse_vectors_config={
                "dialogue_bm25": models.SparseVectorParams(modifier=models.Modifier.IDF),
                "title_bm25": models.SparseVectorParams(modifier=models.Modifier.IDF),
                "tags_bm25": models.SparseVectorParams(modifier=models.Modifier.IDF),
            },
            quantization_config=models.ScalarQuantization(
                scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, always_ram=True)
            ),
            on_disk_payload=True,
        )
    keyword, integer = models.PayloadSchemaType.KEYWORD, models.PayloadSchemaType.INTEGER
    for field, schema in [("imdb_id", keyword), ("kind", keyword), ("genres", keyword), ("actors", keyword),
                          ("directors", keyword), ("year", integer), ("votes", integer)]:
        qdrant.create_payload_index(name, field, schema)


# ---------------------------------------------------------------------------
# Points
# ---------------------------------------------------------------------------

def movie_points(group, dense, sparse, with_dialogue=True, with_plot=True):
    """All points for a group of (movie number, movie), embedded together for speed."""
    points, texts, owners = [], [], []

    if with_dialogue:
        titles = sparse.embed([m.title for _, m in group])
        tags = tag_vectors([m for _, m in group], dense, sparse)
        for (no, m), title_vec in zip(group, titles):
            points.append(models.PointStruct(
                id=no * config.ID_STRIDE,
                vector={"title_bm25": title_vec.as_object(), **tags.get(m.imdb_id, {})},
                payload={**payload(m), "kind": "movie", "plot": m.plot if has_plot(m) else None,
                         "summary": m.summary if has_summary(m) else None,
                         "tags": list(m.tags) if has_tags(m) else None,
                         "wikipedia": m.wikipedia_link if isinstance(m.wikipedia_link, str) else None},
            ))
            for n, text in enumerate(chunk_dialogue(read_subtitles(m.imdb_id)), start=1):
                owners.append((no, m, "dialogue", n))
                texts.append(text)

    if with_plot:
        for no, m in group:
            if has_plot(m):
                for n, text in enumerate(chunk_plot(m.plot), start=1):
                    owners.append((no, m, "plot", n))
                    texts.append(text)
            # The opening paragraph of the Wikipedia article: what the movie is about, in a few lines.
            # It is searched as part of the plot, but kept apart so results can say where they matched.
            if has_summary(m):
                for n, text in enumerate(chunk_plot(m.summary), start=1):
                    owners.append((no, m, "summary", n))
                    texts.append(text)

    if not texts:
        return points
    dense_vecs = dense.embed(texts, batch_size=16)
    dialogue_texts = [t for (_, _, kind, _), t in zip(owners, texts) if kind == "dialogue"]
    sparse_vecs = iter(sparse.embed(dialogue_texts, batch_size=256)) if dialogue_texts else iter(())
    for (no, m, kind, n), text, dv in zip(owners, texts, dense_vecs):
        if kind == "dialogue":
            point_id, vector = no * config.ID_STRIDE + n, {"dialogue": dv.tolist(), "dialogue_bm25": next(sparse_vecs).as_object()}
        elif kind == "plot":
            point_id, vector = no * config.ID_STRIDE + config.PLOT_ID_OFFSET + n, {"plot": dv.tolist()}
        else:
            point_id, vector = no * config.ID_STRIDE + config.SUMMARY_ID_OFFSET + n, {"plot": dv.tolist()}
        section = {"kind": "plot", "section": kind} if kind != "dialogue" else {"kind": "dialogue"}
        points.append(models.PointStruct(id=point_id, vector=vector, payload={**payload(m), **section, "chunk": n, "text": text}))
    return points


def add_tags(collection=None, batch=256):
    """Add MovieLens tags to the movie cards of an existing collection.

    Qdrant can add a named vector to a live collection, so nothing else is re-embedded.
    """
    collection = collection or config.COLLECTION
    qdrant, dense, sparse = client(), dense_model(), SparseTextEmbedding(config.SPARSE_MODEL)
    params = qdrant.get_collection(collection).config.params
    if "tags" not in params.vectors:
        size = params.vectors["plot"].size
        qdrant.create_vector_name(collection, "tags", models.DenseVectorNameConfig(
            dense=models.DenseVectorConfig(size=size, distance=models.Distance.COSINE)))
    if "tags_bm25" not in params.sparse_vectors:
        qdrant.create_vector_name(collection, "tags_bm25", models.SparseVectorNameConfig(
            sparse=models.SparseVectorConfig(modifier=models.Modifier.IDF)))

    todo = [(no, m) for no, m in enumerate(load_movies().itertuples()) if has_tags(m)]
    for start in tqdm(range(0, len(todo), batch), desc="tags", mininterval=10):
        group = todo[start : start + batch]
        # Point ids come from the movie's position in the list: check they still line up.
        cards = {p.id: p.payload["imdb_id"] for p in qdrant.retrieve(
            collection, [no * config.ID_STRIDE for no, _ in group], with_payload=["imdb_id"])}
        assert all(cards.get(no * config.ID_STRIDE) == m.imdb_id for no, m in group), "movie list changed: ingest again"
        vectors = tag_vectors([m for _, m in group], dense, sparse)
        qdrant.update_vectors(collection, [models.PointVectors(id=no * config.ID_STRIDE, vector=vectors[m.imdb_id]) for no, m in group], wait=True)
        qdrant.batch_update_points(collection, [models.SetPayloadOperation(set_payload=models.SetPayload(
            payload={"tags": list(m.tags)}, points=[no * config.ID_STRIDE])) for no, m in group], wait=True)
    print(f"{len(todo)} movies tagged")


def run(limit=None, model=None, collection=None, plots_only=False, refresh_plots=False):
    """Load movies into Qdrant.

    plots_only: load only plot chunks, into a separate collection, for comparing models.
    refresh_plots: re-embed the plots and summaries of an existing collection (after new
    text arrives), and leave the two million dialogue points alone.
    """
    collection = collection or config.COLLECTION
    qdrant = client()
    dense, sparse = dense_model(model), SparseTextEmbedding(config.SPARSE_MODEL)
    create_collection(qdrant, collection, len(next(dense.embed(["probe"]))), plots_only)

    movies = load_movies().head(limit) if limit else load_movies()
    done_file = config.DATA / (f"indexed_{collection}_plots.txt" if refresh_plots else f"indexed_{collection}.txt")
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    todo = [(no, m) for no, m in enumerate(movies.itertuples()) if m.imdb_id not in done]
    if plots_only or refresh_plots:
        todo = [(no, m) for no, m in todo if has_plot(m) or has_summary(m)]

    # Upload in a background thread, so embedding never waits on the network.
    uploads = queue.Queue(maxsize=8)

    def uploader():
        with open(done_file, "a") as log:
            while (item := uploads.get()) is not None:
                ids, points = item
                if points:
                    qdrant.upsert(collection, points=points, wait=True)
                log.write("".join(f"{i}\n" for i in ids))
                log.flush()

    thread = threading.Thread(target=uploader)
    thread.start()
    try:
        for start in tqdm(range(0, len(todo), MOVIES_PER_BATCH), desc=f"ingest {collection}", unit="batch", mininterval=30):
            group = todo[start : start + MOVIES_PER_BATCH]
            points = movie_points(group, dense, sparse, with_dialogue=not (plots_only or refresh_plots), with_plot=True)
            if refresh_plots:  # the movie card carries the plot and summary text, for display and reranking
                qdrant.batch_update_points(collection, [models.SetPayloadOperation(set_payload=models.SetPayload(
                    payload={"plot": m.plot if has_plot(m) else None, "summary": m.summary if has_summary(m) else None},
                    points=[no * config.ID_STRIDE])) for no, m in group], wait=False)
            uploads.put(([m.imdb_id for _, m in group], points))
    finally:
        uploads.put(None)
        thread.join()
    print(qdrant.count(collection, exact=True))
