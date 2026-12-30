"""Load the songs into one Qdrant collection.

One collection holds two kinds of points, all carrying the song's payload (mbid, title, artist, year, listeners):

  song card   one per song.                          vectors: title (keywords), noise (sung syllables, see noises.py)
  passages    lyrics and the Wikipedia article,      vectors: text (meaning), text_bm25 (keywords), and for lyrics
              about 100 words each, labelled with            sounds (how they are pronounced, see sounds.py)
              kind = lyrics, video, sound, heard, or about

Lyrics are searched but never stored in the payload, so no result can show them.
"""

import json
import re

import duckdb
from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models
from tqdm import tqdm

import config
import noises
import sounds
from wikipedia import ARTICLES, MISHEARD

ID_STRIDE = 1000  # point ids: song number * 1000 + n; n = 0 is the song card


def chunk(pieces, size):
    """Whole lines or sentences, about `size` words per chunk, each starting with the last piece of the one before."""
    chunks, current, words = [], [], 0
    for piece in pieces:
        current.append(piece)
        words += len(piece.split())
        if words >= size:
            chunks.append(" ".join(current))
            current, words = current[-1:], 0
    if words > 15 or not chunks:
        chunks.append(" ".join(current))
    return chunks


def passages(song, article):
    """(kind, text) for everything we know about a song."""
    lines = [line.strip() for line in song["lyrics"].splitlines() if line.strip()]
    for text in dict.fromkeys(chunk(lines, config.LYRICS_WORDS)):  # a repeated chorus counts once
        yield "lyrics", text
    for kind in config.KINDS[1:]:
        if article.get(kind):
            for text in chunk(re.split(r"(?<=[.!?])\s+", article[kind]), config.ARTICLE_WORDS):
                yield kind, text


def create_collection(qdrant, dim):
    if qdrant.collection_exists(config.COLLECTION):
        qdrant.delete_collection(config.COLLECTION)
    idf = models.SparseVectorParams(modifier=models.Modifier.IDF)
    qdrant.create_collection(
        config.COLLECTION,
        vectors_config={"text": models.VectorParams(size=dim, distance=models.Distance.COSINE)},
        sparse_vectors_config={"text_bm25": idf, "title": idf, "sounds": idf, "noise": models.SparseVectorParams()},
    )
    for field, schema in [("mbid", "keyword"), ("kind", "keyword"), ("artist", "keyword"), ("year", "integer"), ("listeners", "integer")]:
        qdrant.create_payload_index(config.COLLECTION, field, schema)


def run(limit):
    songs = duckdb.sql(f"""select mbid, title, artist, album, year, listeners, lyrics from '{config.DATA}/songs.parquet'
                           qualify row_number() over (order by listeners desc, plays desc, mbid) <= {limit}
                               or (title, artist) in (select (song, artist) from '{MISHEARD}')
                           order by listeners desc, plays desc, mbid""")
    songs = [dict(zip(songs.columns, row)) for row in songs.fetchall()]
    articles = {a["mbid"]: a for a in map(json.loads, ARTICLES.open())}
    dense = TextEmbedding(config.DENSE_MODEL, providers=config.PROVIDERS)
    sparse = SparseTextEmbedding(config.SPARSE_MODEL)
    qdrant = QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY, timeout=120)
    create_collection(qdrant, len(next(iter(dense.embed(["size"])))))

    total = 0
    for start in tqdm(range(0, len(songs), 50), desc="ingest", unit=" x50 songs"):
        group, points, texts, owners, sound_vectors = songs[start:start + 50], [], [], [], {}
        titles = sparse.embed([f"{s['title']} {s['artist']}" for s in group])
        for no, (s, title) in enumerate(zip(group, titles), start=start):
            article = articles.get(s["mbid"], {})
            payload = {k: s[k] for k in ("mbid", "title", "artist", "album", "year", "listeners")} | {"article": article.get("article")}
            vector = {"title": title.as_object()}
            if noise := noises.vector(s["lyrics"]):
                vector["noise"] = noise
            points.append(models.PointStruct(id=no * ID_STRIDE, vector=vector, payload={**payload, "kind": "song"}))
            for n, (kind, text) in enumerate(passages(s, article), start=1):
                owners.append((no * ID_STRIDE + n, {**payload, "kind": kind} | ({} if kind == "lyrics" else {"text": text})))
                texts.append(text)
                if kind == "lyrics":
                    sound_vectors[no * ID_STRIDE + n] = sounds.vector(text)
        for (id_, payload), d, b in zip(owners, dense.embed(texts, batch_size=16), sparse.embed(texts, batch_size=256)):
            vector = {"text": d.tolist(), "text_bm25": b.as_object()}
            if sound := sound_vectors.get(id_):
                vector["sounds"] = sound
            points.append(models.PointStruct(id=id_, vector=vector, payload=payload))
        qdrant.upload_points(config.COLLECTION, points, batch_size=256, wait=True)
        total += len(points)
    print(f"{len(songs):,} songs, {total:,} points in `{config.COLLECTION}`")
