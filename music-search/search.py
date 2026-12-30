"""Find a song from a vague description.

  1. Search every kind of memory, by meaning and by keywords, each giving a ranked list of songs.
  2. Fuse the lists per song: a song that fits on its video and on its lyrics beats one that fits on either.
  3. A cross-encoder rereads the best songs, with the best passage of each kind.
  4. The two orders vote, with a small say for popularity. Listeners count once, here, and nowhere else.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import duckdb
from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models

import config
import noises
import sounds

# How much each search counts: (kind, vector) -> weight.
SIGNALS = {
    ("lyrics", "text"): 1, ("lyrics", "text_bm25"): 1,
    ("video", "text"): 1, ("video", "text_bm25"): 1,
    ("sound", "text"): 1, ("sound", "text_bm25"): 0.5,
    ("heard", "text"): 1, ("heard", "text_bm25"): 1,
    ("about", "text"): 1, ("about", "text_bm25"): 0.5,
    ("song", "title"): 1,
    ("lyrics", "sounds"): 3,  # only runs when the description contains a line that may be misheard
    ("song", "noise"): 3,  # only runs when the description contains a noise
}
PAYLOAD = ["mbid", "title", "artist", "year", "listeners", "article", "kind", "text"]


@lru_cache
def client():
    return QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY, timeout=60)


@lru_cache
def dense():
    return TextEmbedding(config.DENSE_MODEL)


@lru_cache
def sparse():
    return SparseTextEmbedding(config.SPARSE_MODEL)


@lru_cache
def reranker():
    return TextCrossEncoder(config.RERANK_MODEL)


@lru_cache(maxsize=1)
def lyrics_of():
    """Lyrics are not in Qdrant's payload, so the reranker reads them from the local file."""
    return dict(duckdb.sql(f"select mbid, lyrics from '{config.DATA}/songs.parquet' order by listeners desc limit 50000").fetchall())


def song_filter(artist=None, year_from=None, year_to=None):
    must = []
    if artist:
        must.append(models.FieldCondition(key="artist", match=models.MatchValue(value=artist)))
    if year_from or year_to:
        must.append(models.FieldCondition(key="year", range=models.Range(gte=year_from, lte=year_to)))
    return must


def vectors(q):
    """The description as meaning, keywords, and noise."""
    words = next(sparse().query_embed(q)).as_object()
    noise = noises.vector(q)
    line = None if noise else sounds.misheard_part(q)
    sound = sounds.vector(line) if line else None
    keywords = models.SparseVector(**words)
    return {"text": next(dense().embed([config.QUERY_PREFIX + q])).tolist(), "text_bm25": keywords, "title": keywords,
            "sounds": models.SparseVector(**sound) if sound else None,
            "noise": models.SparseVector(**noise) if noise else None}


def one_signal(vecs, kind, using, must=(), limit=config.CANDIDATES):
    """The best passage of each song, for one kind of memory and one vector."""
    if vecs[using] is None:
        return []
    here = models.FieldCondition(key="kind", match=models.MatchValue(value=kind))
    groups = client().query_points_groups(
        config.COLLECTION, query=vecs[using], using=using, query_filter=models.Filter(must=[here, *must]),
        group_by="mbid", group_size=1, limit=limit, with_payload=PAYLOAD).groups
    return [{**g.hits[0].payload, "point": g.hits[0].id, "similarity": g.hits[0].score} for g in groups]


def fused(q, must=(), limit=10, signals=None):
    """Weighted Reciprocal Rank Fusion per song. Each result says which kind of memory matched best."""
    signals = signals or SIGNALS
    vecs = vectors(q)
    with ThreadPoolExecutor(6) as pool:
        lists = pool.map(lambda s: one_signal(vecs, *s, must), signals)
    songs = {}
    for (kind, using), hits in zip(signals, lists):
        weight = signals[kind, using]
        for rank, hit in enumerate(hits):
            song = songs.setdefault(hit["mbid"], {**hit, "score": 0, "kinds": {}, "passages": {}, "sound_rank": None})
            points = weight / (config.RRF_K + rank)
            song["score"] += points
            song["kinds"][kind] = song["kinds"].get(kind, 0) + points
            if using in ("sounds", "noise"):
                song["sound_rank"] = rank
            if kind != "song":
                song["passages"].setdefault(kind, hit)
    return sorted(songs.values(), key=lambda s: -s["score"])[:limit]


def passage_text(song, kind, hit):
    if kind != "lyrics":
        return hit["text"]
    from ingest import ID_STRIDE, passages  # the same split as when loading, so the point id says which passage it was
    pieces = [t for k, t in passages({"lyrics": lyrics_of().get(song["mbid"], "")}, {}) if k == "lyrics"]
    n = hit["point"] % ID_STRIDE - 1
    return pieces[n] if n < len(pieces) else ""


def reranked(q, must=(), limit=10):
    first = fused(q, must, config.RERANK_POOL)
    if not first:
        return []
    pairs = [(i, f"{s['title']} by {s['artist']}. {passage_text(s, k, h)}") for i, s in enumerate(first) for k, h in s["passages"].items()]
    relevance = [float("-inf")] * len(first)
    for (i, _), score in zip(pairs, reranker().rerank(q, [t for _, t in pairs])):
        relevance[i] = max(relevance[i], score)

    def ranks(key):
        return {i: r for r, i in enumerate(sorted(range(len(first)), key=key, reverse=True))}

    by_rerank, by_listeners = ranks(lambda i: relevance[i]), ranks(lambda i: first[i]["listeners"])

    def by_sound(i):  # the reranker reads words, so it cannot judge a misheard line or a noise
        rank = first[i]["sound_rank"]
        return 0 if rank is None else config.WEIGHT_SOUND / (config.RRF_K + rank)

    def vote(i):
        return (config.WEIGHT_FIRST / (config.RRF_K + i) + config.WEIGHT_RERANK / (config.RRF_K + by_rerank[i])
                + config.WEIGHT_POPULAR / (config.RRF_K + by_listeners[i]) + by_sound(i))

    return [{**first[i], "score": vote(i)} for i in sorted(range(len(first)), key=vote, reverse=True)[:limit]]


def only(*kinds):
    return lambda q, must=(), limit=10: fused(q, must, limit, {s: w for s, w in SIGNALS.items() if s[0] in kinds})


def misheard(q, must=(), limit=10):
    return fused(q, must, limit, {("lyrics", "sounds"): 1})


METHODS = {"misheard": misheard, **{kind: only(kind) for kind in config.KINDS}, "title_noise": only("song"), "fused": fused, "reranked": reranked}
