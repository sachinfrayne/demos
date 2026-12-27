"""Step 3: search. Each step of the story is one function, from plain vector search
to a reranked hybrid query.

Every function takes a sentence and returns one result per movie, best first:
    {"imdb_id", "title", "year", "score", "kind", "text"}
where kind and text say which point matched: a line of dialogue, a part of the plot, or the movie card (its title or its tags).
"""

from functools import lru_cache

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models

import config

PAYLOAD = ["imdb_id", "title", "year", "kind", "section", "text", "tags", "votes"]
PARAMS = models.SearchParams(hnsw_ef=config.HNSW_EF)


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
    return TextCrossEncoder(config.RERANK_MODEL, providers=config.PROVIDERS)


def embed(sentence):
    """The sentence as a dense vector (meaning) and a sparse BM25 vector (keywords)."""
    prefix = config.QUERY_PREFIXES.get(config.DENSE_MODEL, "")
    dense_vec = next(dense().embed([prefix + sentence])).tolist()
    sparse_vec = models.SparseVector(**next(sparse().query_embed(sentence)).as_object())
    return dense_vec, sparse_vec


# ---------------------------------------------------------------------------
# Filters: the questions vectors cannot answer
# ---------------------------------------------------------------------------

def movie_filter(genre=None, year_from=None, year_to=None, actor=None, director=None):
    """Hard limits from the movie's payload, e.g. animated films from 2000 to 2005."""
    must = []
    if genre:
        must.append(models.FieldCondition(key="genres", match=models.MatchValue(value=genre)))
    if year_from or year_to:
        must.append(models.FieldCondition(key="year", range=models.Range(gte=year_from, lte=year_to)))
    if actor:
        must.append(models.FieldCondition(key="actors", match=models.MatchValue(value=actor)))
    if director:
        must.append(models.FieldCondition(key="directors", match=models.MatchValue(value=director)))
    return models.Filter(must=must) if must else None


def only(kind, flt=None):
    must = [models.FieldCondition(key="kind", match=models.MatchValue(value=kind))]
    return models.Filter(must=must + (flt.must if flt else []))


def grouped(query, using=None, prefetch=None, flt=None, limit=10):
    """Run a query and keep the best point of each movie."""
    res = client().query_points_groups(
        config.COLLECTION,
        query=query,
        using=using,
        prefetch=prefetch,
        query_filter=flt,
        group_by="imdb_id",
        group_size=1,
        limit=limit,
        search_params=PARAMS,
        with_payload=PAYLOAD,
    )
    return [{**g.hits[0].payload, "id": g.hits[0].id, "score": g.hits[0].score} for g in res.groups]


# ---------------------------------------------------------------------------
# One signal at a time
# ---------------------------------------------------------------------------

def dialogue(q, flt=None, limit=10):
    """Meaning only, over what the characters say."""
    dense_vec, _ = embed(q)
    return grouped(dense_vec, using="dialogue", flt=only("dialogue", flt), limit=limit)


def dialogue_keywords(q, flt=None, limit=10):
    """Keywords only (BM25), over what the characters say."""
    _, sparse_vec = embed(q)
    return grouped(sparse_vec, using="dialogue_bm25", flt=only("dialogue", flt), limit=limit)


def plot(q, flt=None, limit=10):
    """Meaning only, over the Wikipedia plot."""
    dense_vec, _ = embed(q)
    return grouped(dense_vec, using="plot", flt=only("plot", flt), limit=limit)


def title(q, flt=None, limit=10):
    """Keywords only, over the title."""
    _, sparse_vec = embed(q)
    return grouped(sparse_vec, using="title_bm25", flt=only("movie", flt), limit=limit)


def tags(q, flt=None, limit=10):
    """Meaning only, over the tags people gave the movie on MovieLens."""
    dense_vec, _ = embed(q)
    return grouped(dense_vec, using="tags", flt=only("movie", flt), limit=limit)


def tag_keywords(q, flt=None, limit=10):
    """Keywords only (BM25), over the tags."""
    _, sparse_vec = embed(q)
    return grouped(sparse_vec, using="tags_bm25", flt=only("movie", flt), limit=limit)


# ---------------------------------------------------------------------------
# Hybrid: all six signals in one query
# ---------------------------------------------------------------------------

def prefetches(q, flt=None):
    dense_vec, sparse_vec = embed(q)
    signals = [
        (dense_vec, "dialogue", "dialogue"),
        (sparse_vec, "dialogue_bm25", "dialogue"),
        (dense_vec, "plot", "plot"),
        (sparse_vec, "title_bm25", "movie"),
        (dense_vec, "tags", "movie"),
        (sparse_vec, "tags_bm25", "movie"),
    ]
    return [
        models.Prefetch(query=vec, using=using, filter=only(kind, flt), limit=config.CANDIDATES, params=PARAMS)
        for vec, using, kind in signals
    ]


def fusion():
    """Weighted Reciprocal Rank Fusion: each signal's rank counts, some signals count more."""
    return models.RrfQuery(rrf=models.Rrf(weights=config.FUSION_WEIGHTS))


def hybrid(q, flt=None, limit=10):
    """Dialogue and tags (meaning and keywords), plot, and title, fused into one ranking."""
    return grouped(fusion(), prefetch=prefetches(q, flt), limit=limit)


def popular(q, flt=None, limit=10, weight=None):
    """Hybrid, nudged toward movies many people saw.

    People mostly half-remember well-known films, so the fused score is
    multiplied by log10(IMDb votes) ** weight. With weight 0 this is plain hybrid.
    """
    fused = models.Prefetch(prefetch=prefetches(q, flt), query=fusion(), limit=4 * config.CANDIDATES)
    return grouped(popularity_boost(weight), prefetch=[fused], limit=limit)


def console_request(q, limit=10):
    """The `popular` search as one request for the Qdrant console (localhost:6333/dashboard).

    Qdrant does all the work in one call: six searches, weighted RRF, the popularity formula,
    one result per movie. The meaning vectors are written out as numbers, since the console
    cannot embed text; the keyword vectors are made by Qdrant itself from the text.
    """
    dense_vec, _ = embed(q)
    dense = [round(x, 5) for x in dense_vec]
    keywords = {"text": q, "model": "qdrant/bm25"}

    def signal(vector, using, kind):
        return {"query": vector, "using": using, "limit": config.CANDIDATES,
                "filter": {"must": [{"key": "kind", "match": {"value": kind}}]}}

    return {
        "prefetch": [{
            "prefetch": [
                signal(dense, "dialogue", "dialogue"),
                signal(keywords, "dialogue_bm25", "dialogue"),
                signal(dense, "plot", "plot"),
                signal(keywords, "title_bm25", "movie"),
                signal(dense, "tags", "movie"),
                signal(keywords, "tags_bm25", "movie"),
            ],
            "query": {"rrf": {"weights": config.FUSION_WEIGHTS}},
            "limit": 4 * config.CANDIDATES,
        }],
        "query": {
            "formula": {"mult": ["$score", {"pow": {"base": {"log10": {"sum": ["votes", 10]}}, "exponent": config.POPULARITY}}]},
            "defaults": {"votes": 0},
        },
        "params": {"hnsw_ef": config.HNSW_EF},
        "group_by": "imdb_id",
        "group_size": 1,
        "limit": limit,
        "with_payload": ["title", "year", "kind", "section", "text", "tags"],
    }


def popularity_boost(weight=None):
    """score * log10(votes + 10) ** weight: a gentle push toward movies many people saw."""
    weight = config.POPULARITY if weight is None else weight
    boost = models.PowExpression(pow=models.PowParams(
        base=models.Log10Expression(log10=models.SumExpression(sum=["votes", 10])), exponent=weight))
    return models.FormulaQuery(formula=models.MultExpression(mult=["$score", boost]), defaults={"votes": 0})


# ---------------------------------------------------------------------------
# Rerank: a second, slower model rereads the top results
# ---------------------------------------------------------------------------

def plot_popular(q, flt=None, limit=10, weight=1):
    """Plot meaning only, with a light popularity nudge (cosine scores need a lighter touch than fused ones)."""
    dense_vec, _ = embed(q)
    similar = models.Prefetch(query=dense_vec, using="plot", filter=only("plot", flt), limit=4 * config.CANDIDATES, params=PARAMS)
    return grouped(popularity_boost(weight), prefetch=[similar], limit=limit)


def movie_cards(hits):
    """The movie card of each hit: title, Wikipedia summary and plot, for the reranker to read."""
    ids = [h["id"] // config.ID_STRIDE * config.ID_STRIDE for h in hits]
    cards = {p.id: p.payload for p in client().retrieve(config.COLLECTION, ids, with_payload=["summary", "plot"])}
    return [cards.get(i, {}) for i in ids]


def rerank_text(hit, card):
    about = card.get("summary") or card.get("plot") or ""
    matched = hit.get("text") or ", ".join((hit.get("tags") or [])[: config.TAGS_EMBEDDED])
    return f"{hit['title']} ({hit.get('year')}). {about[:1000]} {matched}"[:2000]


def reranked(q, flt=None, limit=10):
    """Find candidates two ways, let a cross-encoder reread them, and blend its order with the first.

    1. Candidates: the hybrid search and the plot search each bring their best RERANK_POOL movies.
    2. A cross-encoder reads the query next to each movie's title, Wikipedia summary and best matching
       passage, and scores how well they answer each other. It is slower but reads both together.
    3. The reranker reads literally and knows nothing about which movies people have seen. So three
       orders vote, with Reciprocal Rank Fusion again: the reranker's, the first searches', and
       the candidates sorted by IMDb votes. People mostly half-remember famous films.
    """
    first = []
    seen = {}
    for pair in zip(popular(q, flt, limit=config.RERANK_POOL), plot_popular(q, flt, limit=config.RERANK_POOL)):
        for hit in pair:
            if hit["imdb_id"] not in seen:
                seen[hit["imdb_id"]] = len(first)
                first.append(hit)
            elif not first[seen[hit["imdb_id"]]].get("text"):  # matched on its card: a passage says more
                first[seen[hit["imdb_id"]]] = hit
    cards = movie_cards(first)
    scores = list(reranker().rerank(q, [rerank_text(h, c) for h, c in zip(first, cards)]))
    by_rerank = sorted(range(len(first)), key=lambda i: -scores[i])
    rerank_rank = {i: r for r, i in enumerate(by_rerank)}
    by_votes = sorted(range(len(first)), key=lambda i: -first[i]["votes"])
    votes_rank = {i: r for r, i in enumerate(by_votes)}
    k, w = config.RERANK_BLEND_K, config.RERANK_POPULARITY

    def blend(i):
        return 1 / (k + rerank_rank[i]) + 1 / (k + i) + w / (k + votes_rank[i])

    return [{**first[i], "score": blend(i)} for i in sorted(range(len(first)), key=blend, reverse=True)[:limit]]


# ---------------------------------------------------------------------------
# Recommend: from search to "more like this"
# ---------------------------------------------------------------------------

def find_movie(name):
    """An IMDb id, or the movie with this title: the exact title (case ignored) if one is among
    the best title matches, else the best match. Among equal titles, the most voted wins."""
    if name.startswith("tt") and name[2:].isdigit():
        return name
    _, sparse_vec = embed(name)
    cards = client().query_points(config.COLLECTION, query=sparse_vec, using="title_bm25", query_filter=only("movie"),
                                  limit=50, with_payload=["imdb_id", "title", "votes"]).points
    if not cards:
        raise SystemExit(f"no movie titled {name!r}")
    exact = [c for c in cards if c.payload["title"].lower() == name.lower()]
    return max(exact, key=lambda c: c.payload["votes"]).payload["imdb_id"] if exact else cards[0].payload["imdb_id"]


def more_like(imdb_ids, kind="plot", flt=None, limit=10, pool=100):
    """Movies whose plot (or dialogue) is like the movies a user liked.

    Every chunk of the liked movies becomes a positive example, averaged into one
    query vector. Similarity scores between whole movies sit in a narrow band, so
    a popularity boost over everything would pick the same famous films for any
    input. Instead, keep the `pool` most similar chunks first, then nudge those
    toward well-known movies.
    """
    liked = models.FieldCondition(key="imdb_id", match=models.MatchAny(any=imdb_ids))
    examples, _ = client().scroll(config.COLLECTION, scroll_filter=only(kind, models.Filter(must=[liked])), limit=5000)
    search_filter = only(kind, flt)
    search_filter.must_not = [liked]
    recommend = models.RecommendQuery(recommend=models.RecommendInput(
        positive=[p.id for p in examples], strategy=models.RecommendStrategy.AVERAGE_VECTOR))
    similar = models.Prefetch(query=recommend, using=kind, filter=search_filter, limit=pool, params=PARAMS)
    return grouped(popularity_boost(), prefetch=[similar], limit=limit)


METHODS = {
    "dialogue": dialogue,
    "dialogue_keywords": dialogue_keywords,
    "plot": plot,
    "title": title,
    "tags": tags,
    "tag_keywords": tag_keywords,
    "hybrid": hybrid,
    "popular": popular,
    "reranked": reranked,
}
