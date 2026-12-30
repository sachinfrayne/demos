"""Find something to cook from one plain sentence.

  1. Read the sentence: rules, things to leave out, and what is left to search for (rules.py).
  2. If it is not about food, say so.
  3. If nothing is left but rules ("I'm broke until Friday"), show well-loved recipes that follow them.
  4. Otherwise search by meaning and by exact words, both under the rules, and let Qdrant fuse the lists.

Every part can be switched off, to see what it does.
"""

import threading
import time
from functools import lru_cache

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

import config
import rules

PARTS = ("meaning", "words", "rules", "without", "stop")  # everything that can be switched off
SHOW = ["title", "description", "minutes", "ingredients", "steps", "tags", "stars", "ratings", "calories", "protein", "carbs", *rules.RULES]
lock = threading.Lock()  # the models take one question at a time


def trouble(error):
    """What to do about an error from Qdrant, in plain words. None if it is some other error."""
    if isinstance(error, ResponseHandlingException):
        return f"Can't reach Qdrant at {config.QDRANT_URL}. Start it with: docker compose up -d (or podman compose up -d)"
    if isinstance(error, UnexpectedResponse) and error.status_code == 404:
        return "Qdrant is running, but the recipes are not loaded yet. Load them with: uv run recipes.py ingest"
    return None


@lru_cache
def client():
    return QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY, timeout=60)


@lru_cache
def dense():
    return TextEmbedding(config.DENSE_MODEL, cache_dir=config.MODELS)


@lru_cache
def sparse():
    return SparseTextEmbedding(config.SPARSE_MODEL, cache_dir=config.MODELS)


@lru_cache
def food():
    return rules.vocabulary(client())


def embed(texts):
    with lock:
        return [v.tolist() for v in dense().embed([config.QUERY_PREFIX + t for t in texts])]


def keywords(text):
    with lock:
        return models.SparseVector(**next(sparse().query_embed(text)).as_object())


def recipe_filter(reading, removed=(), course=None):
    must = [rules.RULES[r] for r in reading.rules if r not in removed]
    if course:
        must.append(models.FieldCondition(key="tags", match=models.MatchValue(value=course)))
    # "No coconut milk" is a recipe with both words, and "no shellfish" is any one of shrimp, crab, clams, and so on.
    leave = [models.Filter(must=[models.FieldCondition(key="contains", match=models.MatchValue(value=s)) for s in together])
             for w in reading.without if w["name"] not in removed for together in w["any"]]
    return models.Filter(must=must, must_not=leave)


def loved(reading, removed, limit):
    """The sentence has rules but names no food, so the most rated recipes that follow them are the best guess."""
    for course in dict.fromkeys([reading.course or "main-dish", None]):
        points, _ = client().scroll(config.RECIPES, scroll_filter=recipe_filter(reading, removed, course), limit=limit, with_payload=SHOW,
                                    order_by=models.OrderBy(key="ratings", direction="desc"))
        if points:
            break
    return [{**p.payload, "id": p.id, "why": {"loved": True}} for p in points]


def hybrid(text, reading, removed, parts, limit):
    """Meaning and exact words, fused by rank, with a small push for well-loved recipes and for the right meal."""
    allowed = recipe_filter(reading, removed)
    vector = embed([text])[0] if "meaning" in parts else None
    # "something with cocoa": only cocoa is worth matching exactly.
    exact = [w.lower() for w in rules.WORD.findall(text)]
    known = [w for w in dict.fromkeys(exact) if rules.stem(w) in food()["anywhere"]]
    # "I'm nursing a cold": no recipe is about "nursing", so leave that one to meaning. A short search is matched as it is.
    exact = known or ([] if len(exact) > 2 and "meaning" in parts else exact)
    words = keywords(" ".join(exact)) if exact else None
    searches = []  # (name, query, weight)
    if "meaning" in parts:
        searches.append(("meaning", vector, config.WEIGHT_MEANING))
    if "words" in parts and exact:
        searches += [("words", words, config.WEIGHT_WORDS), ("title", words, config.WEIGHT_TITLE)]
    if not searches:
        return []
    push = [models.MultExpression(mult=[config.WEIGHT_LOVED, models.Log10Expression(log10="ratings")])]
    if reading.course:
        push.append(models.MultExpression(mult=[config.WEIGHT_COURSE, models.FieldCondition(key="tags", match=models.MatchValue(value=reading.course))]))
    fused = models.QueryRequest(
        prefetch=models.Prefetch(
            prefetch=[models.Prefetch(query=q, using=name, filter=allowed, limit=config.CANDIDATES) for name, q, _ in searches],
            query=models.RrfQuery(rrf=models.Rrf(k=config.RRF_K, weights=[w for *_, w in searches])), limit=config.CANDIDATES),
        query=models.FormulaQuery(formula=models.SumExpression(sum=["$score", *push])),
        limit=limit, with_payload=SHOW, with_vector=["words"])
    # The same searches on their own, only to tell the user which of them found each recipe.
    alone = [models.QueryRequest(query=q, using=name, filter=allowed, limit=config.CANDIDATES) for name, q, _ in searches if name != "title"]
    answer, *lists = client().query_batch_points(config.RECIPES, [fused, *alone])
    ranks = {name: {p.id: i for i, p in enumerate(found.points, 1)} for name, found in zip([n for n, *_ in searches if n != "title"], lists)}
    asked = {}
    for word in exact:
        for index in keywords(word).indices:
            asked.setdefault(index, word)
    out = []
    for p in answer.points:
        has = set(p.vector["words"].indices)
        out.append({**p.payload, "id": p.id, "why": {
            "meaning": ranks.get("meaning", {}).get(p.id), "words": [w for i, w in asked.items() if i in has] if "words" in parts else []}})
    return out


def search(question, parts=PARTS, removed=(), limit=10):
    """parts: what is switched on. removed: rules or ingredients the user clicked away."""
    start = time.time()
    question = " ".join(question.split())[:300]
    reading = rules.read(client(), embed, question, food(), "rules" in parts, "without" in parts)
    out = {"question": question, "how": "hybrid", "searched_for": reading.leftover, "course": reading.course,
           "rules": {r: {k: hit[k] for k in ("words", "example", "score")} for r, hit in reading.rules.items()},
           "without": [{"words": w["words"], "name": w["name"]} for w in reading.without]}
    if "stop" in parts and not_about_food(question, reading):
        out |= {"how": "nothing", "results": []}
    elif not reading.names_food and not means_food(reading):
        out |= {"how": "loved", "results": loved(reading, removed, limit)}
    else:
        out["unknown"] = unknown(reading.leftover)
        out["results"] = hybrid(reading.leftover, reading, removed, parts, limit)
    return out | {"ms": round((time.time() - start) * 1000)}


def unknown(text):
    """Words of a short search that are in no recipe's title or ingredients, so the user knows the results are only close."""
    words = [w for w in rules.WORD.findall(text) if rules.stem(w.lower()) not in food()["plain"] and w.isalpha()]
    return [w for w in words if rules.stem(w.lower()) not in food()["known"]] if len(words) <= 2 else []


def closest(text):
    """How similar the best recipe is to a text."""
    best = client().query_points(config.RECIPES, query=embed([text])[0], using="meaning", limit=1).points
    return best[0].score if best else 0


def means_food(reading):
    """The leftover has no known food word, but may still mean some: "lasagne" is spelled "lasagna" in the recipes."""
    left = set(rules.stems(reading.leftover)) - food()["plain"] - set(rules.STEMMED_COURSES)
    return bool(left) and closest(reading.leftover) >= config.BARELY_FITS


def not_about_food(question, reading):
    """Two signs: some of the nearest examples are off topic, and no recipe comes close to the question. Either can be enough,
    unless the question is close to an example about food: "cooking relaxes me" is like no recipe."""
    if reading.off_topic >= config.OFF_TOPIC_SHARE:
        return True
    if reading.like_food >= config.LIKE_FOOD:
        return False
    if reading.rules or reading.without:
        return reading.off_topic >= config.OFF_TOPIC_HINT and not reading.names_food
    if len(question.split()) <= 2:
        return False  # "pandan" is similar to nothing here, but it is food. unknown() tells the user that no recipe has it
    score = closest(question)
    return score < config.NOTHING_FITS or (score < config.BARELY_FITS and reading.off_topic >= config.OFF_TOPIC_HINT)
