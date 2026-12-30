"""Step 2: load the recipes and the example sentences into Qdrant.

recipes    one point per recipe: `meaning` (dense vector), `words` and `title` (BM25 keywords), and the labels as payload
examples   one point per sentence in examples.json, labelled with the rules it means
"""

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models
from tqdm import tqdm

import config
import labels
import rules

SIZE = models.VectorParams(size=384, distance=models.Distance.COSINE)
YES_NO = ["vegetarian", "vegan", "nut_free", "gluten_free", "dairy_free", "low_carb", "light", "high_protein", "cheap",
          "kid_friendly", "spicy", "mild", "hot"]


def connect():
    return QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY, timeout=120)


def for_meaning(r):
    """What the embedding model reads, kept short because its length decides how long loading takes. The tags carry what a cook knows: winter, comfort food, kid friendly."""
    tags = ", ".join(t.replace("-", " ") for t in r["tags"])
    return f"{r['title']}. {r['description'][:300]} {tags[:250]}. Made with {', '.join(r['ingredients'])[:150]}."


def for_words(r):
    """What exact words are matched against."""
    return f"{r['title']}. {', '.join(r['ingredients'])}. {r['description']} {' '.join(t.replace('-', ' ') for t in r['tags'])}"


def payload(r):
    """The recipe, plus stems that filters and the food vocabulary use: "mushroom" for "fresh mushrooms"."""
    title = rules.stems(r["title"])
    return {**r, "contains": sorted({s for i in r["ingredients"] for s in rules.stems(i)} | set(title)),
            "ingredient_heads": sorted({s[-1] for i in r["ingredients"] if (s := rules.stems(i))}), "dish": title[-1] if title else None}


def load_examples(client):
    model = TextEmbedding(config.DENSE_MODEL, cache_dir=config.MODELS)
    examples = rules.load_examples()
    client.delete_collection(config.EXAMPLES)
    client.create_collection(config.EXAMPLES, vectors_config=SIZE)
    vectors = model.embed([config.QUERY_PREFIX + e["text"] for e in examples])
    client.upsert(config.EXAMPLES, [models.PointStruct(id=i, vector=v.tolist(), payload=e) for i, (e, v) in enumerate(zip(examples, vectors))], wait=True)
    print(f"{len(examples):,} example sentences")


def load_recipes(client, limit=None):
    recipes = [labels.recipe(row) for row in labels.rows(limit)]
    recipes.sort(key=lambda r: len(for_meaning(r)))  # texts of the same length embed faster together
    dense = TextEmbedding(config.DENSE_MODEL, cache_dir=config.MODELS)
    sparse = SparseTextEmbedding(config.SPARSE_MODEL, cache_dir=config.MODELS)
    client.delete_collection(config.RECIPES)
    idf = models.SparseVectorParams(modifier=models.Modifier.IDF)
    client.create_collection(config.RECIPES, vectors_config={"meaning": SIZE}, sparse_vectors_config={"words": idf, "title": idf})
    kinds = {**dict.fromkeys(YES_NO, "bool"), **dict.fromkeys(["minutes", "ratings"], "integer"),
             **dict.fromkeys(["tags", "contains", "ingredient_heads", "dish"], "keyword")}
    for name, kind in kinds.items():
        client.create_payload_index(config.RECIPES, name, kind)
    for at in tqdm(range(0, len(recipes), 512), desc="recipes", unit=" x512"):
        group = recipes[at:at + 512]
        vectors = zip(dense.embed([for_meaning(r) for r in group], batch_size=8), sparse.embed([for_words(r) for r in group]),
                      sparse.embed([r["title"] for r in group]))
        client.upsert(config.RECIPES, [models.PointStruct(id=r["id"], payload=payload(r), vector={
            "meaning": d.tolist(), "words": w.as_object(), "title": t.as_object()}) for r, (d, w, t) in zip(group, vectors)])
    print(f"{len(recipes):,} recipes")


def load_labels(client):
    """Work out the labels again for the recipes that are already loaded. No embedding, so it takes about a minute."""
    loaded = client.count(config.RECIPES).count
    recipes = [labels.recipe(row) for row in labels.rows(loaded)]
    client.create_payload_index(config.RECIPES, "mild", "bool")
    for at in tqdm(range(0, len(recipes), 512), desc="labels", unit=" x512"):
        client.batch_update_points(config.RECIPES, [models.OverwritePayloadOperation(overwrite_payload=models.SetPayload(payload=payload(r), points=[r["id"]]))
                                                    for r in recipes[at:at + 512]])
    print(f"{len(recipes):,} recipes labelled again")


def run(limit=None, only_examples=False, only_labels=False):
    client = connect()
    if only_labels:
        return load_labels(client)
    load_examples(client)
    if not only_examples:
        load_recipes(client, limit)
