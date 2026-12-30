"""Step 4: measure. Score every search method against a judgment list.

judgments.json holds vague descriptions and the one movie each should find.
With one right answer per query, we report:
  hit@1   the right movie comes first
  hit@10  the right movie is in the top 10
  MRR     the mean of 1/rank (0 when it is not in the top 10)
"""

import json
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import models

import config
import search

HERE = Path(__file__).resolve().parent
JUDGMENTS = json.loads((HERE / "judgments.json").read_text())   # used to choose the settings
HOLDOUT = json.loads((HERE / "holdout.json").read_text())       # kept aside, to check the settings on new queries


def rank_of(results, imdb_id):
    """Position of the right movie, counting from 1. A judgment may accept several movies."""
    right = set(imdb_id) if isinstance(imdb_id, list) else {imdb_id}
    return next((i for i, r in enumerate(results, 1) if r["imdb_id"] in right), None)


def score(ranks):
    n = len(ranks)
    return {
        "hit@1": sum(r == 1 for r in ranks) / n,
        "hit@10": sum(r is not None for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
        "ranks": ranks,
    }


def print_table(table, title="method"):
    width = max(len(title), *(len(k) for k in table)) + 2
    print(f"{title:<{width}} {'hit@1':>6} {'hit@10':>7} {'MRR':>6}")
    for name, s in table.items():
        print(f"{name:<{width}} {s['hit@1']:>6.2f} {s['hit@10']:>7.2f} {s['mrr']:>6.2f}")


def print_detail(table, judgments):
    print(f"\n{'query':<60} " + " ".join(f"{m[:9]:>9}" for m in table))
    for i, j in enumerate(judgments):
        cells = " ".join(f"{table[m]['ranks'][i] or '-':>9}" for m in table)
        print(f"{j['query'][:58]:<60} {cells}")


def run(methods=None, detail=False, out=None, holdout=False):
    judgments = HOLDOUT if holdout else JUDGMENTS
    table = {}
    for name in methods or list(search.METHODS):
        table[name] = score([rank_of(search.METHODS[name](j["query"]), j["imdb_id"]) for j in judgments])
    print_table(table)
    if detail:
        print_detail(table, judgments)
    if out:
        Path(out).write_text(json.dumps(table, indent=2))
    return table


# ---------------------------------------------------------------------------
# Bring your own embeddings: compare models on plot search
# ---------------------------------------------------------------------------
# Re-embedding two million dialogue chunks with a big model takes a day on a
# laptop; the 29,781 plots take about an hour. So models are compared on plot
# search: same chunks, same judgments, only the model changes.
#   uv run movie.py ingest --plots-only --model mixedbread-ai/mxbai-embed-large-v1 --collection plots_mxbai_large

MODEL_RUNS = [
    ("BAAI/bge-small-en-v1.5", config.COLLECTION),
    ("mixedbread-ai/mxbai-embed-large-v1", "plots_mxbai_large"),
]


def plot_search(model, collection, query, weight, limit=10):
    vec = next(model.embed([config.QUERY_PREFIXES.get(model.model_name, "") + query])).tolist()
    plots = search.only("plot")
    if weight:
        boost = models.PowExpression(pow=models.PowParams(
            base=models.Log10Expression(log10=models.SumExpression(sum=["votes", 10])), exponent=weight))
        args = dict(
            query=models.FormulaQuery(formula=models.MultExpression(mult=["$score", boost]), defaults={"votes": 0}),
            prefetch=[models.Prefetch(query=vec, using="plot", filter=plots, limit=500, params=search.PARAMS)],
        )
    else:
        args = dict(query=vec, using="plot", query_filter=plots, search_params=search.PARAMS)
    res = search.client().query_points_groups(collection, group_by="imdb_id", group_size=1, limit=limit,
                                              with_payload=["imdb_id"], **args)
    return [g.hits[0].payload for g in res.groups]


def compare_models(out=None):
    table = {}
    for name, collection in MODEL_RUNS:
        if not search.client().collection_exists(collection):
            print(f"skipping {name}: no collection {collection}")
            continue
        model = TextEmbedding(name, providers=config.PROVIDERS)
        for weight in (0, config.POPULARITY):
            label = name.split("/")[-1] + (" + popularity" if weight else "")
            table[label] = score([rank_of(plot_search(model, collection, j["query"], weight), j["imdb_id"]) for j in JUDGMENTS])
    print_table(table, "plot search")
    if out:
        Path(out).write_text(json.dumps(table, indent=2))
    return table
