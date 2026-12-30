"""Movie Search command line. Run it with uv from this folder:

    uv run movie.py download                 get the movie list, plots, tags, and subtitles
    uv run movie.py ingest                   load everything into Qdrant
    uv run movie.py serve                    open the page on http://localhost:8091
    uv run movie.py search "a sentence"      find movies
    uv run movie.py like "The Mask"          more movies like this one
    uv run movie.py evaluate                 score every search method
    uv run movie.py query "a sentence"       print the search for the Qdrant console
    uv run movie.py compare-models           compare embedding models on plot search
"""

import argparse
import re

import config

# The search methods, mildest first. Kept as names here so `download` does not load any model.
METHODS = ["dialogue", "dialogue_keywords", "plot", "title", "tags", "tag_keywords", "hybrid", "popular", "reranked"]


def show(results):
    for i, r in enumerate(results, 1):
        snippet = " ".join((r.get("text") or ", ".join(r.get("tags") or [])).split())[:110]
        print(f"{i:2}. {r['title']} ({r.get('year') or '?'})  {r['score']:.3f}  [{r.get('section') or r['kind']}] {snippet}")


def main():
    ap = argparse.ArgumentParser(prog="movie.py", description="Find a movie from a vague memory, with Qdrant.")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="get the movie list, plots, and subtitles")
    p.add_argument("--limit", type=int, help="only the N most popular movies")

    p = sub.add_parser("ingest", help="load movies into Qdrant")
    p.add_argument("--limit", type=int, help="only the N most popular movies")
    p.add_argument("--model", help=f"dense embedding model (default {config.DENSE_MODEL})")
    p.add_argument("--collection", help=f"collection name (default {config.COLLECTION})")
    p.add_argument("--plots-only", action="store_true", help="only plot chunks, for comparing models")
    p.add_argument("--refresh-plots", action="store_true", help="re-embed plots and summaries in an existing collection")
    p.add_argument("--add-tags", action="store_true", help="add MovieLens tags to an existing collection")

    sub.add_parser("serve", help="open the web page")

    filters = argparse.ArgumentParser(add_help=False)
    filters.add_argument("--genre", help="e.g. Animation, Horror, Comedy")
    filters.add_argument("--year-from", type=int)
    filters.add_argument("--year-to", type=int)
    filters.add_argument("--actor", help="exact name, e.g. 'Jim Carrey'")
    filters.add_argument("--director", help="exact name")
    filters.add_argument("--limit", type=int, default=10)

    p = sub.add_parser("search", parents=[filters], help="find movies from a sentence")
    p.add_argument("sentence")
    p.add_argument("--method", default="reranked", choices=METHODS)

    p = sub.add_parser("like", parents=[filters], help="more movies like these")
    p.add_argument("movies", nargs="+", help="titles or IMDb ids")
    p.add_argument("--by", choices=["plot", "dialogue"], default="plot", help="what should be alike")

    p = sub.add_parser("evaluate", help="score every search method against judgments.json")
    p.add_argument("--methods", nargs="*")
    p.add_argument("--holdout", action="store_true", help="score the held-out queries (holdout.json) instead")
    p.add_argument("--detail", action="store_true", help="rank of every query per method")
    p.add_argument("--out", help="also write the results as JSON")

    p = sub.add_parser("query", help="print the search as one request to paste into the Qdrant console")
    p.add_argument("sentence")
    p.add_argument("--limit", type=int, default=10)

    p = sub.add_parser("compare-models", help="compare embedding models on plot search")
    p.add_argument("--out", help="also write the results as JSON")

    a = ap.parse_args()

    if a.command == "download":
        import download
        download.run(a.limit)
    elif a.command == "ingest":
        import ingest
        if a.add_tags:
            return ingest.add_tags(a.collection)
        ingest.run(a.limit, a.model, a.collection, a.plots_only, a.refresh_plots)
    elif a.command == "serve":
        import app
        app.run()
    elif a.command in ("search", "like"):
        import search
        flt = search.movie_filter(a.genre, a.year_from, a.year_to, a.actor, a.director)
        if a.command == "search":
            show(search.METHODS[a.method](a.sentence, flt=flt, limit=a.limit))
        else:
            show(search.more_like([search.find_movie(m) for m in a.movies], kind=a.by, flt=flt, limit=a.limit))
    elif a.command == "query":
        import json
        import search
        print("POST collections/" + config.COLLECTION + "/points/query/groups")
        text = json.dumps(search.console_request(a.sentence, a.limit), indent=2)
        # keep each 384-number vector on one line
        print(re.sub(r"\[\s+(-?[\d.e-]+(?:,\s+-?[\d.e-]+)+)\s+\]", lambda m: "[" + ", ".join(m.group(1).split()).replace(",,", ",") + "]", text))
    elif a.command == "evaluate":
        import evaluate
        evaluate.run(a.methods, a.detail, a.out, a.holdout)
    elif a.command == "compare-models":
        import evaluate
        evaluate.compare_models(a.out)


if __name__ == "__main__":
    main()
