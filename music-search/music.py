"""Music Search command line. Run it with uv from this folder:

    uv run lyrics.py                        build the local lyrics database (see lyrics.py)
    uv run music.py download --limit 1000   get the Wikipedia articles of the most popular songs
    uv run music.py ingest --limit 1000     load the songs into Qdrant
    uv run music.py search "a description"  find songs
    uv run music.py evaluate --detail       score the search methods
"""

import argparse

METHODS = ["lyrics", "video", "sound", "heard", "about", "title_noise", "fused", "reranked"]
NAMES = {"song": "title or noise"}


def show(results):
    for i, r in enumerate(results, 1):
        why = " + ".join(NAMES.get(k, k) for k, _ in sorted(r["kinds"].items(), key=lambda x: -x[1])[:2])
        print(f"{i:2}. {r['title']} by {r['artist']} ({r.get('year') or '?'})  {r['score']:.3f}  [{why}]")
        if r.get("article"):
            print(f"    https://en.wikipedia.org/wiki/{r['article'].replace(' ', '_')}")


def main():
    ap = argparse.ArgumentParser(prog="music.py", description="Find a song from a vague memory, with Qdrant.")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("download", "ingest"):
        sub.add_parser(name).add_argument("--limit", type=int, default=1000, help="only the N most popular songs")
    p = sub.add_parser("search")
    p.add_argument("description")
    p.add_argument("--method", default="reranked", choices=METHODS)
    p.add_argument("--artist", help="exact name")
    p.add_argument("--year-from", type=int)
    p.add_argument("--year-to", type=int)
    p.add_argument("--limit", type=int, default=10)
    p = sub.add_parser("evaluate")
    p.add_argument("--methods", nargs="*", choices=METHODS)
    p.add_argument("--detail", action="store_true", help="the rank of every description")
    a = ap.parse_args()

    if a.command == "download":
        import wikipedia
        wikipedia.run(a.limit)
    elif a.command == "ingest":
        import ingest
        ingest.run(a.limit)
    elif a.command == "search":
        import search
        show(search.METHODS[a.method](a.description, search.song_filter(a.artist, a.year_from, a.year_to), a.limit))
    else:
        import evaluate
        evaluate.run(a.methods, a.detail)


if __name__ == "__main__":
    main()
