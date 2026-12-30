"""Recipe Search command line. Run it with uv from this folder:

    uv run recipes.py download             get the recipes
    uv run recipes.py ingest               load them into Qdrant (--limit 10000 for a quick try)
    uv run recipes.py serve                open the page on http://localhost:8090
    uv run recipes.py search "a sentence"  search from the terminal
    uv run recipes.py evaluate --detail    score it
"""

import argparse
import sys


def show(out):
    for rule, hit in out["rules"].items():
        print(f"  rule: {rule:<13} from \"{hit['words']}\", like \"{hit['example']}\"")
    for w in out["without"]:
        print(f"  leave out: {w['name']:<8} from \"{w['words']}\"")
    print({"nothing": "  This does not look like something to cook, so there is no answer.",
           "loved": "  Rules but no dish: well-loved recipes that follow them."}.get(out["how"], f"  searched for: {out['searched_for']}"))
    for i, r in enumerate(out["results"], 1):
        why = r["why"]
        found = [f"meaning #{why['meaning']}"] if why.get("meaning") else []
        found += [f"words: {', '.join(why['words'])}"] if why.get("words") else []
        print(f"{i:2}. {r['title']}  ({r['minutes']} min, {r['stars']} stars from {r['ratings']})  {'; '.join(found)}")


def main():
    ap = argparse.ArgumentParser(prog="recipes.py", description="Find something to cook from a plain sentence, with Qdrant.")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("download")
    sub.add_parser("serve")
    p = sub.add_parser("ingest")
    p.add_argument("--limit", type=int, help="only the N recipes with the most ratings")
    p.add_argument("--only-examples", action="store_true", help="load examples.json again, and leave the recipes alone")
    p.add_argument("--only-labels", action="store_true", help="work out the labels again after a change to labels.py")
    p = sub.add_parser("search")
    p.add_argument("sentence")
    p.add_argument("--off", nargs="*", default=[], choices=["meaning", "words", "rules", "without", "stop"], help="parts to switch off")
    p.add_argument("--limit", type=int, default=10)
    sub.add_parser("evaluate").add_argument("--detail", action="store_true", help="list the misses")
    a = ap.parse_args()

    if a.command == "download":
        import download
        download.run()
    elif a.command == "ingest":
        import ingest
        ingest.run(a.limit, a.only_examples, a.only_labels)
    elif a.command == "serve":
        import app
        app.run()
    elif a.command == "search":
        import search
        show(search.search(a.sentence, [x for x in search.PARTS if x not in a.off], limit=a.limit))
    else:
        import evaluate
        evaluate.run(a.detail)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        import search
        if not search.trouble(error):
            raise
        sys.exit(search.trouble(error))
