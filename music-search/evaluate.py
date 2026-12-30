"""Score every search method on judgments.json: is the right song first, or in the top 10?"""

import json
from collections import defaultdict
from pathlib import Path

import search

JUDGMENTS = json.loads((Path(__file__).resolve().parent / "judgments.json").read_text())


def rank_of(results, j):
    return next((i for i, r in enumerate(results, 1) if (r["title"], r["artist"]) == (j["song"], j["artist"])), None)


def run(methods=None, detail=False):
    table = {m: [rank_of(search.METHODS[m](j["query"]), j) for j in JUDGMENTS] for m in methods or search.METHODS}
    kinds = list(dict.fromkeys(j["kind"] for j in JUDGMENTS))
    count = defaultdict(int)
    for j in JUDGMENTS:
        count[j["kind"]] += 1
    print("first / top 10".ljust(14) + "".join(f"{k} ({count[k]})".rjust(13) for k in kinds) + f"all ({len(JUDGMENTS)})".rjust(13))
    for m, ranks in table.items():
        cells = []
        for k in [*kinds, None]:
            r = [x for x, j in zip(ranks, JUDGMENTS) if k in (None, j["kind"])]
            cells.append(f"{sum(x == 1 for x in r)} / {sum(x is not None for x in r)}".rjust(13))
        print(m.ljust(14) + "".join(cells))
    if detail:
        last = list(table)[-1]
        print(f"\nrank in {last}")
        for j, r in zip(JUDGMENTS, table[last]):
            print(f"{r or '-':>3}  [{j['kind']}] {j['query']}  ({j['song']})")
    return table
