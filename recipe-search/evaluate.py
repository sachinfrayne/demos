"""Score the search on questions.json, which was not used to choose any setting or example.

  rules         are the right rules found, and no others?
  search        is there a good recipe in the first three? Compares meaning, exact words, both, and everything
  saying no     do the ingredients of the first ten keep clear of what the user does not want?
  not a no      is "why not lamb" still a search for lamb?
  nothing fits  does it say so, and does it stay quiet for real food questions?
"""

import json
import re

import config
import rules
import search

MODES = {"meaning": ("meaning",), "words": ("words",), "both": ("meaning", "words"), "everything": search.PARTS}


def text_of(r):
    return " ".join([r["title"], r["description"], *r["ingredients"], *r.get("tags", [])]).lower()


def made_of(r):
    return " ".join([r["title"], *r["ingredients"]]).lower()


def first_good(results, want):
    return next((i for i, r in enumerate(results, 1) if re.search(want, text_of(r))), None)


def rule_scores(cases, detail):
    found = right = wrong = needed = 0
    for c in cases:
        got, need, maybe = set(search.search(c["q"], limit=1)["rules"]), set(c["rules"]), set(c.get("maybe", []))
        found += len(got & (need - maybe))
        needed += len(need - maybe)
        wrong += len(got - need)
        right += not (need - maybe - got) and not (got - need)
        if detail and (need - maybe - got or got - need):
            print(f"    {c['q']}  missed {sorted(need - maybe - got)}  extra {sorted(got - need)}")
    print(f"  {found} of {needed} rules found, {wrong} found by mistake, {right} of {len(cases)} sentences fully right")


def run(detail=False):
    sets = json.loads((config.HERE / "questions.json").read_text())
    known = {e["text"].lower() for e in rules.load_examples()}
    sets = {name: [c for c in cases if (c if isinstance(c, str) else c["q"]).lower() not in known] for name, cases in sets.items()}

    for name in ("rules", "several rules"):
        print(f"\n{name} ({len(sets[name])} sentences)")
        rule_scores(sets[name], detail)

    print("\na good recipe first / in the first three".ljust(44) + "".join(m.rjust(13) for m in MODES))
    for name in ("meaning", "words", "both"):
        row = []
        for mode, parts in MODES.items():
            ranks = [first_good(search.search(c["q"], parts, limit=3)["results"], c["want"]) for c in sets[name]]
            row.append(f"{sum(r == 1 for r in ranks)} / {sum(r is not None for r in ranks)}".rjust(13))
            if detail and mode == "everything":
                missed = [c["q"] for c, r in zip(sets[name], ranks) if r is None]
        print(f"{name} ({len(sets[name])})".ljust(43) + "".join(row))
        if detail and missed:
            print("    missed:", "; ".join(missed))

    # Checked against the words in the title and ingredients, not against the labels, because a label can be wrong.
    print(f"\nsaying no ({len(sets['saying no'])} questions), recipes in the first ten that break the request")
    for mode in ("both", "everything"):
        broken = total = 0
        for c in sets["saying no"]:
            shown = search.search(c["q"], MODES[mode])["results"]
            bad = [r for r in shown if re.search(c["breaks"], made_of(r))]
            total, broken = total + len(shown), broken + len(bad)
            if detail and mode == "everything" and (bad or len(shown) < 10):
                print(f"    {c['q']}: {len(bad)} of {len(shown)}  " + "; ".join(f"{r['title']} ({re.search(c['breaks'], made_of(r)).group()})" for r in bad[:4]))
        print(f"  {mode}: {broken} of {total}")
    shown = [(c["q"], first_good(search.search(c["q"], limit=3)["results"], c["shows"])) for c in sets["not a no"]]
    print(f"\nnot a no\n  {sum(r is not None for _, r in shown)} of {len(shown)} still show what was asked for")
    if detail:
        print("    missed:", [q for q, r in shown if r is None])

    stop = [q for q in sets["nothing fits"] if search.search(q, limit=1)["how"] != "nothing"]
    food = [c["q"] for name in sets if name != "nothing fits" for c in sets[name]]
    refused = [q for q in food if search.search(q, limit=1)["how"] == "nothing"]
    print(f"\nnothing fits\n  {len(sets['nothing fits']) - len(stop)} of {len(sets['nothing fits'])} recognized, {len(refused)} of {len(food)} food questions refused by mistake")
    if detail:
        print("    answered anyway:", stop, "\n    refused by mistake:", refused)

