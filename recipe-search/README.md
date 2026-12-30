# Recipe Search

One text box over 48,606 recipes. Say it the way you would say it to a friend: "something gentle for a sore throat", "vindaloo", "I am skint and need to feed the kids", "pizza without mushrooms".

It runs on a laptop with [Qdrant](https://qdrant.tech) and one small open-source embedding model. No LLM.

| Problem | Example | What solves it |
|---|---|---|
| People describe a moment, not a dish | "something gentle for a sore throat" | Semantic search |
| People name the exact thing | "vindaloo", "cocoa" | Lexical search (BM25) |
| People do both | "a cosy stew with parsnips" | Hybrid search, fused in Qdrant |
| People have rules | "keto lunch, no dairy" | Rules found in the sentence and turned into filters |
| People say what they don't want | "pizza without mushrooms", "something that is not spicy" | Filters that leave recipes out |
| People ask something else | "how do I fix my bicycle" | It says that nothing fits |

The page marks the words behind each rule and says how each recipe was found. You can switch every part off, or compare four ways of searching side by side.

**Please don't rely on this for an allergy.** Labels such as "no nuts" are worked out from tags and ingredients that people typed, and they are sometimes wrong.

## Run it

You need [uv](https://docs.astral.sh/uv/), Docker or Podman, and about 1 GB of disk.

```bash
docker compose up -d                 # or: podman compose up -d
uv sync
uv run recipes.py download           # 220 MB of recipes and ratings
uv run recipes.py ingest             # about 15 minutes; add --limit 10000 for a quick try
uv run recipes.py serve              # then open http://localhost:8090
```

Qdrant listens on port 6353, so this can run next to the other demos. The first run also downloads the embedding model (about 70 MB).

## How it works

| File | What it does |
|---|---|
| `labels.py` | Reads the recipes and works out labels: vegetarian, no gluten, cheap, and so on |
| `ingest.py` | Loads one point per recipe: a meaning vector, two keyword vectors, and the labels |
| `examples.json` | About 1,000 sentences, each labelled with the rules it means |
| `rules.py` | Reads a sentence: its rules, what to leave out, and what is left to search for |
| `search.py` | Decides what to search for, and asks Qdrant |
| `app.py`, `page.html` | The page |
| `evaluate.py`, `questions.json` | The scores below |

### Rules without a word list

"Nothing that once had a mum" means vegetarian, and no list of words will tell you that. So `examples.json` holds sentences like it, stored in Qdrant as vectors. A new sentence, each part of it, and each short run of words look up their nearest examples, and those vote on the rules. To teach it something new, add a sentence and run `uv run recipes.py ingest --only-examples`. It takes seconds.

After a change to `labels.py`, run `uv run recipes.py ingest --only-labels`. It takes about 20 seconds.

The 14 rules are vegetarian, vegan, no nuts, no gluten, no dairy, low carb, light, high protein, cheap, kid friendly, spicy, not spicy, served hot, and quick.

### Searching only for what is left

In "gluten-free soup", a plain search chases the word "gluten" and finds baking mixes. Here, the words behind a rule become a filter and leave the search. What is left is "soup".

"No" needs care. "Dinner without pork" is close to "dinner without meat", but it doesn't mean vegetarian, so a rule has to agree with what comes after the "no". And "no shellfish" becomes a list: shrimp, crab, clams, and so on.

Sometimes nothing is left: "I'm broke until Friday" has a rule but no dish. Then it shows the most rated recipes that follow the rule, and says so.

### One request to Qdrant

Meaning, exact words, and exact words in the title are three prefetches under the same filter, fused with weighted Reciprocal Rank Fusion. A formula then adds a small push for well-loved recipes, and for a dessert when you ask for a dessert.

## Does it work?

Measured with `uv run recipes.py evaluate --detail` on about 145 questions kept apart from the examples.

| | Result |
|---|---|
| Rules found | 61 of 66 (92%), with 4 found by mistake |
| Recipes in the first ten with an ingredient the user said no to | 3 of 340, against 245 of 340 without the rules |
| Questions that are not about food, recognized | 11 of 15 |
| Food questions refused by mistake | 1 of 130 |

The second row checks the words in each recipe's title and ingredients, not the demo's own labels. The 3 that are left are false alarms, such as "eggless pancakes".

A good recipe in the first three:

| Questions | Meaning | Exact words | Both | Everything |
|---|---|---|---|---|
| A moment or a mood (12) | 10 | 10 | 11 | 10 |
| An exact name (14) | 12 | 13 | 13 | 13 |
| Both in one sentence (10) | 10 | 10 | 10 | 10 |

Read these with care:

- **Claude, an AI model, wrote the questions.** Real people will be messier.
- **These are not first-try scores.** Misses from earlier runs led to fixes. On its first run, the row about ingredients was 21 of 340, mostly from two wordings that were not understood yet: "cutting out" and "doesn't contain".
- **The second table is easy.** A recipe counts as good if it contains one of a few expected words, so it hardly separates the methods. The page's side-by-side view shows the differences better.
- One of the exact names, "pandan", is in no recipe. The page says so.

## Limits

- Rules are strict. If a recipe isn't tagged vegetarian, "dinner without meat" won't show it, even if it has no meat.
- "Without" works for ingredients the recipes name, and for a few groups: shellfish, fish, seafood, pork, red meat, alcohol, and soy.
- "Not spicy" is strict: it leaves out every recipe with chili, even a pinch.
- Some ways to say a rule are missed: "my niece is six and very choosy about food" doesn't find "kid friendly" yet.
- The model reads a shortened version of each recipe, so loading is faster. Its answers by meaning can differ from those in the smaller demos in the blog series.
- English only.

## Data

The recipes were written by Food.com's cooks and belong to their owners. This demo downloads them from a [public dataset on Hugging Face](https://huggingface.co/datasets/everyinfra/food-com-recipes-user-reviews), and none of their text is in this repository. The uploader marks the dataset CC BY 4.0, but did not write the recipes, so check [Food.com's terms](https://www.wbd.com/discovery-visitor-agreement/) before you use them for anything else. Please keep the page on your own computer.

If you own some of this data and object to its use here, open an issue and I will switch to another dataset.

Only recipes with at least two ratings, averaging four stars or more, are used.

The code is under the [MIT license](../LICENSE).
