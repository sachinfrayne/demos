"""Every setting in one place. Override the common ones with an environment variable."""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6353")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")  # only for Qdrant Cloud
RECIPES = "recipes"        # one point per recipe
EXAMPLES = "examples"      # one point per example sentence, labelled with the rules it means
PORT = int(os.environ.get("PORT", "8090"))

DENSE_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
SPARSE_MODEL = "Qdrant/bm25"
MODELS = str(DATA / "models")

# Finding rules: a weighted vote of the nearest example sentences (see rules.py).
NEIGHBORS = 10
SHARPNESS = 0.04           # smaller: the closest examples count for more
WHOLE_SHARE = 0.45         # share of the vote a rule needs, looking up the whole sentence
WHOLE_SCORE = 0.65         # and the closest example must be at least this similar
PART_SHARE = 0.5           # the same, looking up a part of it
PART_SCORE = 0.6
NAMES_RULE = 0.8           # one word this close to an example names a rule ("protein"). Any less and it may be a dish ("vindaloo")
RUN_SHARE = 0.6            # the same, looking up one or two words
RUN_SCORE = 0.95           # which must match an example almost exactly

# Ranking (see search.py).
CANDIDATES = 100           # recipes each search hands to fusion
RRF_K = 10                 # lower: the top of each list counts more
WEIGHT_MEANING = 1.0
WEIGHT_WORDS = 1.0
WEIGHT_TITLE = 1.0         # exact words in the title
WEIGHT_LOVED = 0.015       # a small push for recipes with many ratings
WEIGHT_COURSE = 0.05       # and for a dessert when the user asks for a dessert

# When to say that nothing fits, instead of guessing.
OFF_TOPIC_SHARE = 0.5      # half of the vote goes to examples that have nothing to do with food
LIKE_FOOD = 0.75           # but never when it is this similar to an example about food
NOTHING_FITS = 0.57        # or the best recipe is less similar than this
BARELY_FITS = 0.65         # or a bit of both: a weak best recipe,
OFF_TOPIC_HINT = 0.15      # and some of the vote
