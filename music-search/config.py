"""Every setting in one place. Override the common ones with an environment variable."""

import os
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")  # only for Qdrant Cloud
COLLECTION = os.environ.get("COLLECTION", "songs")

DENSE_MODEL = os.environ.get("DENSE_MODEL", "BAAI/bge-small-en-v1.5")
QUERY_PREFIX = os.environ.get("QUERY_PREFIX", "Represent this sentence for searching relevant passages: ")
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = os.environ.get("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-12-v2")
# On a Mac, CoreML runs the models on the GPU and Neural Engine.
PROVIDERS = ["CoreMLExecutionProvider"] if sys.platform == "darwin" else None

LYRICS_WORDS = 100   # target words per passage of lyrics
ARTICLE_WORDS = 120  # target words per passage of a Wikipedia article

# What a passage can be about. Each kind is searched by meaning and by keywords.
KINDS = ["lyrics", "video", "sound", "heard", "about"]

CANDIDATES = 100     # songs each search hands to fusion
RRF_K = 10           # lower: the top of each list counts more
RERANK_POOL = 40     # songs the reranker rereads
# How much each order counts in the final vote. Listeners are counted here and nowhere else.
WEIGHT_FIRST = float(os.environ.get("WEIGHT_FIRST", "1"))
WEIGHT_RERANK = float(os.environ.get("WEIGHT_RERANK", "1"))
WEIGHT_SOUND = float(os.environ.get("WEIGHT_SOUND", "2"))  # only for noises and misheard lines
WEIGHT_POPULAR = float(os.environ.get("WEIGHT_POPULAR", "0.2"))
