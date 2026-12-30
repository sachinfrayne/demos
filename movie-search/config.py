"""Every setting in one place. Override any of them with an environment variable."""

import os
import sys
from pathlib import Path

DATA = Path(os.environ.get("MOVIE_SEARCH_DATA", Path(__file__).resolve().parent / "data"))

# Qdrant
QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")  # only for Qdrant Cloud
COLLECTION = os.environ.get("COLLECTION", "movies")

PORT = int(os.environ.get("PORT", "8091"))  # the web page

# Sources
OPUS_ZIP = "https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/raw/en.zip"
IMDB_BASICS = "https://datasets.imdbws.com/title.basics.tsv.gz"
IMDB_RATINGS = "https://datasets.imdbws.com/title.ratings.tsv.gz"
WIKI_SNAPSHOT = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en/train-{k:05d}-of-{n:05d}.parquet"
WIKI_SHARDS = 41
MOVIELENS_ZIP = "https://files.grouplens.org/datasets/movielens/ml-32m.zip"
WIKI_PLOTS = "https://huggingface.co/datasets/NiklasAbraham/MoviePlotEmbeddingsDataset/resolve/main/final_dataset.csv"

# Models. Bring your own embeddings: any FastEmbed model works here, and the code
# does not change. Results depend on the model, so measure yours with `evaluate`.
DENSE_MODEL = os.environ.get("DENSE_MODEL", "BAAI/bge-small-en-v1.5")
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = os.environ.get("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-12-v2")

# Many retrieval models expect short queries to carry an instruction. Check your model's card.
BGE_PREFIX = "Represent this sentence for searching relevant passages: "
QUERY_PREFIXES = {
    "BAAI/bge-small-en-v1.5": BGE_PREFIX,
    "BAAI/bge-base-en-v1.5": BGE_PREFIX,
    "BAAI/bge-large-en-v1.5": BGE_PREFIX,
    "mixedbread-ai/mxbai-embed-large-v1": BGE_PREFIX,
}

# On a Mac, CoreML runs the model on the GPU and Neural Engine, about 5x faster than the CPU.
PROVIDERS = ["CoreMLExecutionProvider"] if sys.platform == "darwin" else None

# Chunking
DIALOGUE_WORDS = 150  # target words per dialogue chunk
OVERLAP_LINES = 2     # subtitle lines repeated at the start of the next chunk
PLOT_WORDS = 150      # target words per plot chunk
MAX_ACTORS = 10
MAX_TAGS = 100         # tags kept per movie, most used first: all are searched as keywords
TAGS_EMBEDDED = 20     # the most used tags, embedded together as one vector

# Search
CANDIDATES = 200                                       # points each prefetch hands to fusion
HNSW_EF = int(os.environ.get("HNSW_EF", "512"))        # search effort: higher finds more true neighbors, slower
POPULARITY = float(os.environ.get("POPULARITY", "3"))  # how much IMDb votes count; 0 turns it off
# How much each signal counts in hybrid search: dialogue meaning, dialogue keywords,
# plot meaning, title keywords, tag meaning, tag keywords. Plot counts double: it is the strongest signal.
FUSION_WEIGHTS = [float(w) for w in os.environ.get("FUSION_WEIGHTS", "1,1,2,1,1,1").split(",")]
RERANK_POOL = int(os.environ.get("RERANK_POOL", "50"))  # candidates from each first-stage search for the cross-encoder
RERANK_BLEND_K = int(os.environ.get("RERANK_BLEND_K", "10"))  # lower: the top of each order counts more
RERANK_POPULARITY = float(os.environ.get("RERANK_POPULARITY", "1"))  # weight of the by-votes order in the final blend

# Point ids: movie number * 10000 + n. n = 0 is the movie card, 1..4999 dialogue chunks, 5000+ plot chunks.
ID_STRIDE = 10000
PLOT_ID_OFFSET = 5000
SUMMARY_ID_OFFSET = 9000                               # id offset for Wikipedia summary chunks
