# Movie Search

Find a movie from a vague memory, like "guy runs across america" or "Mr. Takagi will not be joining us for the rest of his life". Movie Search searches what the characters say (subtitles), what happens (Wikipedia plots and summaries), what people remember (MovieLens tags), and the titles of about 44,000 feature films, all in one [Qdrant](https://qdrant.tech) collection on your laptop.

**New here? Start with the blog post, [Finding a Movie You Can Only Half Remember](https://sachinfrayne.com/blogs/movie-search.html).** It walks you through how the demo works, with links into this code.

**Help with version 2:** it will add the modern movies, and it needs vaguer descriptions to test against. [Send yours](https://docs.google.com/forms/d/e/1FAIpQLSe9OpNKSkxtbi18Hmzc2Us7lEB-NeTj3mqTxZYVyt5NBTdbmQ/viewform), it takes a minute.

```text
$ uv run movie.py search "guy runs across america"
 1. Forrest Gump (1994)  0.277  [dialogue] For the fourth time on his journey across America, Forrest Gump, ...
```

## What it shows

- **Ingesting at scale on a laptop:** 44,415 movies become about 2.3 million points: subtitle chunks, plot and summary chunks, and one card per movie with its title and tags.
- **Dense, sparse, and filters together:** meaning (embeddings), keywords (BM25), and payload filters (genre, year, actor) in one query.
- **Hybrid search:** six signals fused with weighted Reciprocal Rank Fusion (plot counts double), then nudged toward well-known films with a score formula.
- **Reranking:** candidates from two searches, reread by a cross-encoder, then three orders vote: the reranker's, the searches', and popularity.
- **Recommendations:** "more like this" from the movies you liked.
- **Measuring it:** every method scored against a judgment list.
- **Bring your own embeddings:** the demo uses small, local, open-source models. Swap in any model without changing the code, then measure whether it finds more movies.

## Run it

You need [uv](https://docs.astral.sh/uv/) and Docker or Podman. About 20 GB of free disk for everything.

Start Qdrant and install the demo. With Podman, use `podman compose up -d` instead:

```bash
docker compose up -d
uv sync
```

Download the data. This takes about 2 hours, reads 14 GB, and keeps about 2.5 GB:

```bash
uv run movie.py download
```

Load it into Qdrant. This takes about 3 hours on an Apple silicon Mac, and longer on CPU only:

```bash
uv run movie.py ingest
```

Then search:

```bash
uv run movie.py search "guy runs across america"
```

Short on time? Try the 1,000 most popular movies first (about six minutes on an M5 Pro Mac with a fast connection):

```bash
uv run movie.py download --limit 1000
uv run movie.py ingest --limit 1000
```

With `--limit`, the download skips the Wikipedia introductions, which take most of the time, so there is a little less text to search. If you load the full set later, add the introductions to the movies you already have with `uv run movie.py ingest --refresh-plots`.

Both commands are safe to stop and rerun; they pick up where they left off.

## Search

Open the web page, then go to http://localhost:8091:

```bash
uv run movie.py serve
```

Type what you remember, filter by genre, year, actor, or director, and see which searches found each movie. **Compare side by side** shows what dialogue, plot, tags, and everything together each find. The page runs only on your computer. Please don't host it: most of the data is for non-commercial use, and the results show short passages from subtitles.

Or search from the terminal:

```bash
uv run movie.py search "secret organisation that fights aliens and yet nobody knows they exist"
uv run movie.py search "talking toys" --genre Animation --year-from 2000 --year-to 2005
uv run movie.py search "heist" --actor "George Clooney"
uv run movie.py search "dream inside a dream" --method dialogue
uv run movie.py like "The Mask"
uv run movie.py like "Die Hard" "Lethal Weapon"
uv run movie.py like "Toy Story" --by dialogue
```

Methods, from simplest to most complete:

| Method                | What it searches                                                                                                                                            |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `dialogue`          | Meaning of the subtitles (dense vectors)                                                                                                                    |
| `dialogue_keywords` | Words in the subtitles (BM25)                                                                                                                               |
| `plot`              | Meaning of the Wikipedia plot                                                                                                                               |
| `title`             | Words in the title                                                                                                                                          |
| `tags`              | Meaning of the tags people gave the movie                                                                                                                   |
| `tag_keywords`      | Words in the tags (BM25)                                                                                                                                    |
| `hybrid`            | Dialogue, plot, title and tags, fused with weighted Reciprocal Rank Fusion                                                                                  |
| `popular`           | Hybrid, nudged toward movies with more IMDb votes                                                                                                           |
| `reranked`          | The best 50 from `popular` and the best 50 from plot search, reread by a cross-encoder; its order, the first order and IMDb votes vote together (default) |

To run a search in the Qdrant console (http://localhost:6333/dashboard), print it as one request and paste it in:

```bash
uv run movie.py query "guy runs across america"
```

This is the `popular` search: Qdrant does everything in one call. The reranker runs outside Qdrant, so the default search orders results better.

## Measure

The first command uses `judgments.json`, the second uses `holdout.json`:

```bash
uv run movie.py evaluate --detail
uv run movie.py evaluate --holdout
```

`judgments.json` holds 112 vague descriptions and the movie each one should find. The settings were chosen with these. `holdout.json` holds 29 more that were kept aside. Results for the default search on all 44,415 movies:

| Descriptions                               | Ranked first | Top 10 |
| ------------------------------------------ | ------------ | ------ |
| `judgments.json`, written by people (29) | 9            | 23     |
| `judgments.json`, written by Claude (83) | 70           | 83     |
| `holdout.json`, written by Claude (29)   | 20           | 27     |

Descriptions from real people are clearly harder, so those are the ones worth collecting. Add your own to the file, or [send them in](https://docs.google.com/forms/d/e/1FAIpQLSe9OpNKSkxtbi18Hmzc2Us7lEB-NeTj3mqTxZYVyt5NBTdbmQ/viewform).

To compare embedding models without re-embedding two million subtitle chunks, embed only the plots with another model, then compare:

```bash
uv run movie.py ingest --plots-only --model mixedbread-ai/mxbai-embed-large-v1 --collection plots_mxbai_large
uv run movie.py compare-models
```

## Settings

All settings are in `config.py`. The common ones can be set as environment variables:

| Variable              | Default                            | What it changes                                                                                                        |
| --------------------- | ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `QDRANT_URL`        | `http://localhost:6333`          | Your Qdrant, local or [Qdrant Cloud](https://cloud.qdrant.io)                                                           |
| `QDRANT_API_KEY`    | none                               | Only for Qdrant Cloud                                                                                                  |
| `PORT`              | `8091`                           | Where the web page runs                                                                                                |
| `DENSE_MODEL`       | `BAAI/bge-small-en-v1.5`         | Embedding model (re-ingest after changing it)                                                                          |
| `RERANK_MODEL`      | `Xenova/ms-marco-MiniLM-L-12-v2` | Cross-encoder used by `reranked`                                                                                     |
| `RERANK_POOL`       | `50`                             | Candidates each first search hands to the cross-encoder                                                                |
| `RERANK_POPULARITY` | `1`                              | How much IMDb votes count in the final order; `0` turns it off                                                       |
| `POPULARITY`        | `3`                              | How much IMDb votes count; `0` turns it off                                                                          |
| `FUSION_WEIGHTS`    | `1,1,2,1,1,1`                    | How much dialogue meaning, dialogue keywords, plot meaning, title, tag meaning and tag keywords count in hybrid search |
| `HNSW_EF`           | `512`                            | Search effort; higher finds more true neighbors, slower                                                                |

## How it works

| File                      | Step                                                                                                                                                              |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `movie.py`              | The command: `download`, `ingest`, `serve`, `search`, `like`, `evaluate`, `compare-models`                                                          |
| `download.py`           | Download the movie list and plots, add Wikipedia summaries and MovieLens tags, read the subtitle archive's file list, fetch one subtitle file per movie, clean it |
| `ingest.py`             | Create the collection, chunk, embed, upload                                                                                                                       |
| `search.py`             | Every search method, filters, reranking, recommendations                                                                                                          |
| `app.py`, `page.html` | The web page                                                                                                                                                      |
| `evaluate.py`           | Scoring against `judgments.json`, and model comparison                                                                                                          |
| `config.py`             | Every setting                                                                                                                                                     |

Wikipedia's article introductions say what a movie is about in a sentence or two, the way people describe films, so they become extra plot points. They come from Wikimedia's snapshot of English Wikipedia: 41 files, read one at a time and deleted, so the API never gets thousands of requests.

Plots say what happens; tags say what people remember, like "talking animals" or "dog killing". MovieLens users have tagged 24,469 of these movies. The tags live on the movie card, as one vector for meaning and one for keywords. To add them to a collection you ingested before tags existed, without re-embedding anything else, run `uv run movie.py download`, then `uv run movie.py ingest --add-tags`.

The subtitle archive is a 13.7 GB zip. A zip keeps its file list at the end, so `download.py` reads that list with HTTP range requests, then fetches only the one file it needs per movie: about 1.7 GB instead of 13.7.

## Limits

- Almost no modern movies: the subtitle archive ends in 2018, and its last two years are thin. There are 1,577 movies from 2016, 452 from 2017, 6 from 2018, and only 3 newer ones. Version 2 will add the modern ones.
- About 10,000 mostly obscure movies have no plot or introduction, so they are harder to find.
- Popular movies get a boost, so an obscure one can be pushed down. Set `POPULARITY=0` and `RERANK_POPULARITY=0` to turn that off.

## Data and licenses

The code is under the [MIT license](../LICENSE). The data is not, and most of it is for non-commercial use only:

- Subtitles: [OpenSubtitles](http://www.opensubtitles.org/), v2018 English, from the [OPUS collection](https://opus.nlpl.eu/datasets/OpenSubtitles) (P. Lison and J. Tiedemann, 2016, OpenSubtitles2016, LREC 2016).
- Movie list and ratings: [IMDb non-commercial datasets](https://developer.imdb.com/non-commercial-datasets/), for personal and non-commercial use.
- Plots, cast, and directors: [MoviePlotEmbeddingsDataset](https://huggingface.co/datasets/NiklasAbraham/MoviePlotEmbeddingsDataset), from Wikipedia and Wikidata, CC BY-NC 4.0.
- Summaries and missing plots: [English Wikipedia](https://en.wikipedia.org), from Wikimedia's [November 2023 snapshot](https://huggingface.co/datasets/wikimedia/wikipedia), CC BY-SA 4.0.
- Tags: [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/), for research, no commercial use without permission. F. Maxwell Harper and Joseph A. Konstan, 2015, [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872), ACM TiiS 5, 4: 19:1-19:19. Not endorsed by the University of Minnesota or GroupLens.

The demo downloads these for you; none of the data is in this repository.
