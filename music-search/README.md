# Music Search

Find a song from a vague memory: what the lyrics say, what happens in the music video, how it sounds, where you heard it, or the noise it makes ("na na na nananana"). Everything runs on a laptop with [Qdrant](https://qdrant.tech) and three small open-source models, with no LLM calls when you search.

**Status: a small first version** with the 1,000 most popular songs. See [PLAN.md](PLAN.md) for what comes next.

```text
$ uv run music.py search "milk carton walks around the city looking for a missing person"
```

## Run it

You need [uv](https://docs.astral.sh/uv/), Docker or Podman, and about 200 GB of free disk while the lyrics database is built (65 GB after).

1. Start Qdrant. If you already run Movie Search's, skip this: both demos can share it, each in its own collection.

   ```bash
   docker compose up -d              # or: podman compose up -d
   ```

2. Download two files:
   - The "classic" [LRCLIB dump](https://lrclib.net/db-dumps) into `data/lrclib/`, then unpack it with `gzip -dk`.
   - The newest [MusicBrainz canonical dump](https://data.metabrainz.org/pub/musicbrainz/canonical_data/) into `data/musicbrainz/`, then unpack it with `tar --zstd -xf`.

3. Build and search:

   ```bash
   uv sync
   uv run lyrics.py                        # allow a few hours: it asks ListenBrainz about millions of songs
   uv run music.py download --limit 1000   # Wikipedia articles, about 6 minutes
   uv run music.py ingest --limit 1000     # under a minute
   uv run music.py search "astronaut loses contact with ground control"
   ```

Every step continues where it stopped, except `ingest`, which starts the collection again.

## How it works

| File | Step |
|---|---|
| `lyrics.py` | Match lyrics to real songs, rank them by listeners, and keep the best text for each |
| `wikipedia.py` | Find each song's article and sort its sections: video, sound, where it was heard, and what it is about |
| `noises.py` | Reduce "dun", "dum" and "tum" to one rough sound, so typed noises match sung ones |
| `ingest.py` | Split, embed, and load everything into one collection |
| `search.py` | Twelve searches, fused per song, then reranked |
| `evaluate.py` | Score the methods on `judgments.json` |
| `music.py` | The command line |

The searches are fused **per song**, not per passage. A song that fits on its video and on its lyrics beats a song that fits on only one.

## Does it work?

45 descriptions, scored with `uv run music.py evaluate --detail`:

| Kind of memory | Ranked first | Top 10 |
|---|---|---|
| Lyrics (10) | 8 | 10 |
| Music video (12) | 9 | 12 |
| Sound (7) | 4 | 6 |
| Noises (6) | 3 | 4 |
| Where you heard it (7) | 3 | 5 |
| Mixed (3) | 2 | 3 |
| **All (45)** | **29** | **40** |

The number ranked first moves by about one between runs.

Don't trust these numbers yet. Claude, an AI model, wrote 44 of the 45 descriptions, and they are tidier than real memories. With only 1,000 songs to pick from, the task is also much easier than it will be with a million.

## Limits

- **Noises work only when the song sings them.** "Dun dun dun dun dun" does not find Seven Nation Army, because that is a guitar riff.
- **About a quarter of the songs have no Wikipedia article,** so they can only be found by lyrics, title, and noises.
- **"Popular" means popular on ListenBrainz,** which leans heavily toward rock and alternative.
- The embedding model is English only.

## Data and licenses

The code is under the [MIT license](../LICENSE). The data is not in this repository. This is a free, educational demo: keep your copy of the data for personal, non-commercial use.

- Lyrics: [LRCLIB](https://lrclib.net). The lyrics belong to their writers and publishers, and LRCLIB gives no rights to them. They stay on your computer: the demo never prints them or stores their text in Qdrant.
- Song list and popularity: [MusicBrainz](https://musicbrainz.org) and [ListenBrainz](https://listenbrainz.org), CC0.
- Articles: [English Wikipedia](https://en.wikipedia.org), CC BY-SA 4.0. Results link to the article they used.
