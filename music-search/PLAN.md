# Music Search: plan

Find a song from a vague memory of its lyrics, video, sound, or where you heard it. A separate demo from [Movie Search](../movie-search/), built the same way: Qdrant, small local models, and no LLM calls at search time.

**Text only for now.** Audio waits until there is a properly licensed source.

## Ground rules

Free, educational, and non-commercial, on a personal blog. Data licensed for non-commercial use is fine under these rules:

- Publish the code, never the data. People download it themselves from the original sources.
- Credit every source, and say the data is for non-commercial use only.
- Never charge for it or host it as a public service.
- Ask Qdrant before the company itself uses it in marketing, sales, or ads. People sharing the post on LinkedIn is not that.
- **Lyrics stay on the laptop:** never committed, never shown in results. They are complete copyrighted works, so this is the riskiest data in either demo. Results show the title, artist, and which kind of memory matched.

## What people can type

| Memory | Example | Text that can answer it |
|---|---|---|
| Lyrics | "keeps mentioning a fruit" | Lyrics, and Wikipedia sections about the words |
| Music video | "video at a carwash" | "Music video" section on Wikipedia |
| Sound and instruments | "slow, sad, just a piano and a violin" | "Composition" section, credits, tags |
| Noises | "dun dun dun dun dun" | Sung syllables in the lyrics ("da da da", "na na na") |
| Where they heard it | "Ultra Music Festival 2015", "in a car advert" | Event setlists, Wikipedia mentions of films, adverts, games, and sport |

One sentence can mix these. The carwash example is video plus lyrics, so the signals are combined per song.

## Data

Joined on MusicBrainz ID, never on title.

| Source | Gives | License |
|---|---|---|
| LRCLIB | Lyrics | Free to download, but gives no rights to the lyrics |
| Wikipedia song articles | Video, composition, themes, usage | CC BY-SA 4.0 |
| MusicBrainz | Songs, artists, years, credits, events, tags | CC0. Tags are non-commercial |
| ListenBrainz | Popularity | CC0 |
| Wikidata | Genres, instruments, links between IDs | CC0 |

**Size: at least the 1 million most popular songs that have lyrics.** About 82,500 songs have an English Wikipedia article, and about 49,500 of those mention a music video, so only those can be found by video or instruments.

## The lyrics database

**Built on 28 December 2026** with `lyrics.py`: 1,285,157 songs in `data/songs.parquet`. Still to do:

- Language is not recorded yet.
- 26% of the songs have no release year.
- About 5% of ListenBrainz's 1,000 most played songs are missing. Many are Korean songs listed under a different spelling of the title.
- Instrumentals are left out, so "Sandstorm" and "Animals" need to come from Wikipedia.

To run `lyrics.py extract` again, first unpack the LRCLIB download with `gzip -dk`.

A local database, one row per song: MusicBrainz ID, title, artist, year, listeners, lyrics, language.

1. Download the LRCLIB "classic" dump of 12 December 2026 (33.9 GB, 147 GB unpacked, up to 38 million lyrics with many duplicates) and MusicBrainz's canonical song list (2 GB).
2. Match them on artist, title, and length. Merge duplicates: remasters and the same song on several albums become one song. Keep covers by other artists separate.
3. Look up the popularity of every matched song with the ListenBrainz API. It answered 955 songs in one request, so the 107 GB dump is not needed.
4. Rank by **number of listeners, not plays**. The three most played songs on ListenBrainz are all by BTS, which suggests a few devoted fan bases can dominate play counts.
5. Go down the list until 1 million songs have lyrics. Skip instrumentals.
6. Delete the unpacked dump. Keep about 200 GB of disk free while this runs.

Then embed the lyrics into Qdrant, probably 2 to 4 million points, similar to Movie Search.

**Language:** many popular songs are not in English, and Movie Search's embedding model is English only. Compare it with a multilingual model before embedding everything.

## Search

- One Qdrant collection, with points for `lyrics`, `video`, `sound`, `heard`, and a song card (title, artist, tags). Meaning and keyword vectors on each.
- Fuse with weighted RRF, add popularity once, then rerank. Give the reranker the best passage from **each** matching kind, not only the summary. That gap hurt Space Jam.
- **Noises:** pull repeated syllables out of the lyrics into their own field, and match on spelling patterns, so "dun dun dun" can find "dum dum dum".
- Filters: artist, year, genre.

## Known limits, to state in the README

- **Typed noises work only when the song sings them.** "Dun dun dun" for a guitar riff or a synth line has no tune in it, so text can't find it unless someone wrote it down. This is the main reason to add audio later.
- **Festivals will be patchy.** 1001Tracklists has no official API, and setlist.fm allows only short-term caching, so neither can be indexed. Coverage depends on MusicBrainz events and Wikipedia. I couldn't check Ultra 2015 because MusicBrainz was busy.
- Most of the million songs have no Wikipedia article, so they can be found by lyrics, title, and artist, but not by video or instruments.
- ListenBrainz listeners are music enthusiasts, so its idea of popular differs from the charts.

## Steps

1. **Coverage check (go or no-go).** Write 30 real descriptions, about 6 per kind of memory. For each, check whether any source contains the answer. Include Ultra 2015. Drop or postpone a kind of memory that has no data.
2. **Lyrics database.** At least 1 million songs, as above. Report how many of the most popular songs have no lyrics.
3. **Small version.** The 1,000 most popular songs: `download`, `ingest`, `search`, following the `movie-search` file layout. **Built on 28 December 2026:** 29 of 45 descriptions first and 40 in the top 10, but Claude wrote 44 of them. Next: descriptions from real people.
4. **Measure.** `judgments.json` from people, labelled by kind of memory, plus a holdout. Score each signal alone, then combined.
5. **Full set** of 1 million songs, then tune the weights.
6. **README, blog post, and a form** to collect vague song descriptions.

## Later: audio

Blocked on licensing. Spotify bans using its content with AI models, and Apple limits previews to promoting its store. Options when we return to it: written permission, the user's own music files, or MTG-Jamendo's Creative Commons tracks.
- Hummed or sung input: a melody model such as `hum2song` (open weights, CC BY 4.0, but lightly tested).
- Described sound: a text and audio model such as MuQ-MuLan (weights are non-commercial).

## Reuse from Movie Search

Copy and adapt `HttpRangeFile` and `sections()` (`download.py`), chunking (`ingest.py`), `grouped()` and `fusion()` (`search.py`), and `evaluate.py`.

## How we know it works

`evaluate` reports top 1 and top 10 per kind of memory, and the carwash and fruit query is in the list.
