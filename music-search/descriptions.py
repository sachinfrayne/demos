"""Get real descriptions of half-remembered songs, to test the search on.

ToT_Music (Bhargav, Schuth and Hauff, SIGIR 2023) holds 2,274 requests that people posted on Reddit's r/tipofmytongue,
each with the song it turned out to be. Its data is CC0. This keeps the ones that text alone can answer and whose song
is in our database, and saves them in data/descriptions.jsonl. The posts are other people's words: they stay in data/.
"""

import io
import json
import re
import urllib.request
import zipfile

import config

SOURCE = "https://raw.githubusercontent.com/spotify-research/tot/HEAD/data.jsonl.zip"
RAW = config.DATA / "tot" / "data.jsonl"
DESCRIPTIONS = config.DATA / "descriptions.jsonl"
LINK = re.compile(r"https?://|www\.|vocaroo|voca\.ro", re.I)  # the memory is in a recording or a video, not in the text
EDIT = re.compile(r"(?:\*+|\b)(?:edit|update|solved)\b\s*\d*\s*[:\-*].*", re.I | re.S)  # often gives the answer away


def plain(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def run():
    import lyrics  # opens the database that lyrics.py built

    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SOURCE, timeout=60) as r:
            RAW.write_bytes(zipfile.ZipFile(io.BytesIO(r.read())).read("data.jsonl"))
    posts, answers = {}, []
    for post in map(json.loads, RAW.open()):
        text = " ".join(EDIT.sub("", f"{post['title']}. {post['text']}").split())
        if LINK.search(post["raw_text"]) or len(text.split()) < 6:
            continue
        posts[post["id"]] = text
        title = post["spotify_resolved"]["title"]
        answers += [(post["id"], title, i["artists"][0]["name"]) for i in post["spotify_resolved"]["items"] if i["artists"]]

    db = lyrics.connect()
    db.execute("create or replace temp table answers (id varchar, title varchar, artist varchar)")
    db.executemany("insert into answers values (?, ?, ?)", answers)
    rows = db.execute(f"""
        with songs as (select mbid, title, artist, row_number() over (order by listeners desc, plays desc, mbid) popularity
                       from '{config.DATA}/songs.parquet')
        select a.id, arg_min(s.mbid, popularity), arg_min(s.title, popularity), arg_min(s.artist, popularity), min(popularity)
        from (select distinct * from answers) a
        join songs s on title_key(a.title) = title_key(s.title) and artist_key(a.artist) = artist_key(s.artist)
        group by a.id order by a.id""").fetchall()
    kept = []
    for id_, mbid, title, artist, popularity in rows:
        text = f" {plain(posts[id_])} "
        if f" {plain(title)} " in text and f" {plain(artist)} " in text:
            continue  # names both the song and the artist: nothing left to find
        kept.append({"kind": "real", "by": id_, "query": posts[id_], "song": title, "artist": artist, "mbid": mbid, "popularity": popularity})
    DESCRIPTIONS.write_text("".join(json.dumps(k, ensure_ascii=False) + "\n" for k in kept))
    print(f"{len(kept):,} real descriptions, {sum(k['popularity'] <= 1000 for k in kept)} of them for the 1,000 most popular songs")
