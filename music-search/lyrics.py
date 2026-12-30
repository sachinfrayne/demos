"""Build a local database of the most popular songs that have lyrics.

  1. songs       Read MusicBrainz's canonical list. Versions of a song (live, remaster, remix) become one song.
  2. extract     Read the LRCLIB dump: one row per upload, plus the lyrics text.
  3. match       Join uploads to songs on artist and title.
  4. popularity  Ask ListenBrainz how many people listened to each matched song.
  5. details     Ask ListenBrainz for the length and release date of the most popular ones.
  6. build       Pick the best lyrics for each song, and write data/songs.parquet.

Run it with uv from this folder:

    uv run lyrics.py              every step; finished steps are skipped
    uv run lyrics.py match build  only these steps, again

The lyrics are copyrighted. They stay in data/, which git ignores: never publish them or print them in results.
"""

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
from tqdm import tqdm

DATA = Path(__file__).resolve().parent / "data"
SONGS = 1_000_000          # songs with lyrics to keep, at least
CANDIDATES = 1_300_000     # popular songs to fetch details for: some lose their lyrics to the checks in build()
MIN_LYRICS = 60            # characters: shorter texts are notes such as "Instrumental"
MAX_LENGTH_GAP = 15        # seconds: an upload this close to the recording's length is the same version
MIN_AGREE = 10             # uploads that must agree on the lyrics when none of them fits the length
MAX_TITLES = 5             # text found under more titles than this, with no main title or artist, is junk
MAIN_SHARE = 0.3           # share of the uploads that the main title or artist of real lyrics has, at least
BATCH = 1000               # recordings per ListenBrainz request, the most it allows
API = "https://api.listenbrainz.org/1"

# Words that mark a version of a song and not a different song.
VERSION = (r"\b(feat|ft|featuring|live|remaster|remastered|remix|mix|version|edit|demo|acoustic|instrumental|mono|stereo|"
           r"bonus|explicit|clean|deluxe|rework|reprise|session|sessions|take|karaoke|official|video|lyric|lyrics|"
           r"soundtrack|unplugged|alternate|outtake|rehearsal|rehearsals|excerpt|cappella|commentary)\b")


def connect():
    db = duckdb.connect(str(DATA / "work.duckdb"))
    db.execute("set memory_limit = '14GB'; set threads = 10; set preserve_insertion_order = false")
    db.execute(f"set temp_directory = '{DATA / 'tmp'}'")
    # Letters and digits only, no accents, lower case: "Beyoncé!" and "beyonce" are the same.
    db.execute(r"create or replace temp macro norm(s) as regexp_replace(strip_accents(lower(s)), '[^\p{L}\p{N}]+', '', 'g')")
    # "Song (Live at Wembley)", "Song [feat. X]" and "Song - Remastered 2011" are all "Song".
    db.execute(rf"""create or replace temp macro base_title(s) as regexp_replace(regexp_replace(lower(s),
        '\s*[\(\[][^\)\]]*{VERSION}[^\)\]]*[\)\]]', '', 'g'), '\s+[-–]\s+[^-–]*{VERSION}.*$', '')""")
    db.execute("create or replace temp macro title_key(s) as coalesce(nullif(norm(base_title(s)), ''), norm(s))")
    db.execute(r"create or replace temp macro lead_artist(s) as regexp_replace(lower(s), '\s+[\(\[]?(feat|ft|featuring)\b.*$', '')")
    db.execute("create or replace temp macro artist_key(s) as norm(lead_artist(s))")
    # The first name of a list: "A, B & C" is filed under "A". Only used when the full name finds nothing.
    db.execute(r"""create or replace temp macro first_artist_key(s) as
        norm(regexp_extract(lead_artist(s), '^(.+?)(\s*[,;/&]\s*|\s+(x|and|with|vs)\.?\s+|$)', 1))""")
    return db


def has(db, table):
    return db.execute("select count(*) from information_schema.tables where table_name = ?", [table]).fetchone()[0] > 0


def one(db, sql):
    return db.execute(sql).fetchone()[0]


# ---------------------------------------------------------------------------
# Reading the two dumps
# ---------------------------------------------------------------------------

def songs(db):
    """Every MusicBrainz recording, with the keys used for matching."""
    db.execute(f"""create or replace table recordings as
        select recording_mbid::uuid as mbid, artist_credit_name as artist, recording_name as title, release_name as album,
               artist_key(artist_credit_name) as artist_key, first_artist_key(artist_credit_name) as first_key,
               title_key(recording_name) as title_key
        from read_csv('{DATA}/musicbrainz/*/canonical/canonical_musicbrainz_data.csv', header = true, all_varchar = true)
        where title_key(recording_name) <> '' and artist_key(artist_credit_name) <> ''""")
    print(f"{one(db, 'select count(*) from recordings'):,} recordings")


def extract(db, limit=None):
    """Uploads that have lyrics. The text goes to its own file, so matching never has to read it."""
    dump = next((DATA / "lrclib").glob("*.sqlite3"))
    db.execute("install sqlite; load sqlite; set sqlite_all_varchar = true")
    db.execute(f"attach '{dump}' as lrclib (type sqlite, read_only)")
    some = f"limit {limit}" if limit else ""
    db.execute(f"""copy (
        select id::bigint as lyrics_id, plain_lyrics as lyrics from lrclib.lyrics
        where plain_lyrics is not null and length(plain_lyrics) >= {MIN_LYRICS} {some}
    ) to '{DATA}/lyrics_text.parquet' (compression zstd)""")
    # Two uploads that open with the same words are the same lyrics.
    db.execute(f"""create or replace table texts as
        select lyrics_id, length(lyrics) as chars, hash(left(norm(left(lyrics, 400)), 80)) as opening
        from '{DATA}/lyrics_text.parquet'""")
    db.execute("""create or replace table uploads as
        select t.id::bigint as track_id, x.lyrics_id, t.artist_name as artist, t.name as title, t.duration::double as duration,
               x.chars, x.opening, artist_key(t.artist_name) as artist_key, first_artist_key(t.artist_name) as first_key,
               title_key(t.name) as title_key
        from lrclib.tracks t join texts x on x.lyrics_id = t.last_lyrics_id::bigint""")
    # Songs that people marked as having no words.
    db.execute("""create or replace table instrumentals as
        select artist_key(t.artist_name) as artist_key, title_key(t.name) as title_key, count(*) as marks
        from lrclib.tracks t join lrclib.lyrics l on l.id = t.last_lyrics_id
        where l.instrumental in ('1', 'true') group by all""")
    db.execute("detach lrclib")
    print(f"{one(db, 'select count(*) from texts'):,} lyrics, {one(db, 'select count(*) from uploads'):,} uploads")


def match(db):
    """Recordings that share an artist and a title with at least one upload."""
    db.execute("""create or replace table matched as
        with strict as (select distinct artist_key, title_key from uploads),
             loose as (select distinct first_key, title_key from uploads)
        select r.*, s.title_key is not null as strict
        from recordings r
        left join strict s on s.artist_key = r.artist_key and s.title_key = r.title_key
        left join loose l on l.first_key = r.first_key and l.title_key = r.title_key
        where s.title_key is not null or (l.title_key is not null and r.first_key <> '')""")
    n, songs_, strict = db.execute("""select count(*), count(distinct (first_key, title_key)),
        count(*) filter (where strict) from matched""").fetchone()
    print(f"{n:,} recordings of {songs_:,} songs have lyrics ({strict:,} matched on the full artist name)")


# ---------------------------------------------------------------------------
# ListenBrainz
# ---------------------------------------------------------------------------

pause = threading.Lock()


def ask(path, mbids):
    """One request, slowing down when ListenBrainz says so."""
    body = json.dumps({"recording_mbids": mbids}).encode()
    headers = {"Content-Type": "application/json", "User-Agent": "music-search-demo/0.1"}
    for attempt in range(8):
        with pause:  # held while waiting, so every thread waits
            pass
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{API}{path}", body, headers), timeout=120) as r:
                answer = json.load(r)
                if int(r.headers.get("X-RateLimit-Remaining", 9)) <= 4:
                    with pause:
                        time.sleep(int(r.headers.get("X-RateLimit-Reset-In", 1)) + 0.2)
                return answer
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429:
                raise
            with pause:
                time.sleep(int(e.headers.get("X-RateLimit-Reset-In") or 2 ** attempt) + 0.5)
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError):
            time.sleep(2 ** attempt)
    raise SystemExit("ListenBrainz keeps failing. Run this step again later: it continues where it stopped.")


def fetch(db, todo_sql, path, table, to_rows, label):
    """Ask about every recording in todo_sql, saving as we go so that a rerun continues."""
    todo = [r[0] for r in db.execute(todo_sql).fetchall()]
    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    part = DATA / f"{table}.part.jsonl"
    with ThreadPoolExecutor(4) as pool, tqdm(total=len(todo), desc=label, unit=" songs", mininterval=30) as bar:
        for start in range(0, len(batches), 40):
            group = batches[start:start + 40]
            with part.open("w") as f:
                for batch, answer in zip(group, pool.map(lambda b: ask(path, b), group)):
                    for row in to_rows(batch, answer):
                        f.write(json.dumps(row) + "\n")
                    bar.update(len(batch))
            db.execute(f"insert into {table} by name select * from read_json('{part}', format = 'newline_delimited')")
    part.unlink(missing_ok=True)


def popularity(db):
    db.execute("create table if not exists popularity (mbid uuid, listeners bigint, plays bigint)")

    def rows(batch, answer):
        found = {a["recording_mbid"]: a for a in answer}
        for mbid in batch:
            a = found.get(mbid, {})
            yield {"mbid": mbid, "listeners": a.get("total_user_count") or 0, "plays": a.get("total_listen_count") or 0}

    fetch(db, "select mbid::varchar from matched where mbid not in (select mbid from popularity)",
          "/popularity/recording", "popularity", rows, "popularity")


def rank(db):
    """One row per song: its most heard recording stands for all of its versions."""
    db.execute("""create or replace table ranked as
        select * from (
            select m.*, p.listeners, p.plays,
                   row_number() over (partition by m.first_key, m.title_key order by p.listeners desc, length(m.title), m.mbid) as n
            from matched m join popularity p using (mbid)
        ) where n = 1 and listeners > 0""")


def details(db):
    rank(db)
    db.execute("create table if not exists details (mbid uuid, seconds double, released varchar)")

    def rows(batch, answer):
        for mbid in batch:
            r = (answer.get(mbid) or {}).get("recording") or {}
            yield {"mbid": mbid, "seconds": r["length"] / 1000 if r.get("length") else None, "released": r.get("first_release_date")}

    fetch(db, f"""select mbid::varchar from (select mbid from ranked order by listeners desc, plays desc, mbid limit {CANDIDATES})
                  where mbid not in (select mbid from details)""", "/metadata/recording/", "details", rows, "details")


# ---------------------------------------------------------------------------
# Choosing the lyrics
# ---------------------------------------------------------------------------

def build(db):
    """For each song, the lyrics most uploads agree on, preferring uploads as long as the recording."""
    rank(db)
    db.execute(f"""create or replace table options as
        select s.mbid, u.lyrics_id, u.opening, u.chars, s.strict and u.artist_key = s.artist_key as same_artist,
               abs(u.duration - d.seconds) as gap, d.seconds, d.released
        from ranked s join details d using (mbid)
        join uploads u on u.title_key = s.title_key and u.first_key = s.first_key
        where not s.strict or u.artist_key = s.artist_key""")
    db.execute(f"""create or replace table chosen as
        with votes as (
            select *, count(*) over (partition by mbid, opening) as agree, count(*) over (partition by mbid) as uploads,
                   count(*) filter (where gap <= {MAX_LENGTH_GAP}) over (partition by mbid, opening) as agree_length
            from options)
        select * from (
            select *, row_number() over (partition by mbid order by agree_length desc, agree desc, gap nulls last, chars desc, lyrics_id) as n
            from votes) where n = 1""")
    # Instrumentals with made-up lyrics, uploads for some other recording, and placeholder text.
    db.execute(f"""create or replace table rejected as
        select c.mbid, case when i.marks >= c.uploads then 'marked instrumental'
                            when c.gap > 2 * {MAX_LENGTH_GAP} and c.agree < {MIN_AGREE} then 'wrong length'
                            when j.opening is not null then 'same text under many titles' end as why
        from chosen c join ranked s using (mbid)
        left join instrumentals i on i.artist_key = s.artist_key and i.title_key = s.title_key
        left join (select opening from (select opening, title_key, count(*) as n from uploads group by all) group by opening
                   having count(*) > {MAX_TITLES} and max(n) < {MAIN_SHARE} * sum(n)
                   intersect
                   select opening from (select opening, first_key, count(*) as n from uploads group by all) group by opening
                   having max(n) < {MAIN_SHARE} * sum(n)) j on j.opening = c.opening
        where why is not null""")
    for why, n in db.execute("select why, count(*) from rejected group by why order by 2 desc").fetchall():
        print(f"  left out {n:,}: {why}")
    db.execute(f"""copy (
        select s.mbid::varchar as mbid, s.title, s.artist, s.album, try_cast(left(c.released, 4) as int) as year,
               s.listeners, s.plays, c.seconds, t.lyrics, c.uploads, c.agree, c.gap as length_gap, s.strict as full_artist_match
        from ranked s join chosen c using (mbid) join '{DATA}/lyrics_text.parquet' t using (lyrics_id)
        where s.mbid not in (select mbid from rejected)
        order by s.listeners desc, s.plays desc, s.mbid
    ) to '{DATA}/songs.parquet' (compression zstd, row_group_size 50000)""")
    n, low = db.execute(f"select count(*), min(listeners) from '{DATA}/songs.parquet'").fetchone()
    print(f"{n:,} songs with lyrics in data/songs.parquet; the least popular has {low:,} listeners")
    if n < SONGS:
        print(f"that is under {SONGS:,}: raise CANDIDATES and run `details build` again")


STEPS = {"songs": (songs, "recordings"), "extract": (extract, "uploads"), "match": (match, "matched"),
         "popularity": (popularity, None), "details": (details, None), "build": (build, None)}


if __name__ == "__main__":
    asked = sys.argv[1:]
    if unknown := set(asked) - set(STEPS):
        raise SystemExit(f"unknown step {', '.join(unknown)}; pick from {', '.join(STEPS)}")
    db = connect()
    for name in asked or STEPS:
        step, table = STEPS[name]
        if not asked and table and has(db, table):
            print(f"{name}: done already")
            continue
        start = time.time()
        step(db)
        print(f"{name}: {time.time() - start:.0f} s", flush=True)
