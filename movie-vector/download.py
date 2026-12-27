"""Step 1: get the data. Every feature film with English subtitles.

  1. IMDb's title list and ratings, to know which titles are feature films and how popular they are.
  2. Wikipedia plots, cast, and directors.
  3. The file list of the OpenSubtitles English archive (13.7 GB), read without downloading it.
  4. Join them: one row per movie, with one subtitle file chosen for it.
  5. Tags people gave each movie on MovieLens.
  6. Fetch that one subtitle file per movie with an HTTP range request, and clean it.

Everything lands in data/. Safe to rerun: finished steps and fetched movies are skipped.
"""

import io
import json
import pickle
import re
import struct
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm

import config

DATA = config.DATA
SUBTITLES = DATA / "subtitles"
MOVIES = DATA / "movies.parquet"


# ---------------------------------------------------------------------------
# Reading a remote zip
# ---------------------------------------------------------------------------
# A zip keeps its file list (the central directory) at the end. With HTTP range
# requests we can read that list, then fetch only the files we want.

class HttpRangeFile(io.RawIOBase):
    """A read-only, seekable file backed by HTTP range requests."""

    def __init__(self, url, block_size=1 << 20):
        self.url, self.block_size, self.pos, self.cache = url, block_size, 0, {}
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def _fetch(self, start, end):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        with urllib.request.urlopen(req) as r:
            return r.read()

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        if n >= self.block_size:
            data = self._fetch(self.pos, self.pos + n)
        else:
            data = b""
            while len(data) < n:
                block = (self.pos + len(data)) // self.block_size
                if block not in self.cache:
                    start = block * self.block_size
                    self.cache = {block: self._fetch(start, min(start + self.block_size, self.size))}
                offset = self.pos + len(data) - block * self.block_size
                data += self.cache[block][offset : offset + n - len(data)]
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch_zip_member(url, offset, csize, name):
    """Read one file out of a remote zip: its local header, then its deflated bytes."""
    end = offset + 30 + len(name.encode()) + 512 + csize  # 512: room for the header's extra field
    req = urllib.request.Request(url, headers={"Range": f"bytes={offset}-{end}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        buf = r.read()
    if struct.unpack("<I", buf[:4])[0] != 0x04034B50:
        raise ValueError("not a zip local header")
    method = struct.unpack("<H", buf[8:10])[0]
    name_len, extra_len = struct.unpack("<HH", buf[26:30])
    raw = buf[30 + name_len + extra_len :][:csize]
    return zlib.decompress(raw, -15) if method == 8 else raw


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------

def download(url, path):
    if path.exists():
        return
    print(f"downloading {url}")
    tmp = path.with_suffix(path.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(path)


def list_archive():
    """Save the subtitle archive's file list (586,785 entries, about 70 MB of range requests)."""
    path = DATA / "opus_en_index.pkl"
    if path.exists():
        return
    print("reading the OpenSubtitles file list")
    infos = zipfile.ZipFile(io.BufferedReader(HttpRangeFile(config.OPUS_ZIP), buffer_size=1 << 16)).infolist()
    rows = [(i.filename, i.header_offset, i.compress_size, i.file_size) for i in infos]
    pickle.dump(rows, open(path, "wb"))


# ---------------------------------------------------------------------------
# The movie list
# ---------------------------------------------------------------------------

def subtitle_files():
    """One subtitle file per IMDb id: the upload closest to the median size.

    A popular movie can have over 100 uploads. The largest is often an outlier
    (two languages, or the film twice), the smallest is often partial.
    """
    rows = []
    for name, offset, csize, size in pickle.load(open(DATA / "opus_en_index.pkl", "rb")):
        parts = name.split("/")  # OpenSubtitles/raw/en/<year>/<imdb number>/<subtitle id>.xml
        if len(parts) == 6 and parts[5].endswith(".xml"):
            rows.append(("tt" + parts[4].zfill(7), name, offset, csize, size))
    df = pd.DataFrame(rows, columns=["imdb_id", "zip_name", "zip_offset", "zip_csize", "zip_size"])
    df["candidates"] = df.groupby("imdb_id")["zip_name"].transform("count")
    df["distance"] = (df.zip_size - df.groupby("imdb_id")["zip_size"].transform("median")).abs()
    return df.sort_values("distance").drop_duplicates("imdb_id").drop(columns="distance")


def build_movie_list():
    if MOVIES.exists():
        return
    basics = pd.read_csv(
        DATA / "title.basics.tsv.gz", sep="\t", dtype=str, na_values="\\N", quoting=3,
        usecols=["tconst", "titleType", "primaryTitle", "originalTitle", "isAdult", "startYear", "runtimeMinutes", "genres"],
    )
    films = basics[(basics.titleType == "movie") & (basics.isAdult != "1")]
    films = films.rename(columns={"tconst": "imdb_id", "primaryTitle": "title", "originalTitle": "original_title"})
    ratings = pd.read_csv(DATA / "title.ratings.tsv.gz", sep="\t", dtype={"tconst": str}).rename(
        columns={"tconst": "imdb_id", "averageRating": "rating", "numVotes": "votes"})
    wiki = pd.read_csv(
        DATA / "wiki_movie_plots.csv", usecols=["imdb_id", "plot", "actors", "directors", "wikipedia_link"]
    ).drop_duplicates("imdb_id")

    df = subtitle_files().merge(films, on="imdb_id").merge(ratings, on="imdb_id", how="left").merge(wiki, on="imdb_id", how="left")
    df["year"] = pd.to_numeric(df.startYear, errors="coerce").astype("Int64")
    df["runtime"] = pd.to_numeric(df.runtimeMinutes, errors="coerce").astype("Int64")
    df["votes"] = df.votes.fillna(0).astype(int)
    df["genres"] = df.genres.fillna("").map(lambda g: [x for x in g.split(",") if x])
    for col in ("actors", "directors"):
        df[col] = df[col].fillna("").map(lambda s: [x.strip() for x in s.split(",") if x.strip()])
    df = df.drop(columns=["titleType", "isAdult", "startYear", "runtimeMinutes"])
    # Most popular first. The order also fixes each movie's number, used in its point ids.
    df = df.sort_values(["votes", "imdb_id"], ascending=[False, True]).reset_index(drop=True)
    df.to_parquet(MOVIES)
    print(f"{len(df)} movies, {df['plot'].notna().sum()} with a Wikipedia plot")


def load_movies():
    movies = pd.read_parquet(MOVIES)
    if WIKIPEDIA.exists():  # premise summaries, and plots the plot dataset is missing
        wiki = pd.read_parquet(WIKIPEDIA)
        movies = movies.merge(wiki[["imdb_id", "summary", "wiki_plot"]], on="imdb_id", how="left")
        movies["plot"] = movies["plot"].fillna(movies.pop("wiki_plot"))
    if MOVIELENS.exists():
        movies = movies.merge(pd.read_parquet(MOVIELENS), on="imdb_id", how="left")
    return movies


# ---------------------------------------------------------------------------
# Wikipedia: the opening paragraph says what a movie is about in a few lines,
# the way people describe it. The plot dataset also misses a third of the movies;
# fill those plots from the article's Plot section. Both come from Wikimedia's
# snapshot of English Wikipedia: 41 files, read one at a time and then deleted.
# ---------------------------------------------------------------------------

WIKIPEDIA = DATA / "wikipedia.parquet"
PLOT_HEADINGS = {"plot", "plot summary", "synopsis", "story", "premise", "summary"}


def sections(text):
    """Split an article into (heading, body) pairs. The introduction has heading "".

    In the snapshot a heading is a short line of its own, without end punctuation.
    """
    out, heading, body = [], "", []
    for line in text.split("\n"):
        stripped = line.strip()
        if 0 < len(stripped) < 60 and not stripped.endswith((".", "!", "?", '"', ":", ")")) and len(stripped.split()) <= 6:
            out.append((heading, " ".join(" ".join(body).split())))
            heading, body = stripped.lower(), []
        else:
            body.append(line)
    out.append((heading, " ".join(" ".join(body).split())))
    return out


def lead_and_plot(text):
    parts = sections(text)
    # The introduction: everything before the first real heading. A short first line can look like
    # a heading, so take the first substantial text among the opening parts.
    lead = next((body for _, body in parts[:3] if len(body) > 150), "")[:1500]
    plot = next((body for heading, body in parts if heading in PLOT_HEADINGS and body), None)
    return lead or None, plot


def candidate_titles(m):
    """English Wikipedia names films "Title (1980 film)", "Title (film)" or just "Title"."""
    year = "" if pd.isna(m.year) else str(int(m.year))
    guesses = ([f"{m.title} ({year} film)"] if year else []) + [f"{m.title} (film)", m.title]
    if isinstance(m.wikipedia_link, str):  # the plot dataset's link first; articles get renamed, so guesses after
        return [urllib.parse.unquote(m.wikipedia_link.rsplit("/wiki/", 1)[1]).replace("_", " ")] + guesses
    return guesses


def looks_like(m, lead):
    """A guessed article counts only if it calls itself a film from about the right year."""
    if pd.isna(m.year):
        return "film" in lead
    return "film" in lead and any(str(int(m.year) + d) in lead for d in (-1, 0, 1))


def fetch_wikipedia():
    if WIKIPEDIA.exists():
        return
    movies = pd.read_parquet(MOVIES)
    candidates = {m.imdb_id: candidate_titles(m) for m in movies.itertuples()}
    wanted = {t for ts in candidates.values() for t in ts}
    found = {}  # title -> (lead paragraph, plot section)
    shard = DATA / "wikipedia_shard.parquet"
    for k in tqdm(range(config.WIKI_SHARDS), desc="wikipedia snapshot"):
        download(config.WIKI_SNAPSHOT.format(k=k, n=config.WIKI_SHARDS), shard)
        pages = pd.read_parquet(shard, columns=["title", "text"])
        for title, text in zip(pages.title, pages.text):
            if title in wanted:
                found[title] = lead_and_plot(text)
        shard.unlink()

    rows = []
    for m in movies.itertuples():
        linked = isinstance(m.wikipedia_link, str)
        for n, title in enumerate(candidates[m.imdb_id]):
            if title in found and ((linked and n == 0) or looks_like(m, found[title][0] or "")):
                lead, plot = found[title]
                rows.append({"imdb_id": m.imdb_id, "wiki_title": title, "summary": lead or None, "wiki_plot": plot})
                break
    df = pd.DataFrame(rows)
    df.to_parquet(WIKIPEDIA)
    print(f"{len(df)} articles found, {df.summary.notna().sum()} summaries, {df.wiki_plot.notna().sum()} plots")


# The snapshot misses some articles (Phone Booth, Innerspace, Alice in Wonderland from 1951).
# Ask Wikipedia's API for those introductions only: 20 articles per request, and no more than
# 10 requests a minute, the limit for clients that do not send contact details.
WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_GAPS_MIN_VOTES = 1000  # guess titles only for movies at least this well known


def wikipedia_intros(titles):
    """Opening sections of these articles, following redirects. Slow on purpose."""
    found = {}
    for k in tqdm(range(0, len(titles), 20), desc="wikipedia gaps", mininterval=30):
        batch = titles[k:k + 20]
        params = {"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": 20,
                  "redirects": 1, "format": "json", "formatversion": 2, "titles": "|".join(batch)}
        req = urllib.request.Request(WIKI_API + "?" + urllib.parse.urlencode(params), headers={"User-Agent": "movie-vector-demo/0.1"})
        for attempt in range(6):
            time.sleep(6.5)  # stay under 10 requests a minute
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    res = json.load(r)["query"]
                break
            except Exception as e:
                wait = getattr(e, "headers", None) and e.headers.get("Retry-After")
                time.sleep(int(wait) if wait and wait.isdigit() else 60)
        else:
            continue
        renamed = {x["from"]: x["to"] for x in res.get("normalized", []) + res.get("redirects", [])}
        pages = {p["title"]: p.get("extract", "") for p in res.get("pages", [])}
        for t in batch:
            text = pages.get(renamed.get(renamed.get(t, t), renamed.get(t, t)), "")
            if text:
                found[t] = " ".join(text.split())[:1500]
    return found


def fill_wikipedia_gaps():
    wiki = pd.read_parquet(WIKIPEDIA)
    if "source" in wiki.columns and (wiki.source == "api").any():
        return
    movies = pd.read_parquet(MOVIES)
    missing = movies[~movies.imdb_id.isin(wiki.dropna(subset=["summary"]).imdb_id)]
    missing = missing[missing.wikipedia_link.notna() | (missing.votes >= WIKI_GAPS_MIN_VOTES)]
    candidates = {m.imdb_id: candidate_titles(m) for m in missing.itertuples()}
    intros = wikipedia_intros(list(dict.fromkeys(t for ts in candidates.values() for t in ts)))
    rows = []
    for m in missing.itertuples():
        linked = isinstance(m.wikipedia_link, str)
        for n, title in enumerate(candidates[m.imdb_id]):
            lead = intros.get(title)
            if lead and "may refer to" not in lead[:200] and ((linked and n == 0) or looks_like(m, lead)):
                rows.append({"imdb_id": m.imdb_id, "wiki_title": title, "summary": lead, "wiki_plot": None, "source": "api"})
                break
    wiki["source"] = "snapshot"
    wiki = pd.concat([wiki[~wiki.imdb_id.isin([r["imdb_id"] for r in rows])], pd.DataFrame(rows)], ignore_index=True)
    wiki.to_parquet(WIKIPEDIA)
    print(f"{len(rows)} introductions filled from the API")


# ---------------------------------------------------------------------------
# MovieLens tags: short descriptions typed by people, like "talking animals" or
# "dog killing". Plots tell what happens; tags say what people remember.
# ---------------------------------------------------------------------------

MOVIELENS = DATA / "movielens.parquet"
# Notes to self rather than descriptions: disc formats, watch lists, ratings, credits scenes.
TAG_JUNK = re.compile(r"\b(bd-?r|bd-video|dvds?|dvd-video|blu-?ray|vhs|betamax|clv|divx|4k|70mm|own(ed)?|seen|rewatch|"
                      r"filmaffinity|bechdel|imdb|netflix|watchlist|to see|can't remember|didn't finish|"
                      r"\w*creditsstinger)\b")


def fetch_tags():
    """Tags per movie, most used first. Reads 19 MB of a 239 MB zip with range requests."""
    if MOVIELENS.exists():
        return
    print("reading MovieLens tags")
    archive = zipfile.ZipFile(io.BufferedReader(HttpRangeFile(config.MOVIELENS_ZIP), buffer_size=1 << 20))
    tags = pd.read_csv(archive.open("ml-32m/tags.csv"), usecols=["userId", "movieId", "tag"], dtype={"tag": str})
    links = pd.read_csv(archive.open("ml-32m/links.csv"), usecols=["movieId", "imdbId"], dtype={"imdbId": str})
    tags["imdb_id"] = "tt" + tags.movieId.map(links.set_index("movieId").imdbId)
    tags = tags[tags.imdb_id.isin(pd.read_parquet(MOVIES, columns=["imdb_id"]).imdb_id)].dropna(subset=["tag"])
    tags["tag"] = tags.tag.str.lower().str.replace(":", " ").str.split().str.join(" ")
    tags = tags[tags.tag.str.contains("[a-z]") & (tags.tag.str.len() < 60) & ~tags.tag.str.contains(TAG_JUNK)]
    # A tag only one person ever used is usually private shorthand.
    people = tags.groupby("tag").userId.nunique()
    tags = tags[tags.tag.map(people) > 1]
    counts = tags.groupby(["imdb_id", "tag"]).userId.nunique().rename("n").reset_index()
    counts["people"] = counts.tag.map(people)
    counts = counts.sort_values(["imdb_id", "n", "people", "tag"], ascending=[True, False, False, True])
    counts.groupby("imdb_id").tag.apply(lambda t: list(t)[: config.MAX_TAGS]).rename("tags").reset_index().to_parquet(MOVIELENS)


# ---------------------------------------------------------------------------
# Subtitles
# ---------------------------------------------------------------------------

JUNK = re.compile(r"subtitl|caption|opensubtitles|www\.|https?://|\.(com|net|org)\b|synced|sync by|ripped by|encoded by", re.I)
SOUNDS = re.compile(r"\[[^\]]*\]|\([A-Z][A-Z\s,'-]+\)|[♪♫#]")  # [door slams], (LAUGHING), music notes
TAGS = re.compile(r"<[^>]+>|\{[^}]*\}")                      # <i>, {\an8}
SPEAKER = re.compile(r"^[A-Z][A-Z .'-]{1,20}:\s*")           # "JOHN: ..." in files for the hard of hearing


def clean_lines(xml_bytes):
    """Spoken lines only: no credits, links, sound cues, tags, or repeats."""
    lines = []
    for s in ET.fromstring(xml_bytes).iter("s"):
        text = " ".join("".join(s.itertext()).split())
        text = SPEAKER.sub("", SOUNDS.sub(" ", TAGS.sub(" ", text)))
        text = " ".join(text.split()).strip(" -")
        if len(text) < 2 or JUNK.search(text) or (lines and lines[-1] == text):
            continue
        lines.append(text)
    return lines


def fetch_one(row):
    path = SUBTITLES / f"{row.imdb_id}.txt"
    if path.exists():
        return None
    error = None
    for _ in range(3):
        try:
            lines = clean_lines(fetch_zip_member(config.OPUS_ZIP, row.zip_offset, row.zip_csize, row.zip_name))
            tmp = path.with_suffix(".tmp")
            tmp.write_text("\n".join(lines))
            tmp.rename(path)
            return None
        except Exception as e:  # a network blip, or a broken file
            error = e
    return f"{row.imdb_id}: {error}"


def fetch_subtitles(limit=None):
    SUBTITLES.mkdir(parents=True, exist_ok=True)
    rows = list(load_movies().head(limit).itertuples()) if limit else list(load_movies().itertuples())
    failures = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for f in tqdm(as_completed([pool.submit(fetch_one, r) for r in rows]), total=len(rows), desc="subtitles", mininterval=10):
            if (msg := f.result()) is not None:
                failures.append(msg)
    print(f"{len(failures)} movies without subtitles (broken files)")
    for msg in failures[:10]:
        print("  ", msg)


def read_subtitles(imdb_id):
    path = SUBTITLES / f"{imdb_id}.txt"
    return path.read_text().splitlines() if path.exists() else []


def run(limit=None):
    DATA.mkdir(parents=True, exist_ok=True)
    download(config.IMDB_BASICS, DATA / "title.basics.tsv.gz")
    download(config.IMDB_RATINGS, DATA / "title.ratings.tsv.gz")
    download(config.WIKI_PLOTS, DATA / "wiki_movie_plots.csv")
    list_archive()
    build_movie_list()
    if limit:  # a quick try: plots come from the dataset above, so skip the hour and a half for introductions
        print("skipping Wikipedia introductions (run without --limit to get them)")
    else:
        fetch_wikipedia()
        fill_wikipedia_gaps()
    fetch_tags()
    fetch_subtitles(limit)
