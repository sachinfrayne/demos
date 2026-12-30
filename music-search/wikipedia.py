"""Get the English Wikipedia article of each song, sorted into what people remember.

Asks Wikipedia's API for the likely titles, checks that the article is about this song by this artist,
and keeps the sections worth searching. Saved in data/articles.jsonl; songs already looked up are skipped.
"""

import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

import duckdb
import mwparserfromhell
from tqdm import tqdm

import config

API = "https://en.wikipedia.org/w/api.php"
MISHEARD = config.DATA.parent / "misheard.json"  # its songs are always loaded, popular or not
ARTICLES = config.DATA / "articles.jsonl"
PAUSE = 6.5  # seconds between requests: the limit is 10 a minute for clients that do not send contact details

# Section headings, by the kind of memory they answer. The first match wins.
SKIP = re.compile(r"chart|certif|sales|track listing|personnel|credits|reference|external|see also|notes|release history|"
                  r"commercial performance|reception|accolade|award|ranking|formats|bibliography|sources|citations|further")
HEADINGS = [
    ("video", re.compile(r"video|visuali[sz]er")),
    ("sound", re.compile(r"composition|musical|music$|^music|production|recording|structure|arrangement|instrument|sound|style")),
    ("heard", re.compile(r"live|performance|culture|media|usage|^use|uses|appearance|legacy|advert|sport|film|television|soundtrack|impact|sampl")),
    ("about", re.compile(r"lyric|theme|meaning|interpretation|background|writing|inspiration|content|history|origin|overview|synopsis|title")),
]


def norm(s):
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if c.isalnum())


def lead_artist(artist):
    return re.split(r"\s+(?:feat\.?|ft\.?|featuring|starring)\s+", artist, flags=re.I)[0]


def titles(song):
    """Wikipedia names songs "Title (Artist song)", "Title (song)" or just "Title"."""
    t = song["title"].replace("’", "'").replace("‐", "-").replace("“", "").replace("”", "").split(" / ")[0]
    artist = lead_artist(song["artist"]).replace("’", "'").replace("‐", "-")
    return [f"{t} ({artist} song)", f"{t} (song)", t]


def ask(names):
    """Wikitext of up to 50 articles, following redirects. Returns {asked title: (real title, text)}."""
    params = {"action": "query", "prop": "revisions", "rvprop": "content", "rvslots": "main", "redirects": 1,
              "format": "json", "formatversion": 2, "maxlag": 5, "titles": "|".join(names)}
    pages, renamed, more = {}, {}, {}
    while True:
        req = urllib.request.Request(API, urllib.parse.urlencode({**params, **more}).encode(), {"User-Agent": "music-search-demo/0.1"})
        for attempt in range(6):
            time.sleep(PAUSE)
            try:
                with urllib.request.urlopen(req, timeout=90) as r:
                    answer = json.load(r)
                if "query" in answer:
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                wait = getattr(e, "headers", None) and e.headers.get("Retry-After")
                time.sleep(int(wait) if wait and wait.isdigit() else 30)
        else:
            raise SystemExit("Wikipedia keeps failing. Run this again later: it continues where it stopped.")
        q = answer["query"]
        renamed.update({x["from"]: x["to"] for x in q.get("normalized", []) + q.get("redirects", [])})
        for p in q.get("pages", []):
            if p.get("revisions"):
                pages[p["title"]] = p["revisions"][0]["slots"]["main"]["content"]
        more = answer.get("continue")
        if not more:
            break
    found = {}
    for name in names:
        real = name
        for _ in range(3):
            real = renamed.get(real, real)
        if real in pages:
            found[name] = (real, pages[real])
    return found


def is_about(song, wikitext):
    """The article has a song infobox that names this artist (covers get an infobox of their own)."""
    artist = norm(re.split(r"\s*[,&;/]\s*", lead_artist(song["artist"]))[0])
    artist = artist.removeprefix("the")
    for box in re.finditer(r"\{\{\s*Infobox (?:song|single)", wikitext, re.I):
        named = re.search(r"\|\s*artist\s*=([^\n]*(?:\n\s*[*}][^\n]*)*)", wikitext[box.start():box.start() + 4000])
        if named and artist in norm(named.group(1)):
            return True
    return False


def plain(section):
    """Readable text of a section, without footnotes, tables, files, or quoted lyrics."""
    code = mwparserfromhell.parse(section)
    for tag in code.filter_tags(matches=lambda t: str(t.tag).lower() in ("ref", "table", "gallery", "poem", "blockquote", "score", "math")):
        try:
            code.remove(tag)
        except ValueError:
            pass  # it was inside something already removed
    for link in code.filter_wikilinks(matches=lambda x: re.match(r"\s*(file|image|category):", str(x.title), re.I)):
        try:
            code.remove(link)
        except ValueError:
            pass
    return " ".join(code.strip_code().split())


def sort_sections(wikitext):
    """{kind: text}. A subsection belongs to its parent's kind unless its own heading says otherwise."""
    out, parents = {}, {}
    # Split on heading lines: a parser loses every heading after an unclosed tag.
    parts = re.split(r"(?m)^(={2,6})\s*(.+?)\s*\1\s*(?:<!--.*?-->)?\s*$", wikitext)
    sections = [(0, "", parts[0])] + [(len(parts[i]), parts[i + 1].lower(), parts[i + 2]) for i in range(1, len(parts), 3)]
    for level, name, body in sections:
        if not level:
            kind = "about"
        else:
            parents = {k: v for k, v in parents.items() if k < level}
            inherited = parents[max(parents)] if parents else None
            if SKIP.search(name) or inherited == "skip":
                kind = "skip"
            else:
                kind = next((k for k, pattern in HEADINGS if pattern.search(name)), inherited)
            parents[level] = kind
        if kind in config.KINDS:
            text = plain(body)
            if len(text) > 60:
                out[kind] = f"{out[kind]} {text}" if kind in out else text
    return out


def run(limit):
    songs = [dict(zip(("mbid", "title", "artist"), r)) for r in duckdb.sql(
        f"""select mbid, title, artist from '{config.DATA}/songs.parquet'
            qualify row_number() over (order by listeners desc, plays desc, mbid) <= {limit}
                or (title, artist) in (select (song, artist) from '{MISHEARD}')""").fetchall()]
    done = {json.loads(line)["mbid"] for line in ARTICLES.open()} if ARTICLES.exists() else set()
    songs = [s for s in songs if s["mbid"] not in done]
    for start in tqdm(range(0, len(songs), 200), desc="wikipedia", unit=" x200 songs"):
        left, rows = songs[start:start + 200], []
        for n in range(3):  # most exact title first, so later rounds ask about fewer songs
            names = list(dict.fromkeys(titles(s)[n] for s in left))
            found = {}
            for k in range(0, len(names), 50):
                found.update(ask(names[k:k + 50]))
            still = []
            for s in left:
                title, text = found.get(titles(s)[n], (None, ""))
                if title and is_about(s, text):
                    rows.append({"mbid": s["mbid"], "article": title, **sort_sections(text)})
                else:
                    still.append(s)
            left = still
        rows += [{"mbid": s["mbid"], "article": None} for s in left]
        with ARTICLES.open("a") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
