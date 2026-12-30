"""Match misheard lyrics, like "sweet dreams are made of cheese", to what was really sung.

A misheard line is wrong in its words and in its meaning, but close in its sound. So lyrics are written out as sounds
with the CMU Pronouncing Dictionary, without the gaps between words, because that is where mishearing happens:
"kiss the sky" and "kiss this guy" are almost the same string. Sounds that are easy to mix up count as one: S and Z, T and D.
Every run of three to five sounds is then a keyword, and Qdrant matches them like any other sparse vector.
"""

import re
import urllib.request
import zlib
from collections import Counter
from functools import lru_cache

import config

SOURCE = "https://raw.githubusercontent.com/cmusphinx/cmudict/HEAD/cmudict.dict"
DICTIONARY = config.DATA / "cmudict" / "cmudict.dict"

ALIKE = {s: name for name, group in {
    "p": "P B", "t": "T D TH DH", "k": "K G", "f": "F V", "s": "S Z", "x": "SH ZH CH JH", "m": "M N NG", "l": "L", "r": "R ER",
    "w": "W", "y": "Y", "i": "IY IH EY", "e": "EH AE", "a": "AA AH AO AW AY", "o": "OW OY UH UW", "": "HH",
}.items() for s in group.split()}
# Rough letter sounds, for words that are not in the dictionary.
LETTERS = [("ch", "x"), ("sh", "x"), ("th", "t"), ("ph", "f"), ("ck", "k"), ("ng", "m"), ("oo", "o"), ("ee", "i"), ("ea", "i"),
           ("b", "p"), ("c", "k"), ("d", "t"), ("g", "k"), ("j", "x"), ("n", "m"), ("q", "k"), ("u", "a"), ("v", "f"), ("x", "ks"),
           ("y", "i"), ("z", "s"), ("h", "")]


@lru_cache(maxsize=1)
def dictionary():
    if not DICTIONARY.exists():
        DICTIONARY.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SOURCE, timeout=60) as r:
            DICTIONARY.write_bytes(r.read())
    out = {}
    for line in DICTIONARY.open(encoding="utf-8"):
        word, *phones = line.split("#")[0].split()
        if "(" not in word:  # the first pronunciation only
            out[word] = "".join(ALIKE[re.sub(r"\d", "", p)] for p in phones)
    return out


def spoken(text):
    """The text as one string of rough sounds."""
    out = []
    for word in re.findall(r"[a-z']+", text.lower().replace("’", "'")):
        known = dictionary().get(word) or dictionary().get(word.strip("'"))
        if known is None:
            known = word.replace("'", "")
            for letters, sound in LETTERS:
                known = known.replace(letters, sound)
        out.append(known)
    return re.sub(r"(.)\1+", r"\1", "".join(out))  # "this sky": two S sounds in a row are heard as one


def vector(text):
    """A sparse vector of every run of three to five sounds, or None if the text is too short to match."""
    s = spoken(text)
    runs = Counter(s[i:i + n] for n in (3, 4, 5) for i in range(len(s) - n + 1))
    if len(runs) < 6:
        return None
    return {"indices": [zlib.crc32(r.encode()) for r in runs], "values": [1.0] * len(runs)}


def misheard_part(q):
    """What the person thinks was sung: the quoted words, or a whole description if it is short enough to be a line."""
    quoted = [x for x in re.findall(r"[\"“”]([^\"“”]{8,200})[\"“”]", q) if len(x.split()) >= 3]
    if quoted:
        return " ".join(quoted)
    return q if len(q.split()) <= 10 else None
