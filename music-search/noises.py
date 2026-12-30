"""Match typed noises, like "dun dun dun" or "na na na", to the ones a song sings.

People spell the same noise in many ways, so each syllable is reduced to a rough sound: "dun", "dum" and "tum"
are all D-n. A run of three or more such syllables counts as a noise. This works only for noises that are in the
lyrics: a guitar riff has no words, so typing it finds nothing here.
"""

import math
import re
import zlib
from collections import Counter

SOUNDS = {"d": "D", "t": "D", "b": "B", "p": "B", "g": "G", "k": "G", "c": "G", "n": "N", "m": "M", "l": "L", "r": "R",
          "y": "Y", "j": "J", "w": "W", "s": "S", "z": "S", "h": "H", "f": "F", "v": "F"}
SYLLABLE = re.compile(r"(sh|[bcdfghjklmnprstvwyz]?)([aeiou]+h?|y)((?:m+|n+|ng|p|b|w|y)(?![aeiou]))?")
WORDS = set("a i he we me be the to go my by you are is in on at am an if it of or us up".split())


def syllables(word):
    """Rough sounds of a made-up word, or None for a word that is not a noise: "nananana" is N N N N."""
    word = re.sub(r"(.)\1{2,}", r"\1\1", word)
    if word in WORDS or not word.isascii():
        return None
    if re.fullmatch(r"h?m+h*m*", word):
        return ["M"]
    out, at = [], 0
    while at < len(word):
        m = SYLLABLE.match(word, at)
        if not m:
            return None
        start, vowel, end = m.groups()
        front = "i" if re.match(r"e|i|y", vowel) else "o" if vowel.startswith("oo") else "a"
        out.append("S" + front if start == "sh" else SOUNDS.get(start, "") + front + ("n" if end and end[0] in "mn" else ""))
        at = m.end()
    # One short syllable, or the same one again and again. "Jude" is neither.
    return out if len(out) == 1 or len(set(out)) == 1 else None


def noises(text):
    """Every syllable that sits in a run of noises, in order: at least three, with few different sounds."""
    words = re.findall(r"[^\W\d_]+", re.sub(r"['’]", "", text.lower()))
    found, run = [], []

    def close():
        repeats = any(a == b for a, b in zip(run, run[1:]))
        if len(run) >= 3 and repeats and len(set(run)) <= max(2, len(run) // 3):
            found.extend(run)
        run.clear()

    for word in words:
        s = syllables(word)
        if s is None:
            close()
        else:
            run.extend(s)
    close()
    return found


def vector(text):
    """A sparse vector of single sounds and pairs of sounds, or None if there is no noise in the text.

    Its length grows with the amount of noise: "na na na" should find the song that sings it 190 times.
    """
    run = noises(text)
    if not run:
        return None
    counts = Counter(run) + Counter(a + "-" + b for a, b in zip(run, run[1:]))
    weights = {zlib.crc32(k.encode()): 1 + math.log(n) for k, n in counts.items()}
    size = math.sqrt(sum(w * w for w in weights.values()))
    amount = math.log2(1 + len(run))
    return {"indices": list(weights), "values": [amount * w / size for w in weights.values()]}
