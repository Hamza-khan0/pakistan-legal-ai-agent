"""Normalization, document screening and case-family signals."""
from collections import Counter, defaultdict
from hashlib import sha256
import re
import unicodedata

import numpy as np

DOCKET_TYPES = {
    "civil appeal": "ca", "civil petition": "cp", "criminal appeal": "crla",
    "criminal petition": "crlp", "constitution petition": "constp", "constitutional petition": "constp",
    "writ petition": "wp", "civil revision": "cr", "criminal revision": "crlr",
    "civil review petition": "crp", "criminal review petition": "crlrp", "human rights case": "hrc",
    "suo motu case": "smc", "suo moto case": "smc", "c.a.": "ca", "c.p.": "cp",
    "crl.a.": "crla", "crl.p.": "crlp", "c.p.l.a.": "cpla", "w.p.": "wp",
}
DOCKET = re.compile(r"\b(" + "|".join(re.escape(x) for x in sorted(DOCKET_TYPES, key=len, reverse=True)) +
                    r")s?\s*(?:nos?\.?\s*)?(\d+)\s*(?:[-(]\s*([a-z])\s*\)?)?\s*(?:of|/)\s*((?:19|20)\d{2})\b", re.I)
JUDICIAL = re.compile(r"\b(court|judgment|judgement|justice|tribunal|petitioner|appellant|defendant|plaintiff|prosecution)\b", re.I)


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def clean(text):
    text = unicodedata.normalize("NFC", text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f\u200b\ufeff]", " ", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    return re.sub(r"\n(?: *\n){2,}", "\n\n", re.sub(r" *\n *", "\n", text)).strip()


def screening(row, text):
    if row.get("metadata_only"):
        return "index entry without judgment text"
    if row.get("extraction_error"):
        return "download or extraction failed"
    words = text.split()
    if len(words) < 100:
        return "fewer than 100 words"
    if (row["text"].count("\x00") + text.count("\ufffd")) / max(1, len(text)) > .003:
        return "damaged character encoding"
    if sum(c.isalpha() for c in text) / len(text) < .48 or sum(len(w) == 1 for w in words) / len(words) > .35:
        return "low text quality"
    if len(row.get("sparse_pages", [])) > .2 * row.get("pages", 1):
        return "too many pages with little extractable text"
    if not JUDICIAL.search(text[:12000]) and not re.search(r"عدالت|فیصلہ", text[:12000]):
        return "judicial text requires confirmation"
    if row["court"] == "Supreme Court of Pakistan" and re.search(r"\b(?:INDIA|BANGLADESH)\b", text[:130], re.I) and "pakistan" not in text[:200].lower():
        return "court heading conflicts with source attribution"
    return None


def normalized(text):
    return "".join(c for c in text.casefold() if c.isalnum())


def docket_key(text):
    header = re.split(r"\b(?:against the|on appeal (?:from|against)|arising (?:from|out of))\b", " ".join(text[:2000].lower().split()), 1)[0]
    found = DOCKET.search(header)
    if found:
        kind, number, seat, year = found.groups()
        return f"{DOCKET_TYPES[kind]}-{number}-{seat or ''}-{year}"
    return None


def sketch(flat):
    # Bottom-k distinct hashes of 23-byte shingles sampled every character.
    # Compute rolling polynomial hashes with vectorized Horner steps on overlapping views.
    data = np.frombuffer(flat.encode(), dtype=np.uint8)
    width = 23
    size = len(data) - width + 1
    if size <= 0:
        return frozenset()
    hashes = np.zeros(size, dtype=np.uint64)
    for offset in range(width):
        hashes *= np.uint64(257)
        hashes += data[offset:offset + size]
    hashes ^= hashes >> np.uint64(30)
    hashes *= np.uint64(0xbf58476d1ce4e5b9)
    hashes ^= hashes >> np.uint64(27)
    unique = np.unique(hashes)
    return frozenset(map(int, unique[:96]))


class Families:
    def __init__(self):
        self.parent = {}
        self.index = defaultdict(list)
        self.keys = {}
        self.signatures = {}

    def find(self, key):
        self.parent.setdefault(key, key)
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def join(self, left, right):
        a, b = sorted((self.find(left), self.find(right)))
        self.parent[b] = a

    def register(self, doc_id, court, key):
        if key:
            group_key = (court, key)
            self.join(doc_id, self.keys.setdefault(group_key, doc_id))

    def add(self, doc_id, flat):
        features = sketch(flat)
        counts = Counter(key for value in features for key in self.index[value])
        for other, matches in counts.items():
            if matches < 30:
                continue
            prior = self.signatures[other]
            bottom = sorted(features | prior)[:96]
            similarity = sum(n in features and n in prior for n in bottom) / len(bottom)
            if similarity >= .70:
                self.join(doc_id, other)
        for value in features:
            self.index[value].append(doc_id)
        self.signatures[doc_id] = features


PRIVATE = re.compile(r"\b(?:\d{5}[- ]\d{7}[- ]\d|(?:\+92[- ]?|0)3\d{2}[- ]?\d{7}|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,})\b")


def mask(text):
    return PRIVATE.sub("[redacted]", text)
