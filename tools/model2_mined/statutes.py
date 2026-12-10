"""Split selected statute documents from the cleaned laws release into numbered provisions."""
import json
import re
from bisect import bisect_right
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data"
LAWS = ROOT / "Pakistani Laws" / "Cleaned Laws - Version 1"

# Act key -> (exact document title or (primary, fallback...) titles, unit, display name).
# A fallback edition only supplies provision numbers the primary edition's text does not expose.
# The National Accountability Ordinance, Arms Ordinance and Muslim Family Laws Ordinance copies
# are excluded because their marginal notes defeat reliable section splitting.
ACT_DOCUMENTS = {
    "crpc": ("Code of Criminal Procedure 1898", "section", "Code of Criminal Procedure, 1898"),
    "ppc": ("Pakistan Penal Code XLV of 1860", "section", "Pakistan Penal Code, 1860"),
    "cpc": ("Code of Civil Procedure, 1908 (Lexway mirror)", "section", "Code of Civil Procedure, 1908"),
    "qso": ("Qanun e Shahadat Order 1984", "article", "Qanun-e-Shahadat Order, 1984"),
    "constitution": (("Constitution", "Constitution of Pakistan (as modified through 31 July 2004)"), "article", "Constitution of Pakistan, 1973"),
    "ito2001": ("Income Tax Ordinance, 2001 (amended through 30 June 2026)", "section", "Income Tax Ordinance, 2001"),
    "customs": ("Customs Act, 1969 (As amended upto 30th June, 2017)", "section", "Customs Act, 1969"),
    "salestax": ("The Sales Tax Act 1990 (As amended upto 30th June, 2017)", "section", "Sales Tax Act, 1990"),
    "landacq": ("The Land Acquisition Act 1894", "section", "Land Acquisition Act, 1894"),
    "ni": ("THE NEGOTIABLE INSTRUMENTS ACT, 1881", "section", "Negotiable Instruments Act, 1881"),
    "tpa": ("Transfer of Property Act, 1882 (KP Revenue and Estate Department copy)", "section", "Transfer of Property Act, 1882"),
    "excise": ("Federal Excise Act, 2005(As amended upto 30th June, 2017)", "section", "Federal Excise Act, 2005"),
}
HEADER = re.compile(
    r"(?m)^[ \t]*(?:\d{0,2}\s*\[\s*)?(?P<num>\d{1,3})(?:\s*-?\s*(?P<suf>[A-Z]{1,2}))?\s*\.\s*(?:\(1\)\s*)?(?P<head>[A-Z\[(][^\n]{2,160})"
)
# Inline header used only to fill gaps between two accepted line-start headers.
INLINE = re.compile(
    r"(?<![\w(\[/.,-])\s(?P<num>\d{1,3})(?:\s*-?\s*(?P<suf>[A-Z]{1,2}))?\.\s+(?P<head>[A-Z][a-z][^\n]{2,150}?(?:\.\s*[-–—_]|[:–—]))"
)
CITING_WORD = re.compile(r"(?:section|sections|article|articles|rule|rules|clause|under|of|and|or|to|in|s)\s*$", re.I)
MAX_WORDS = 230


def rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def key_of(num, suf):
    return str(int(num)) + (suf or "")


def ordinal(num, suf):
    letters = 0
    for ch in suf or "":
        letters = letters * 27 + (ord(ch) - 64)
    return int(num) * 1000 + letters


def longest_increasing(items):
    """Keep the longest chain of headers whose provision order strictly increases."""
    tails, prev, idx = [], [None] * len(items), []
    for i, item in enumerate(items):
        pos = bisect_right([items[j]["order"] for j in idx], item["order"] - 1e-9)
        if pos == len(idx):
            idx.append(i)
        else:
            idx[pos] = i
        prev[i] = idx[pos - 1] if pos else None
    out, cur = [], idx[-1] if idx else None
    while cur is not None:
        out.append(items[cur])
        cur = prev[cur]
    return out[::-1]


def clip_words(text, limit=MAX_WORDS):
    words = list(re.finditer(r"\S+", text))
    if len(words) <= limit:
        return text
    cut = text[:words[limit - 1].end()]
    ends = list(re.finditer(r"[.;:](?=\s)", cut))
    if ends and ends[-1].end() > len(cut) * 0.6:
        cut = cut[:ends[-1].end()]
    return cut


def segment(document, pages):
    """Return provision records with page locators for one statute document."""
    joined, starts = [], []
    offset = 0
    for page in pages:
        starts.append((offset, page["page"]))
        joined.append(page["text"])
        offset += len(page["text"]) + 2
    full = "\n\n".join(joined)
    candidates = []
    for m in HEADER.finditer(full):
        head = m.group("head")
        if re.match(r"^(?:\d|[A-Z]{2,}\s*$)", head) or len(re.findall(r"[a-z]", head)) < 3:
            continue
        candidates.append({"key": key_of(m.group("num"), m.group("suf")),
                           "order": ordinal(m.group("num"), m.group("suf")),
                           "start": m.start("num"), "match_start": m.start()})
    # Table-of-contents lines are headers followed almost immediately by another header.
    candidates = [c for c, nxt in zip(candidates, candidates[1:] + [None])
                  if len(full[c["start"]:nxt["match_start"] if nxt else len(full)].split()) >= 14]
    chain = longest_increasing(candidates)
    filled = []
    for item, nxt in zip(chain, chain[1:] + [None]):
        filled.append(item)
        stop = nxt["match_start"] if nxt else len(full)
        upper = nxt["order"] if nxt else float("inf")
        gaps = []
        for m in INLINE.finditer(full, item["start"] + 1, stop):
            order = ordinal(m.group("num"), m.group("suf"))
            if not item["order"] < order < upper or CITING_WORD.search(full[max(0, m.start() - 12):m.start() + 1]):
                continue
            gaps.append({"key": key_of(m.group("num"), m.group("suf")), "order": order,
                         "start": m.start("num"), "match_start": m.start("num")})
        filled.extend(longest_increasing(gaps))
    chain = filled
    out = {}
    for item, nxt in zip(chain, chain[1:] + [None]):
        body = full[item["start"]:nxt["match_start"] if nxt else len(full)]
        flat = " ".join(body.split())
        if nxt:
            # Stop at an inline copy of the next provision's number that the header search missed.
            spill = re.search(rf"(?<=[\s\]]){re.escape(nxt['key'][:-len(nxt['key'].lstrip('0123456789'))] or nxt['key'])}"
                              rf"(?:-?{re.escape(nxt['key'].lstrip('0123456789'))})?\.\s+[A-Z(]", flat[20:])
            if spill:
                flat = flat[:20 + spill.start()].rstrip()
        if len(flat.split()) < 8 or item["key"] in out:
            continue
        page_index = bisect_right([s for s, _ in starts], item["start"]) - 1
        page_start, page_no = starts[page_index]
        out[item["key"]] = {
            "number": item["key"],
            "text": clip_words(flat),
            "full_words": len(flat.split()),
            "pdf_page_1_based": page_no,
            "page_char_start": item["start"] - page_start,
        }
    return out


def load_provisions():
    """Act key -> {provision number -> record}."""
    by_title = {}
    for doc in rows(LAWS / "documents.jsonl"):
        by_title.setdefault(doc["title"], doc)
    editions = {act: (spec[0],) if isinstance(spec[0], str) else spec[0] for act, spec in ACT_DOCUMENTS.items()}
    doc_ids = {by_title[t]["document_id"] for titles in editions.values() for t in titles}
    pages = {doc_id: [] for doc_id in doc_ids}
    for page in rows(LAWS / "pages.jsonl"):
        if page["document_id"] in pages:
            pages[page["document_id"]].append(page)
    out = {}
    for act, titles in editions.items():
        _, unit, name = ACT_DOCUMENTS[act]
        merged = {}
        for title in titles:
            doc = by_title[title]
            for number, record in segment(doc, sorted(pages[doc["document_id"]], key=lambda p: p["page"])).items():
                if number in merged:
                    continue
                record.update({"act": act, "unit": unit, "act_name": name, "document_id": doc["document_id"],
                               "source_url": doc["source_url"], "document_title": title})
                merged[number] = record
        out[act] = merged
    return out


if __name__ == "__main__":
    provisions = load_provisions()
    for act, items in provisions.items():
        keys = list(items)
        print(f"{act:12s} {len(items):5d} provisions; first {keys[:5]} last {keys[-5:]}")
