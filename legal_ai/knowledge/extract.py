"""Conservative boundaries and extractive labels. All spans index the source string."""
import re
from bisect import bisect_right
from datetime import datetime

from tools.model2_mined.statutes import ACT_DOCUMENTS, longest_increasing, ordinal

TITLES = {name: act for act, (names, _, _) in ACT_DOCUMENTS.items()
          for name in ([names] if isinstance(names, str) else names)}
TITLES["Constitution of Pakistan (amended through 21 November 2025, KP Assembly copy)"] = "constitution"
COURTS = {
    "Supreme Court of Pakistan": ("Federal", "supreme"),
    "Federal Constitutional Court of Pakistan": ("Federal", "constitutional"),
    "Sindh High Court": ("Sindh", "high"),
    "Lahore High Court": ("Punjab", "high"),
    "Peshawar High Court": ("Khyber Pakhtunkhwa", "high"),
    "Federal Service Tribunal": ("Federal", "tribunal"),
    "Unverified district court": (None, "district_unverified"),
}
HEADER = re.compile(
    r"(?m)^[ \t]*(?:\d{0,3}[ \t]*\[[ \t]*)?(\d{1,3})(?:[ \t]*[-–]?[ \t]*([A-Z]{1,2}))?"
    r"[ \t]*[.:][ \t]*[-–—_]*[ \t]*(?:\(1\)\s*)?[\[(]*([A-Z][^\n]{2,160})"
)
CHAPTER = re.compile(r"(?im)^[ \t]*CHAPTER[ \t-]+[IVXLCDM0-9]+[ \t]*$")
SCHEDULE = re.compile(r"(?im)^[ \t]*(?:THE +)?(?:(?:FIRST|SECOND|THIRD|FOURTH|FIFTH) +)?"
                      r"(?:SCHEDULES?|APPENDICES|APPENDIX|ANNEXURE)(?: +[A-Z0-9IVX-]+)?[ \t]*$")
CUES = {
    "facts": r"brief facts|facts of (?:the|this) case|factual (?:matrix|background)|prosecution case|case of the (?:petitioner|applicant)",
    "issues": r"question (?:of law|before|for|which|that)|issue (?:is|for|before)|whether\b",
    "reasoning": r"we (?:find|observe|have considered|have heard)|i (?:find|have heard)|in (?:our|my) (?:view|opinion)|for the (?:foregoing|following) reasons",
    "holding": r"we (?:hold|allow|dismiss)|hereby (?:allowed|dismissed|disposed|set aside)|(?:appeal|petition|application|suit) (?:is|stands) (?:allowed|dismissed|disposed|rejected)",
}
MARKERS = re.compile("|".join(f"(?P<{name}>\\b(?:{pattern}))" for name, pattern in CUES.items()), re.I)


def judgment_spans(text):
    """Candidate paragraphs only. Silence means the role is unknown."""
    spans = []
    seen = set()
    for paragraph in re.finditer(r"[^\n]+(?:\n(?!\n|\d+[.)]\s)[^\n]+)*", text):
        for match in MARKERS.finditer(paragraph.group()):
            label = match.lastgroup
            anchor = paragraph.start() + match.start()
            previous = text.rfind(". ", paragraph.start(), anchor)
            start = previous + 2 if previous >= 0 else paragraph.start()
            end = text.find(". ", anchor, paragraph.end())
            span = (label, start, end + 1 if end >= 0 else paragraph.end())
            if span not in seen:
                spans.append(span)
                seen.add(span)
    return spans


def date_value(value):
    value = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", value.strip(), flags=re.I).replace(",", "")
    for fmt in ("%Y-%m-%d", "%d-%b-%y", "%d-%b-%Y", "%d %B %Y", "%d.%m.%Y", "%d-%m-%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def edition(title):
    match = re.search(r"(?:amended|modified)\s+(?:through|up\s*to)\s+([^,)]+(?:,\s*\d{4})?)", title, re.I)
    return date_value(match[1]) if match else None


def boundaries(text, starts, pages):
    """Keep all source characters. Page fallbacks cover schedules, gaps and dubious spans."""
    candidates = []
    for match in HEADER.finditer(text):
        page = pages[bisect_right(starts, match.start()) - 1]
        if page.get("navigation_candidate") or not re.search("[a-z]{2}", match[3]):
            continue
        key = str(int(match[1])) + (match[2] or "")
        candidates.append(dict(key=key, start=match.start(), order=ordinal(match[1], match[2])))
    substantial = [c for c, nxt in zip(candidates, candidates[1:] + [None])
                   if len(text[c["start"]:nxt["start"] if nxt else len(text)].split()) >= 10]
    chain = longest_increasing(substantial)
    if not chain:
        return
    schedules = [m.start() for m in SCHEDULE.finditer(text) if m.start() > chain[0]["start"]]
    stop = min(schedules, default=len(text))
    chain = [c for c in chain if c["start"] < stop]
    # Restore short intervening sections only where numbering confirms their position.
    positions = {c["start"]: i for i, c in enumerate(candidates)}
    for c, nxt in zip(chain, chain[1:] + [None]):
        end = nxt["start"] if nxt else stop
        between = []
        if nxt:
            between = longest_increasing([b for b in candidates[positions[c["start"]] + 1:positions[nxt["start"]]]
                                          if c["order"] < b["order"] < nxt["order"]])
        group = [c, *between]
        for item, following in zip(group, group[1:] + [None]):
            limit = following["start"] if following else end
            # A repeated marginal caption sometimes precedes the numbered body.
            successor = following or nxt
            if successor:
                for other in reversed(candidates[positions[item["start"]] + 1:positions[successor["start"]]]):
                    if other["key"] == successor["key"] and limit - other["start"] < 160:
                        limit = other["start"]
            chapter = CHAPTER.search(text, max(item["start"], limit - 250), limit)
            if chapter and chapter.start() > item["start"]:
                limit = chapter.start()
            yield item["key"], item["start"], limit
