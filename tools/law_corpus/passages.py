"""Preserve citation locations while deriving compact legal-text passages."""

import re

from .common import compact, sha256


MAX_PASSAGE_WORDS = 260
MIN_TRAINING_WORDS = 12
WORD = re.compile(r"\S+")
NUMBERED_LINE = re.compile(r"^\[?(?P<number>\d{1,4}[A-Z]{0,3}(?:-[A-Z]{1,3})?)\.(?!\d)\s*(?P<body>\S.*)")
TITLE_SEPARATOR = re.compile(r"_{1,}|[—–]|(?<=\.)-(?=[ \t(]|$)|\s--?\s")
NAMED_HEADING = re.compile(
    r"^(?P<kind>Section|Article|Rule|Regulation|Clause|Chapter|Part|Schedule)"
    r"\s+(?P<number>\d{1,4}[A-Za-z]{0,3}(?:-[A-Za-z]{1,3})?|[IVXLCDM]{1,9})(?!\w)"
    r"(?:(?:\s*[.:—–-]\s*)(?P<title>.{0,120})|\s*)$",
    re.I,
)
CHAPTER_HEADING = re.compile(r"^(?P<kind>CHAPTER|PART|SCHEDULE)\s*[-–—]?\s*(?P<number>[IVXLCDM]+|\d+)\b")
TOC_ROW = re.compile(r"^(?:\d{1,4}[A-Z]{0,3}|[IVXLCDM]{1,9})[.)-]\s*\S")
TOC_PAGE_NUMBER = re.compile(r"(?:\s{3,}|\.{3,})\s*\d{1,4}\s*$")
STANDALONE_PAGE_NUMBER = re.compile(r"^\d{1,4}$")
SUBSTANTIVE_SENTENCE = re.compile(r"\b(?:whereas|is hereby|shall be called|provided(?: further)? that)\b", re.I)
ILLUSTRATION_HEADING = re.compile(r"^Illustrations?\s*[:.—–-]*\s*$", re.I)


def mark_navigation(pages: list[dict]):
    """Extend obvious tables of contents only while adjacent pages fit their layout."""
    in_contents = False
    for page in pages:
        if page["navigation_candidate"]:
            page["navigation_reason"] = "explicit_contents_heading"
            in_contents = True
            continue
        lines = [line for line in page["text"].splitlines() if line]
        if in_contents and len(lines) >= 8 and page["quality"] == "usable":
            numbered = [line for line in lines if TOC_ROW.match(line)]
            paginated = sum(bool(TOC_PAGE_NUMBER.search(line)) for line in numbered)
            separate_numbers = sum(bool(STANDALONE_PAGE_NUMBER.fullmatch(line)) for line in lines)
            prose = sum(bool(SUBSTANTIVE_SENTENCE.search(line)) for line in lines)
            continuation = paginated >= 5 or (
                prose == 0 and sum(len(line.split()) > 21 for line in lines) <= 2
                and (
                    len(numbered) >= max(8, 0.54 * len(lines))
                    or paginated + separate_numbers >= max(5, 0.16 * len(lines))
                )
            )
            if continuation:
                page["navigation_candidate"] = True
                page["navigation_reason"] = "contents_layout_continuation"
                continue
        in_contents = False
        page["navigation_reason"] = None


def legal_markers(text: str, page: int) -> list[tuple[int, dict]]:
    markers = []
    offset = 0
    for source_line in text.splitlines(keepends=True):
        line = source_line.strip()
        numbered = NUMBERED_LINE.match(line)
        named = NAMED_HEADING.fullmatch(line) or CHAPTER_HEADING.match(line)
        marker = None
        if named:
            marker = {
                "kind": named["kind"].lower(), "number": named["number"],
                "heading_hint": compact(line)[:150],
            }
        elif numbered:
            cut = TITLE_SEPARATOR.search(numbered["body"], 0, 135)
            if cut and 2 <= len(compact(numbered["body"][:cut.start()])) <= 128:
                heading = compact(numbered["body"][:cut.start()]).rstrip(".")
                if heading and heading[0].isalpha() and not SUBSTANTIVE_SENTENCE.match(heading):
                    marker = {"kind": "numbered_heading", "number": numbered["number"], "heading_hint": heading}
        if marker:
            markers.append((offset, {**marker, "start_page": page, "start_char": offset}))
        offset += len(source_line)
    return markers


def chunk_spans(text: str, start: int, end: int):
    words = list(WORD.finditer(text, start, end))
    first = 0
    while first < len(words):
        stop = min(len(words), first + MAX_PASSAGE_WORDS)
        if stop < len(words):
            window = range(stop, first + MAX_PASSAGE_WORDS * 2 // 3, -1)
            paragraph = next((
                cut for cut in window if "\n\n" in text[words[cut - 1].end():words[cut].start()]
            ), None)
            line_end = next((
                cut for cut in window if "\n" in text[words[cut - 1].end():words[cut].start()]
            ), None)
            stop = paragraph or line_end or stop
        yield words[first].start(), words[stop - 1].end(), stop - first
        first = stop


def page_segments(text: str, markers: list[tuple[int, dict]], previous_marker: dict | None):
    boundaries = markers if markers and markers[0][0] == 0 else [(0, previous_marker), *markers]
    for index, (start, marker) in enumerate(boundaries):
        end = boundaries[index + 1][0] if index + 1 < len(boundaries) else len(text)
        for first, last, words in chunk_spans(text, start, end):
            yield first, last, words, marker


def illustration_candidates(page: dict, document_id: str, markers: list[tuple[int, dict]], previous_marker: dict | None):
    text = page["text"]
    offset = 0
    for line in text.splitlines(keepends=True):
        end_of_heading = offset + len(line)
        if ILLUSTRATION_HEADING.fullmatch(line.strip()):
            end = next((start for start, _ in markers if start >= end_of_heading), len(text))
            if len(text[end_of_heading:end].split()) >= 20:
                parent = next((marker for start, marker in reversed(markers) if start < offset), previous_marker)
                yield {
                    "document_id": document_id,
                    "page": page["page"],
                    "start_char": offset,
                    "end_char": end,
                    "provision_hint": parent,
                    "review_status": "draft_scenario_and_labels_needed",
                }
        offset = end_of_heading


def document_passages(document: dict, pages: list[dict], annotations: list[dict]):
    marker = None
    document_id = document["document_id"]
    for page in pages:
        if page["quality"] != "usable" or page["navigation_candidate"]:
            marker = None
            continue
        text = page["text"]
        markers = legal_markers(text, page["page"])
        annotations.extend(illustration_candidates(page, document_id, markers, marker))
        for start, end, word_count, anchor in page_segments(text, markers, marker):
            content = text[start:end]
            digest = sha256(compact(content).encode("utf-8"))
            locator = f"{document_id}:{page['page']}:{start}:{end}:{digest}"
            yield {
                "passage_id": "pk-passage-" + sha256(locator.encode("utf-8"))[:23],
                "document_id": document_id,
                "split_group_id": document["split_group_id"],
                "split": document["split"],
                "jurisdiction": document["jurisdiction"],
                "page": page["page"],
                "start_char": start,
                "end_char": end,
                "provision_hint": anchor,
                "script": page["script"],
                "extraction": page["extraction"],
                "text_sha256": digest,
                "word_count": word_count,
                "text": content,
            }
        if markers:
            marker = markers[-1][1]
