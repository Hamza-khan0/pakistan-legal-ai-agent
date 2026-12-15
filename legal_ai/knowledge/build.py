"""Build the independent legal catalogue atomically from the two cleaned releases."""
import hashlib
import json
import os
import re
import sqlite3
import tempfile
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

from legal_ai import config
from tools.model2_mined.citations import ACT_ALIASES, find_citations
from .extract import COURTS, TITLES, boundaries, date_value, edition, judgment_spans

LAWS = Path("Pakistani Laws/Cleaned Laws - Version 1")
CASES = Path("Pakistani Court Judgments/Cleaned Judgments - Version 1")
JUDGMENTS = CASES / "Judgment Library/judgments.jsonl"
LEDGER = CASES / "Sources and Quality Checks/accepted_sources.jsonl"
SCHEMA = """
CREATE TABLE documents(id INTEGER PRIMARY KEY, key TEXT UNIQUE, title TEXT, jurisdiction TEXT,
    court TEXT, tier TEXT, date TEXT, family TEXT, metadata TEXT);
CREATE TABLE sources(doc INTEGER, page INTEGER, offset INTEGER, length INTEGER, digest BLOB,
    PRIMARY KEY(doc,page)) WITHOUT ROWID;
CREATE TABLE units(id INTEGER PRIMARY KEY, doc INTEGER, kind TEXT, number TEXT, first INTEGER,
    last INTEGER, start INTEGER, stop INTEGER, roles TEXT, UNIQUE(doc,kind,number));
CREATE TABLE links(src INTEGER, relation TEXT, dst INTEGER, start INTEGER, stop INTEGER);
CREATE VIRTUAL TABLE search USING fts5(title, body, content='');
CREATE TABLE manifest(name TEXT PRIMARY KEY, value TEXT);
"""


def records(path):
    with path.open("rb") as stream:
        offset = 0
        for line in stream:
            yield json.loads(line), (offset, len(line), hashlib.sha256(line).digest())
            offset += len(line)


def add_unit(db, doc, kind, number, first, last, start, stop, roles, heading, body):
    uid = db.execute("INSERT INTO units VALUES(NULL,?,?,?,?,?,?,?,?)",
                     (doc, kind, number, first, last, start, stop, json.dumps(roles))).lastrowid
    db.execute("INSERT INTO search(rowid,title,body) VALUES(?,?,?)", (uid, heading, body))
    return uid


def add_laws(db, root):
    docs = {d["document_id"]: d for d, _ in records(root / LAWS / "documents.jsonl")}
    grouped = defaultdict(list)
    for page, locator in records(root / LAWS / "pages.jsonl"):
        grouped[page["document_id"]].append((page, locator))
    targets = defaultdict(list)
    amendments = []
    families = defaultdict(list)
    for key, doc in docs.items():
        title = doc["title"]
        family = TITLES.get(title, key)
        jurisdiction = "Federal" if family == "constitution" else doc["jurisdiction"]
        through = edition(title)
        did = db.execute("INSERT INTO documents VALUES(NULL,?,?,?,NULL,NULL,?,?,?)",
                         (key, title, jurisdiction, through, family, json.dumps(doc))).lastrowid
        pages, starts, size = [], [], 0
        for page, locator in sorted(grouped[key], key=lambda pair: pair[0]["page"]):
            db.execute("INSERT INTO sources VALUES(?,?,?,?,?)", (did, page["page"], *locator))
            starts.append(size)
            pages.append(page)
            size += len(page["text"]) + 2
        text = "\n\n".join(p["text"] for p in pages)
        parent = add_unit(db, did, "instrument", "", 0, 0, 0, len(text), [], title, "")
        families[family].append((through, parent))
        ranges = list(boundaries(text, starts, pages))
        kind = "article" if family in {"constitution", "qso"} else "section"
        if re.search(r"\brules\b", title, re.I):
            kind = "rule"
        for number, a, b in ranges:
            i, j = bisect_right(starts, a) - 1, bisect_right(starts, b - 1) - 1
            b = min(b, starts[j] + len(pages[j]["text"]))
            uid = add_unit(db, did, kind, number, pages[i]["page"], pages[j]["page"], a - starts[i],
                           b - starts[j], [], f"{title} {kind} {number} {family if family in TITLES.values() else ''}", text[a:b])
            targets[family, number].append(uid)
            db.execute("INSERT INTO links VALUES(?, 'contains', ?, ?, ?)", (parent, uid, a, b))
        for page, start in zip(pages, starts):
            if not page["text"].strip() or any(a <= start and start + len(page["text"]) <= b for _, a, b in ranges):
                continue
            n = page["page"]
            pid = add_unit(db, did, "page", str(n), n, n, 0, len(page["text"]), [], title, "" if page.get("navigation_candidate") else page["text"])
            db.execute("INSERT INTO links VALUES(?, 'contains', ?, ?, ?)",
                       (parent, pid, start, start + len(page["text"])))
        instructions = list(re.finditer(r"(?i)\b(?:amendment of|substitution of|omission of|insertion of)\s+(?:section|article)\s+(\d+[A-Z]?)\b", text))
        if "amend" in title.lower():
            for match, following in zip(instructions, instructions[1:] + [None]):
                stop = following.start() if following else len(text)
                # The amendment instruction is a source span, not proof that a change took effect.
                aid = add_unit(db, did, "amendment", str(match.start()), 0, 0, match.start(),
                               stop, [], title, text[match.start():stop])
                db.execute("INSERT INTO links VALUES(?, 'amendment_instruction', ?, ?, ?)",
                           (parent, aid, match.start(), stop))
                for act, alias in ACT_ALIASES.items():
                    normalized = re.sub(r"[_-]", " ", title)
                    if act != family and re.search(rf"\b(?:{alias})\b", normalized, re.I):
                        amendments.append((aid, act, match[1].upper(), match.end() - match.start()))
    for aid, act, number, length in amendments:
        for target in targets.get((act, number), []):
            db.execute("INSERT INTO links VALUES(?, 'amendment_target_candidate', ?, 0, ?)",
                       (aid, target, length))
    for entries in families.values():
        dated = sorted((date, uid) for date, uid in entries if date)
        for (older, old), (newer, new) in zip(dated, dated[1:]):
            if older < newer:
                db.execute("INSERT INTO links VALUES(?, 'later_edition_of', ?, NULL, NULL)", (new, old))
    return targets


def add_cases(db, root, targets):
    locators = defaultdict(list)
    for source, _ in records(root / LEDGER):
        locators[source["judgment_id"]].append([source["source"], source["locator"]])
    for count, (row, locator) in enumerate(records(root / JUDGMENTS), 1):
        key, text, court = row["judgment_id"], row.pop("text"), row["court"]
        jurisdiction, tier = COURTS.get(court, (None, "unknown"))
        dates = {d for d in map(date_value, row["source_dates"]) if d}
        date = next(iter(dates)) if len(dates) == 1 else None
        title = next(iter(row["citations"] or row["titles"]), row.get("heading_docket_key") or key[:16])
        row["locators"] = locators[key]
        doc = db.execute("INSERT INTO documents VALUES(NULL,?,?,?,?,?,?,?,?)",
                         (key, title, jurisdiction, court, tier, date, row["family_id"], json.dumps(row))).lastrowid
        db.execute("INSERT INTO sources VALUES(?,0,?,?,?)", (doc, *locator))
        uid = add_unit(db, doc, "judgment", "", 0, 0, 0, len(text), judgment_spans(text),
                       " ".join([court, title, *row["titles"]]), text)
        for act, _, number, start, end in find_citations(text):
            for target in targets.get((act, number), []):
                db.execute("INSERT INTO links VALUES(?, 'citation_candidate', ?, ?, ?)", (uid, target, start, end))
        if count % 1000 == 0:
            print(f"{count:,} judgments indexed", flush=True)


def build(root=config.DATA, output=config.KNOWLEDGE):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        path = Path(staging) / "index.sqlite"
        db = sqlite3.connect(path)
        try:
            db.executescript("PRAGMA journal_mode=OFF; PRAGMA temp_store=MEMORY;" + SCHEMA)
            targets = add_laws(db, root)
            print("Statutes indexed", flush=True)
            add_cases(db, root, targets)
            db.execute("CREATE INDEX outgoing ON links(src)")
            db.execute("CREATE INDEX incoming ON links(dst)")
            db.execute("CREATE INDEX versions ON documents(family,date)")
            db.execute("INSERT INTO search(search) VALUES('integrity-check')")
            db.execute("INSERT INTO manifest VALUES('schema','1')")
            db.commit()
            if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise ValueError("Database integrity check failed")
            print(db.execute("SELECT kind,count(*) FROM units GROUP BY kind").fetchall())
        finally:
            db.close()
        os.replace(path, output)


if __name__ == "__main__":
    build()
