"""Read-only access. Public IDs survive rebuilds of the same release."""
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from datetime import date

from legal_ai import config
from .build import JUDGMENTS, LAWS
from .extract import CUES

FIELDS = """d.key || ':' || u.kind || ':' || u.number AS ref, d.title, d.family,
 d.jurisdiction, d.date, d.court, d.tier, u.kind, u.number, u.first, u.last, u.start, u.stop"""
JOIN = "units u JOIN documents d ON d.id=u.doc"
KINDS = ("instrument", "section", "article", "rule", "amendment", "page", "judgment")


def expression(query):
    query = re.sub(r"(\d)-([a-zA-Z])\b", r"\1\2", query)
    words = re.findall(r"[^\W_]+", query.lower())
    common = set("the and are from this with was for has that under which whether there have been section article".split())
    terms = dict.fromkeys(t for t in words if (len(t) > 2 or t.isdigit()) and t not in common)
    return " OR ".join(f'"{t}"' for t in list(terms)[:128])


class Knowledge:
    def __init__(self, path=config.KNOWLEDGE, root=config.DATA):
        self.path, self.root = path, root

    def connect(self):
        con = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        if con.execute("SELECT value FROM manifest WHERE name='schema'").fetchone()[0] != "1":
            con.close()
            raise ValueError("Rebuild the legal knowledge index")
        return closing(con)

    def search(self, query, kinds=(), jurisdictions=(), families=(), as_of=None, limit=10, require=()):
        terms = expression(query)
        if not terms:
            return []
        if require:
            phrases = " OR ".join('"' + phrase.replace('"', '""') + '"' for phrase in require)
            terms = f"({terms}) AND ({phrases})"
        clauses, args = ["search MATCH ?"], [terms]
        for field, values in (("u.kind", kinds), ("d.jurisdiction", jurisdictions), ("d.family", families)):
            if values:
                clauses.append(field + " IN (" + ",".join("?" for _ in values) + ")")
                args.extend(values)
        if as_of:
            clauses.append("d.date <= ?")
            args.append(date.fromisoformat(as_of).isoformat())
        with self.connect() as db:
            sql = f"""SELECT {FIELDS}, bm25(search, 4, 1) AS score FROM {JOIN}
                      JOIN search ON u.id=search.rowid WHERE {' AND '.join(clauses)}
                      ORDER BY score, u.id LIMIT ?"""
            return [dict(r) for r in db.execute(sql, (*args, limit))]

    @staticmethod
    def lookup(db, ref):
        key, kind, number = ref.rsplit(":", 2)
        row = db.execute(f"""SELECT {FIELDS}, u.id, u.doc, u.roles, d.metadata FROM {JOIN}
                             WHERE d.key=? AND u.kind=? AND u.number=?""", (key, kind, number)).fetchone()
        if row is None:
            raise KeyError(ref)
        return dict(row)

    @staticmethod
    def read(stream, pointer):
        stream.seek(pointer["offset"])
        raw = stream.read(pointer["length"])
        if hashlib.sha256(raw).digest() != pointer["digest"]:
            raise ValueError("Source changed. Verify the cleaned release and rebuild the index.")
        return json.loads(raw)["text"]

    def show(self, ref):
        with self.connect() as db:
            item = self.lookup(db, ref)
            judgment = item["kind"] == "judgment"
            path = JUDGMENTS if judgment else LAWS / "pages.jsonl"
            pages = db.execute("""SELECT * FROM sources WHERE doc=? AND
                                  (?=0 OR page BETWEEN ? AND ?) ORDER BY page""",
                               (item.pop("doc"), item["first"], item["first"], item["last"]))
            with (self.root / path).open("rb") as stream:
                parts = [self.read(stream, p) for p in pages]
        item.pop("id")
        item["metadata"] = json.loads(item["metadata"])
        item["source_file"] = path.as_posix()
        item["status"] = "unverified"
        roles = json.loads(item.pop("roles"))
        a, b = item["start"], item["stop"]
        if item["first"] and len(parts) > 1:
            parts[0], parts[-1] = parts[0][a:], parts[-1][:b]
            text = "\n\n".join(parts)
        else:
            text = "\n\n".join(parts)[a:b]
        item["text"] = text
        if judgment:
            item["candidate_spans"] = {label: [] for label in CUES}
            for label, start, end in roles:
                item["candidate_spans"][label].append(dict(start=start, stop=end, text=text[start:end]))
        return item

    def links(self, ref, limit=30, offset=0):
        """Offsets always refer to the source endpoint. Inspect either endpoint with show."""
        with self.connect() as db:
            uid = self.lookup(db, ref)["id"]
            rows = db.execute(f"""SELECT {FIELDS}, l.relation, l.src=? AS outgoing,
                                  l.start AS evidence_start, l.stop AS evidence_stop FROM links l
                                  JOIN units u ON u.id=CASE WHEN l.src=? THEN l.dst ELSE l.src END
                                  JOIN documents d ON d.id=u.doc WHERE l.src=? OR l.dst=?
                                  ORDER BY l.rowid LIMIT ? OFFSET ?""", (uid, uid, uid, uid, limit, offset))
            return [dict(r) for r in rows]

    def versions(self, family, as_of=None):
        cutoff = date.fromisoformat(as_of).isoformat() if as_of else None
        with self.connect() as db:
            rows = db.execute(f"""SELECT {FIELDS} FROM {JOIN} WHERE d.family=? AND u.kind='instrument'
                                  AND (? IS NULL OR d.date<=?) ORDER BY d.date DESC, d.key""",
                              (family, cutoff, cutoff))
            return [dict(r) for r in rows]

    def stats(self, verify=False):
        with self.connect() as db:
            result = {table: dict(db.execute(f"SELECT {field},count(*) FROM {table} GROUP BY {field}"))
                      for table, field in (("units", "kind"), ("links", "relation"))}
            if verify:
                if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise ValueError("Index damaged")
                count = 0
                for path, judgment in ((JUDGMENTS, True), (LAWS / "pages.jsonl", False)):
                    with (self.root / path).open("rb") as stream:
                        for row in db.execute("SELECT * FROM sources WHERE (page=0)=? ORDER BY offset", (judgment,)):
                            self.read(stream, row)
                            count += 1
                result["verified_records"] = count
            return result
