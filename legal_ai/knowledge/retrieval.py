"""Bridge independent sources to the fixed-size PH-RAG model inputs."""
from itertools import zip_longest

from legal_ai.library import Authority, tokens
from .store import Knowledge


def window(tokenizer, text, query, width=370):
    """Choose a contiguous source window. Prefer distinct query terms and earlier ties."""
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=False, verbose=False)["offset_mapping"]
    if len(offsets) <= width:
        return 0, len(text)
    terms = set(tokens(query))
    spans = [(offsets[i][0], offsets[min(i + width, len(offsets)) - 1][1])
             for i in range(0, len(offsets), width // 2)]
    return max(spans, key=lambda span: len(terms.intersection(tokens(text[slice(*span)]))))


class KnowledgeLibrary:
    def __init__(self, tokenizer, store=None, legacy=None):
        self.store = store or Knowledge()
        self.tokenizer = tokenizer
        self.legacy = legacy
        self.vector_status = legacy.vector_status if legacy else "off"
        with self.store.connect() as db:
            self.acts = dict(db.execute("SELECT family,title FROM documents WHERE court IS NULL ORDER BY date"))
            self.mapping = {(key, number): (f"{key}:{kind}:{number}", scope)
                            for key, kind, number, scope in db.execute(
                """SELECT d.key,u.kind,u.number,d.jurisdiction FROM documents d JOIN units u ON d.id=u.doc
                   WHERE kind IN ('section','article','rule')""")}
            count = db.execute("SELECT count(*) FROM documents WHERE court IS NOT NULL").fetchone()[0]
        self.description = f"{len(self.mapping)} numbered provisions and {count} judgments, plus instrument pages"

    def act_names(self):
        return self.acts

    def search(self, text, k=30, acts=None, jurisdiction=None):
        scope = (jurisdiction.title(), "Federal") if jurisdiction and jurisdiction.lower() in {
            "sindh", "punjab", "federal", "balochistan", "khyber pakhtunkhwa"} else ()
        laws = self.store.search(text, ("section", "article", "rule", "page"), scope, acts, limit=k)
        cases = [] if acts else self.store.search(text, ("judgment",), scope, limit=k)
        # A fallback page may contain several sections. Avoid presenting it as independent
        # corroboration when the search has already matched a provision on that page.
        covered = {(r["ref"].split(":")[0], p) for r in laws if r["kind"] != "page"
                   for p in range(r["first"], r["last"] + 1)}
        ranked = [r["ref"] for r in laws if r["kind"] != "page" or
                  (r["ref"].split(":")[0], r["first"]) not in covered]
        context = []
        if self.legacy:
            for authority, _ in self.legacy.search(text, k=k, acts=acts):
                ref, region = self.mapping.get((authority.document_id, authority.number), (None, None))
                if ref and (not scope or region in scope):
                    context.append(ref)
        # Round robin keeps judgments in the pool even when the optional ranker is absent.
        found = []
        for ref in dict.fromkeys(r for row in zip_longest(context, ranked, [r["ref"] for r in cases])
                                 for r in row if r):
            row = self.store.show(ref)
            if not row["text"].strip():
                continue
            start, stop = window(self.tokenizer, row["text"], text)
            kind, meta = row["kind"], row["metadata"]
            full = kind in ("section", "article", "rule") and len(row["text"]) <= 8000
            uid = ref if full else f"{ref}@{start}-{stop}"
            cite = " ".join(filter(None, [row["title"], row["court"] or kind, row["number"], row["date"]]))
            url = meta.get("source_url") or next(iter(meta.get("original_case_urls", [])), None)
            authority = Authority(uid, row["family"], kind, row["number"], cite, row["text"][start:stop],
                                  url, row["first"] or None, ref.split(":")[0],
                                  row["start"] if row["first"] else None, not full)
            found.append((authority, {"ref": ref, "window": [start, stop]}))
            if len(found) == k:
                break
        return found

    def enrich(self, package, references):
        """Keep gate predictions scoped to their inputs. Give downstream readers the longer text."""
        for items in package.values():
            for item in items:
                info = references[item["authority_id"]]
                row = self.store.show(info["ref"])
                item["model_window"] = info["window"]
                if not item["truncated"]:
                    item["passage"] = row["text"]
                item["provenance"] = {key: row[key] for key in (
                    "ref", "kind", "date", "court", "tier", "jurisdiction", "first", "last", "start", "stop", "status")}
                item["provenance"]["locators"] = row["metadata"].get("locators", [])
