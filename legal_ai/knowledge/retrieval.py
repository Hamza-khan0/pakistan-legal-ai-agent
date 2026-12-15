"""Bridge independent sources to the fixed-size PH-RAG model inputs."""
from .hybrid import fuse, retrieve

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
    def __init__(self, tokenizer, store=None, legacy=None, dense=None):
        self.store = store or Knowledge()
        self.tokenizer = tokenizer
        self.legacy = legacy
        self.dense = dense
        self.vector_status = "on: potion-base-8M" if dense else (legacy.vector_status if legacy else "off")
        with self.store.connect() as db:
            self.acts = dict(db.execute("SELECT family,title FROM documents WHERE court IS NULL ORDER BY date"))
            self.mapping = {(key, number): (f"{key}:{kind}:{number}", scope)
                            for key, kind, number, scope in db.execute(
                """SELECT d.key,u.kind,u.number,d.jurisdiction FROM documents d JOIN units u ON d.id=u.doc
                   WHERE kind IN ('section','article','rule')""")}
            count = db.execute("SELECT count(*) FROM documents WHERE court IS NOT NULL").fetchone()[0]
        self.description = f"{len(self.mapping)} numbered provisions and {count} judgments, plus instrument pages"
        if dense and legacy:
            dense.add_contexts(
                (*self.mapping[(a.document_id, a.number)], a.act, text)
                for a in legacy.authorities if (a.document_id, a.number) in self.mapping
                for text in legacy.training_contexts.get(a.id, ())
            )

    def act_names(self):
        return self.acts

    def search(self, text, k=30, acts=None, jurisdiction=None, hypothesis="", predictions=None):
        if k < 1:
            return []
        channels, trace, details = retrieve(self, text, k, acts, jurisdiction, hypothesis, predictions)
        found = []
        for ref, signal in fuse(channels, k):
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
            found.append((authority, {"ref": ref, "window": [start, stop], "trace": trace,
                                      "retrieval": {**signal, **details[ref]}}))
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
                item["retrieval"] = info["retrieval"]
                if row["kind"] == "page":
                    # The model saw a page. Rebase its window to the whole instrument
                    # so the source viewer and the evidence validator use the same text.
                    parent, = (edge for edge in self.store.links(info["ref"])
                               if edge["relation"] == "contains" and not edge["outgoing"])
                    instrument = self.store.show(parent["ref"])
                    start, stop = parent["evidence_start"], parent["evidence_stop"]
                    if instrument["text"][start:stop] != row["text"]:
                        raise ValueError("Page does not match its parent instrument")
                    item["complete_text"] = instrument["text"]
                    item["model_window"] = [start + offset for offset in info["window"]]
                elif item["truncated"]:
                    item["complete_text"] = row["text"]
                else:
                    item["passage"] = row["text"]
                item["provenance"] = {key: row[key] for key in (
                    "ref", "kind", "date", "court", "tier", "jurisdiction", "first", "last", "start", "stop", "status")}
                item["provenance"]["locators"] = row["metadata"].get("locators", [])
                if row["kind"] == "page":
                    item["provenance"]["complete_ref"] = parent["ref"]
