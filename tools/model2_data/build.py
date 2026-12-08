"""Export source-grounded Model 2 queries, authority passages, and pairwise comparisons."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import argparse
import json
from pathlib import Path
import re

from .annotations import FACT_SOURCES, QUERIES
from .authorities import (
    CONTINUATIONS, END_BEFORE, EVIDENCE_ANCHORS, FBR, FBR_FILE, FBR_SHA256,
    FBR_URL, JUDGMENTS, LOCAL,
)
from .release_annotations import ALIGNMENT_OVERRIDES
from .release_annotations import FACT_SOURCES as RELEASE_FACT_SOURCES
from .release_annotations import QUERIES as RELEASE_QUERIES

ROOT = Path(__file__).resolve().parents[2] / "data"
OUT = ROOT / "Model 2 Training Data"
LAWS = ROOT / "Pakistani Laws" / "Cleaned Laws - Version 1"
CASES = ROOT / "Pakistani Court Judgments" / "Cleaned Judgments - Version 1" / "Judgment Library"


def rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def flatten(text):
    return " ".join(text.split())


def clip(key, text, start, limit):
    stop = text.find(END_BEFORE[key], start) if key in END_BEFORE else -1
    chunk = text[start:stop if stop >= 0 else None]
    words = list(re.finditer(r"\S+", chunk))
    if len(words) > limit:
        chunk = chunk[:words[limit - 1].end()]
        ends = list(re.finditer(r"[.;](?=\s+[A-Z(])", chunk))
        if ends and ends[-1].end() >= len(chunk) // 2:
            chunk = chunk[:ends[-1].end()]
    return chunk.strip()


def add(out, key, text, start, limit, title, group, source):
    excerpt = clip(key, text, start, limit)
    assert len(excerpt) >= 50, key
    out[key] = {"id": key, "title": title, "source_group": group,
                "text": excerpt, "source": source, "source_char_span": [start, start + len(excerpt)]}


def authorities(fact_sources, expanded):
    import fitz
    import requests

    out = {}
    index = {r["document_id"]: r for r in rows(LAWS / "documents.jsonl")}
    wanted = {"pk-passage-" + suffix: [] for suffix, _ in LOCAL.values()}
    continuation_map = defaultdict(list)
    for key, (suffix, anchor) in LOCAL.items():
        wanted["pk-passage-" + suffix].append((key, anchor))
    for row in rows(LAWS / "passages.jsonl"):
        pid = row["passage_id"]
        if pid not in wanted:
            continue
        doc = index[row["document_id"]]
        text = flatten(row["text"])
        for key, anchor in wanted[pid]:
            if expanded and key in CONTINUATIONS:
                next_page, _ = CONTINUATIONS[key]
                continuation_map[(doc["document_id"], next_page)].append((key, anchor, row["page"], text))
                continue
            add(out, key, text, text.index(anchor), 260, doc["title"], pid,
                {"kind": "statute", "document_id": doc["document_id"], "passage_id": pid,
                 "pdf_page_1_based": row["page"], "url": doc["source_url"],
                 "offset_basis": "whitespace-normalized catalogue passage"})
    if continuation_map:
        for row in rows(LAWS / "pages.jsonl"):
            key = (row["document_id"], row["page"])
            for aid, anchor, first_page, opening in continuation_map.pop(key, []):
                following = flatten(row["text"])
                next_page, end_anchor = CONTINUATIONS[aid]
                first_part = opening[opening.index(anchor):]
                if next_page == first_page:
                    following = following[following.index(anchor):]
                    first_part = ""
                second_part = following[:following.index(end_anchor)].strip()
                doc = index[row["document_id"]]
                text = flatten(first_part + " " + second_part)
                add(out, aid, text, 0, len(text.split()), doc["title"],
                    "pk-passage-" + LOCAL[aid][0],
                    {"kind": "statute", "document_id": row["document_id"],
                     "passage_id": "pk-passage-" + LOCAL[aid][0],
                     "pdf_page_1_based": first_page, "pdf_pages_1_based": sorted({first_page, next_page}),
                     "url": doc["source_url"],
                     "offset_basis": "normalized PDF excerpt starting at the provision heading"})
            if not continuation_map:
                break
        assert not continuation_map
    wanted = {prefix: (key, anchor) for key, (prefix, anchor) in JUDGMENTS.items()}
    facts_lookup = {}
    fact_prefixes = set(fact_sources.values())
    for row in rows(CASES / "judgments.jsonl"):
        prefix = row["judgment_id"][:16]
        if prefix in fact_prefixes:
            facts_lookup[prefix] = {"judgment_id": row["judgment_id"], "family_id": row["family_id"],
                                    "url": row["original_case_urls"][0]}
        if prefix not in wanted:
            continue
        key, anchor = wanted.pop(prefix)
        text = flatten(row["text"])
        add(out, key, text, text.index(anchor), 105, (row["citations"] or [row["court"]])[0], row["family_id"],
            {"kind": "judgment", "judgment_id": row["judgment_id"], "court": row["court"],
             "url": row["original_case_urls"][0], "offset_basis": "whitespace-normalized judgment"})
        if not wanted and set(facts_lookup) == fact_prefixes:
            break
    local_pdf = OUT / "Online sources" / FBR_FILE
    if not local_pdf.exists():
        response = requests.get(FBR_URL, timeout=45)
        response.raise_for_status()
        assert response.content.startswith(b"%PDF"), "FBR source did not return PDF"
        local_pdf.parent.mkdir(parents=True, exist_ok=True)
        local_pdf.write_bytes(response.content)
    checksum = sha256(local_pdf.read_bytes()).hexdigest()
    assert checksum == FBR_SHA256, "FBR snapshot checksum changed"
    with fitz.open(local_pdf) as pdf:
        for key, (page, anchor) in FBR.items():
            text = flatten(pdf[page - 1].get_text())
            match = re.search(anchor, text)
            assert match, (key, page)
            add(out, key, text, match.start(), 215, "Income Tax Ordinance, 2001", f"fbr:{page}",
                {"kind": "statute", "pdf_page_1_based": page, "url": FBR_URL, "pdf_sha256": checksum,
                 "edition": "FBR compilation amended through 2026-06-30",
                 "offset_basis": "whitespace-normalized PDF page"})
    assert set(out) == set(LOCAL) | set(JUDGMENTS) | set(FBR)
    assert set(facts_lookup) == fact_prefixes
    return out, facts_lookup


def clause_span(text, anchor):
    start = text.index(anchor)
    tail = text[start:]
    words = list(re.finditer(r"\S+", tail))
    limit = words[min(40, len(words)) - 1].end()
    stop = re.search(r"[.;](?=\s|\Z)", tail[:limit])
    return [start, start + (stop.end() if stop else limit)]


def build(expanded=False):
    annotations = QUERIES + RELEASE_QUERIES if expanded else QUERIES
    sources = FACT_SOURCES | RELEASE_FACT_SOURCES if expanded else FACT_SOURCES
    refs, facts_lookup = authorities(sources, expanded)
    query_rows, pair_rows, comparisons = [], [], []
    ids = set()
    group_splits = defaultdict(set)
    counts = defaultdict(Counter)
    for qid, split, facts, hypothesis, labeled_candidates in annotations:
        assert qid not in ids and len({x[0] for x in labeled_candidates}) == len(labeled_candidates)
        assert split in {"train", "validation", "test"}
        ids.add(qid)
        fact_source = facts_lookup.get(sources.get(qid))
        if fact_source:
            assert fact_source["family_id"] not in {r["source_group"] for r in refs.values()}
            group_splits[fact_source["family_id"]].add(split)
        query_rows.append({"id": qid, "split": split, "facts": facts, "hypothesis": hypothesis,
                           "origin": "judgment-derived" if fact_source else "authored hypothetical",
                           "fact_source": fact_source, "lawyer_reviewed": False})
        current = []
        for aid, grade, factual, ingredients, exceptions, stance, fact_anchor, rationale in labeled_candidates:
            ref = refs[aid]
            group_splits[ref["source_group"]].add(split)
            assert grade in (0, 1, 2) and (grade == 2) == bool(fact_anchor)
            alignments = []
            if fact_anchor:
                start = facts.index(fact_anchor)
                authority_span = [0, len(ref["text"])]
                granularity = "fact phrase to authority excerpt"
                if expanded:
                    marker = ALIGNMENT_OVERRIDES.get((qid, aid), EVIDENCE_ANCHORS[aid])
                    authority_span = clause_span(ref["text"], marker)
                    granularity = "fact phrase to authority clause"
                alignments = [{"facts_char_span": [start, start + len(fact_anchor)],
                               "authority_char_span": authority_span, "granularity": granularity}]
            pair = {"id": f"{qid}/{aid}", "query_id": qid, "authority_id": aid, "split": split,
                    "applicability_grade": grade, "factual_applicability": factual,
                    "legal_ingredient_matching": ingredients, "exception_or_conflict": exceptions,
                    "authority_stance": stance, "evidence_alignment": alignments, "annotation_reason": rationale}
            current.append(pair)
            pair_rows.append(pair)
            counts[split]["candidates"] += 1
            counts[split][f"grade_{grade}"] += 1
            counts[split][f"stance_{stance or 'unassessed'}"] += 1
        for a, b in combinations(current, 2):
            if a["applicability_grade"] == b["applicability_grade"]:
                continue
            preferred, other = sorted((a,b), key=lambda r: -r["applicability_grade"])
            comparisons.append({"query_id": qid, "split": split, "preferred_pair_id": preferred["id"],
                                "other_pair_id": other["id"],
                                "grade_margin": preferred["applicability_grade"] - other["applicability_grade"]})
            counts[split]["comparisons"] += 1
        assert any(p["applicability_grade"] == 2 for p in current)
        assert any(p["applicability_grade"] < 2 for p in current)
        counts[split]["queries"] += 1
    assert all(len(splits) == 1 for splits in group_splits.values()), group_splits
    for key, ref in refs.items():
        source_group = ref["source_group"]
        ref["split"] = next(iter(group_splits[source_group]))
    return query_rows, list(refs.values()), pair_rows, comparisons, dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Rebuild the historical pilot.")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or OUT / ("Pilot 1" if args.pilot else "Release 1")
    queries, refs, pairs, ranking, counts = build(expanded=not args.pilot)
    output.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, data in (("queries",queries), ("authorities",refs), ("candidate-pairs",pairs), ("ranking-comparisons",ranking)):
        path = output / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in data:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        assert list(rows(path)) == data
        files[path.name] = {"records": len(data), "sha256": sha256(path.read_bytes()).hexdigest()}
    report = {"schema_version": 1, "files": files, "splits": counts,
              "authority_types": Counter(r["source"]["kind"] for r in refs),
              "query_origins": Counter(r["origin"] for r in queries),
              "review": "Assistant-authored pilot annotations, pending Pakistani lawyer review"}
    (output / "verification-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
