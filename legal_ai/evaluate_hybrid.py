"""Compare pre-rerank channels and fusion on held-out case openings."""
import argparse
import json
import random
import time
from collections import Counter, defaultdict

from . import config
from .knowledge.dense import Dense
from .knowledge.hybrid import fuse, retrieve
from .knowledge.retrieval import KnowledgeLibrary
from .knowledge.store import Knowledge
from .library import LegalLibrary, _rows


def evaluate(split, count):
    store = Knowledge()
    legacy = LegalLibrary(embedding_model="none")
    library = KnowledgeLibrary(None, store, legacy, Dense(store))
    with store.connect() as db:
        families = defaultdict(set)
        for key, family in db.execute("SELECT key,family FROM documents WHERE court IS NOT NULL"):
            families[family].add(key + ":judgment:")
    queries = [q for q in _rows(config.MODEL2_RELEASE / "queries.jsonl")
               if q["split"] == split and q["label_source"] == "court citation"]
    random.Random(42).shuffle(queries)
    queries = queries[:count]
    cited = {q["id"]: set() for q in queries}
    for pair in _rows(config.MODEL2_RELEASE / "candidate-pairs.jsonl"):
        if pair["query_id"] in cited and int(pair["applicability_grade"]) > 0:
            cited[pair["query_id"]].add(pair["authority_id"])
    totals, hits = defaultdict(Counter), Counter()
    started = time.perf_counter()
    unmapped = 0
    for i, q in enumerate(queries):
        source = q["fact_source"]
        blocked = families[source["family_id"]] | {source["judgment_id"] + ":judgment:"}
        targets = set()
        for key in cited[q["id"]]:
            a = legacy.by_id[key]
            ref = library.mapping.get((a.document_id, a.number))
            if not ref:
                unmapped += 1
            targets.add(ref[0] if ref else key)
        if not targets:
            raise ValueError("Missing labels for " + q["id"])
        text = (q["facts"] + " " + q["hypothesis"]).replace("[provision]", " ")
        channels, _, _ = retrieve(library, text, 50, hypothesis=q["hypothesis"], blocked=blocked)
        hits.update(name for name, refs in channels.items() if refs)
        orders = dict(channels)
        orders["equal"] = [ref for ref, _ in fuse(channels, 50, dict.fromkeys(channels, 1.))]
        orders["weighted"] = [ref for ref, _ in fuse(channels, 50)]
        for name, refs in orders.items():
            assert not blocked.intersection(refs)
            for k in (10, 30, 50):
                totals[name][f"recall@{k}"] += len(targets.intersection(refs[:k])) / len(targets)
            totals[name]["mrr@50"] += next((1/r for r, ref in enumerate(refs, 1) if ref in targets), 0.)
        if (i + 1) % 10 == 0:
            print(i + 1, "queries", flush=True)
    return dict(split=split, queries=len(queries), unmapped=unmapped, active=hits,
                seconds=round(time.perf_counter() - started, 2),
                metrics={name: {k: round(v/len(queries), 4) for k, v in scores.items()}
                         for name, scores in totals.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--count", type=int, default=30)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.split, args.count), indent=2))
