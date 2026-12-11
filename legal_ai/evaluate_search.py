"""Measure the library search on Model 2's held-out court-citation queries.

For each validation or test query, the provisions the deciding court cited are the targets. Recall at
k is the share of them in the top k, which bounds what Model 2 can rank. Each channel is reported
alone and fused.

    python -m legal_ai.evaluate_search --split validation
"""
import argparse
import json
from collections import defaultdict

from . import config as paths
from .library import LegalLibrary, _rows

DEPTHS = (10, 30, 50, 100)


def held_out(release, split):
    queries = {q["id"]: q for q in _rows(release / "queries.jsonl")
               if q["split"] == split and q["label_source"] == "court citation"}
    cited = defaultdict(set)
    for pair in _rows(release / "candidate-pairs.jsonl"):
        if pair["query_id"] in queries and int(pair["applicability_grade"]) > 0:
            cited[pair["query_id"]].add(pair["authority_id"])
    return [((q["facts"] + " " + q["hypothesis"]).replace("[provision]", " "), cited[qid])
            for qid, q in queries.items() if cited[qid]]


def evaluate(library, cases, channels=None):
    totals = defaultdict(float)
    for text, targets in cases:
        found = [a.id for a, _ in library.search(text, k=max(DEPTHS), channels=channels)]
        for k in DEPTHS:
            totals[f"recall@{k}"] += len(targets & set(found[:k])) / len(targets)
        totals["mrr"] += next((1 / (i + 1) for i, a in enumerate(found) if a in targets), 0.0)
    return {name: round(value / len(cases), 3) for name, value in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="validation", choices=("validation", "test"))
    args = parser.parse_args()
    library = LegalLibrary()
    cases = held_out(paths.MODEL2_RELEASE, args.split)
    report = {"split": args.split, "queries": len(cases), "provisions": len(library.authorities)}
    for name in library.channels:
        report[name] = evaluate(library, cases, channels={name})
    report["fused"] = evaluate(library, cases)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
