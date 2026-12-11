"""Measure whether Model 2 improves on the library search order.

For each held-out court-citation query the search returns its best `--depth` provisions. Model 2
reranks them. The provisions the deciding court cited are the targets, so the search order, Model 2's
order and the rank fusion the pipeline uses (at several weights) can be compared on the same candidates.

    python -m legal_ai.evaluate_rerank --split validation --depth 50
"""
import argparse
import json
import time
from collections import defaultdict

import torch

from . import config as paths
from .evaluate_search import _rows
from .library import LegalLibrary
from .models.model2 import AUTHORITY_LIMIT, QUERY_LIMIT, Reranker
from .pipeline import RERANK_K, RERANK_WEIGHT, fuse_ranks
from .text import fit_facts

CUTS = (1, 3, 6, 10)
BLENDS = sorted({0.25, RERANK_WEIGHT, 1.0, 2.0})   # weight of Model 2's rank against the search rank


def held_out(release, split):
    queries = {q["id"]: q for q in _rows(release / "queries.jsonl")
               if q["split"] == split and q["label_source"] == "court citation"}
    cited = defaultdict(set)
    for pair in _rows(release / "candidate-pairs.jsonl"):
        if pair["query_id"] in queries and int(pair["applicability_grade"]) > 0:
            cited[pair["query_id"]].add(pair["authority_id"])
    return [(q, cited[qid]) for qid, q in queries.items() if cited[qid]]


def measures(order, targets):
    row = {f"recall@{k}": len(targets & set(order[:k])) / len(targets) for k in CUTS}
    row["any@6"] = float(bool(targets & set(order[:6])))
    row["mrr"] = next((1 / (i + 1) for i, a in enumerate(order) if a in targets), 0.0)
    return row


@torch.inference_mode()
def score_all(reranker, facts, hypothesis, candidates, cache):
    """Model 2's applicability score for each candidate. Authority encodings are cached by id."""
    tokenizer, model = reranker.tokenizer, reranker.model
    query = tokenizer(facts, hypothesis, return_tensors="pt")
    states = model.encode_query(query)
    missing = [a for a in candidates if a.id not in cache]
    for begin in range(0, len(missing), 8):
        chunk = missing[begin:begin + 8]
        legal = tokenizer([a.text for a in chunk], padding=True, truncation=True, max_length=AUTHORITY_LIMIT,
                          return_tensors="pt")
        encoded = model.encode_authority(legal)
        for i, authority in enumerate(chunk):
            length = int(legal["attention_mask"][i].sum())
            cache[authority.id] = encoded[i, :length].to(torch.float16).clone()
    scores = {}
    for authority in candidates:
        legal_states = cache[authority.id].to(torch.float32)[None]
        mask = torch.ones(legal_states.shape[:2], dtype=torch.long)
        score, _, _ = model.fuse(states, query["attention_mask"], legal_states, mask)
        scores[authority.id] = float(score[0])
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="validation", choices=("validation", "test"))
    parser.add_argument("--depth", type=int, default=50)
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N queries.")
    parser.add_argument("--save", help="Write per-query ranks to this JSON file.")
    args = parser.parse_args()

    library = LegalLibrary(embedding_model="none")
    reranker = Reranker(run_on=torch.device("cpu"))
    cases = held_out(paths.MODEL2_RELEASE, args.split)
    if args.limit:
        cases = cases[:args.limit]
    totals = defaultdict(lambda: defaultdict(float))
    cache, rows, started = {}, [], time.time()
    for number, (query, targets) in enumerate(cases, 1):
        text = (query["facts"] + " " + query["hypothesis"]).replace("[provision]", " ")
        found = [a for a, _ in library.search(text, k=args.depth)]
        facts, _ = fit_facts(reranker.tokenizer, query["facts"], query["hypothesis"], QUERY_LIMIT)
        scores = score_all(reranker, facts, query["hypothesis"], found, cache)
        search_order = [a.id for a in found]
        model_order = sorted(search_order, key=lambda i: -scores[i])
        orders = {"search": search_order, "model2": model_order}
        for weight in BLENDS:
            orders[f"blend_{weight}"] = fuse_ranks(search_order, model_order, weight, RERANK_K)
        for name, order in orders.items():
            for key, value in measures(order, targets).items():
                totals[name][key] += value
        reachable = len(targets & set(search_order)) / len(targets)
        totals["search"]["reachable"] += reachable
        rows.append({"id": query["id"], "targets": sorted(targets), "search": search_order, "model2": model_order})
        if number % 10 == 0:
            print(f"{number}/{len(cases)} queries, {time.time() - started:.0f}s, "
                  f"{len(cache)} authorities encoded", flush=True)
    report = {"split": args.split, "queries": len(cases), "depth": args.depth}
    for name, values in totals.items():
        report[name] = {key: round(value / len(cases), 3) for key, value in values.items()}
    print(json.dumps(report, indent=2))
    if args.save:
        with open(args.save, "w", encoding="utf-8") as handle:
            json.dump({"report": report, "rows": rows}, handle)


if __name__ == "__main__":
    main()
