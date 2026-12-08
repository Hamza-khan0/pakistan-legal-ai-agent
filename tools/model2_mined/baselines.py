"""Score non-learned rankers on a Model 2 release so a trained reranker has a bar to clear.

Fixed-list metrics use each query's released candidates (nDCG@3 and pair accuracy, as in the
notebook). Full-catalogue metrics rank every catalogued provision. BM25 over provision text is what a
keyword retriever would hand to the reranker. The citing-context ranker adds, to each provision, the
training queries whose court cited it; it is a learned baseline that a trained model should beat.
BM25 is adversarial on the fixed lists because their hard negatives were chosen by BM25.
"""
import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from .build import BM25, OUT


def rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def dcg(grades, k):
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades[:k]))


def fixed_list(scorer, queries, grades, comparisons, rng=None):
    ndcg, right, total = [], 0, 0
    for qid in queries:
        g = grades[qid]
        scores = {a: scorer(qid, a) for a in g}
        order = sorted(g, key=lambda a: (-scores[a], rng.random() if rng else a))
        ndcg.append(dcg([g[a] for a in order], 3) / dcg(sorted(g.values(), reverse=True), 3))
        for preferred, lower in comparisons[qid]:
            right += scores[preferred] > scores[lower]
            total += 1
    return sum(ndcg) / len(ndcg), right / total


def evaluate(release, seed=0):
    queries = {r["id"]: r for r in rows(release / "queries.jsonl")}
    pairs = list(rows(release / "candidate-pairs.jsonl"))
    pair_by_id = {p["id"]: p for p in pairs}
    grades = defaultdict(dict)
    for p in pairs:
        grades[p["query_id"]][p["authority_id"]] = p["applicability_grade"]
    comparisons = defaultdict(list)
    for c in rows(release / "ranking-comparisons.jsonl"):
        comparisons[c["query_id"]].append((pair_by_id[c["preferred_pair_id"]]["authority_id"],
                                           pair_by_id[c["other_pair_id"]]["authority_id"]))
    popularity = Counter(p["authority_id"] for p in pairs if p["split"] == "train" and p["applicability_grade"] > 0)
    authorities = {r["id"]: r for r in rows(release / "authorities.jsonl")
                   if r["source"]["kind"] == "statute provision"}
    text_of = lambda q: (queries[q]["facts"] + " " + queries[q]["hypothesis"]).replace("[provision]", " ")
    # Citing-context profile: each provision's text plus the training queries whose court cited it.
    # It is the simplest model that learns from the training split, so a trained reranker should beat it.
    profiles = defaultdict(list)
    for p in pairs:
        if p["split"] == "train" and p["applicability_grade"] > 0 and p.get("label_source") == "court citation":
            profiles[p["authority_id"]].append(text_of(p["query_id"]))
    rankers = {
        "bm25": BM25({pid: row["text"] for pid, row in authorities.items()}),
        "citing_context_bm25": BM25({pid: " ".join(profiles[pid]) + " " + row["text"]
                                     for pid, row in authorities.items()}),
    }
    report = {}
    for split in ("validation", "test"):
        for source in ("court citation", "assistant-authored pilot"):
            ids = [q for q, r in queries.items() if r["split"] == split and r["label_source"] == source]
            if not ids:
                continue
            rng = random.Random(seed)
            draws = [fixed_list(lambda q, a: rng.random(), ids, grades, comparisons) for _ in range(200)]
            result = {"queries": len(ids),
                      "random": {"ndcg_at_3": sum(d[0] for d in draws) / len(draws),
                                 "pair_accuracy": sum(d[1] for d in draws) / len(draws)},
                      "train_citation_popularity": dict(zip(("ndcg_at_3", "pair_accuracy"),
                          fixed_list(lambda q, a: popularity[a], ids, grades, comparisons, random.Random(seed))))}
            if source == "court citation":
                for name, ranker in rankers.items():
                    scores = {q: ranker.scores(text_of(q)) for q in ids}
                    result[name] = dict(zip(("ndcg_at_3", "pair_accuracy"),
                        fixed_list(lambda q, a: scores[q].get(a, 0.0), ids, grades, comparisons, random.Random(seed))))
                    full = defaultdict(list)
                    for q in ids:
                        ranked = [a for a, _ in sorted(scores[q].items(), key=lambda kv: -kv[1])]
                        positives = {a: g for a, g in grades[q].items() if g > 0}
                        full["ndcg_at_10"].append(dcg([positives.get(a, 0) for a in ranked], 10)
                                                  / dcg(sorted(positives.values(), reverse=True), 10))
                        for k in (10, 30, 100):
                            full[f"recall_at_{k}"].append(len(set(ranked[:k]) & set(positives)) / len(positives))
                        full["mrr"].append(next((1 / (i + 1) for i, a in enumerate(ranked) if a in positives), 0.0))
                    result[f"{name}_full_catalogue"] = {k: sum(v) / len(v) for k, v in full.items()}
                    result[f"{name}_full_catalogue"]["provisions"] = len(authorities)
            report[f"{split} / {source}"] = result
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", nargs="?", type=Path, default=OUT)
    args = parser.parse_args()
    report = evaluate(args.release)
    (args.release / "baselines.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
