"""Refit Model 2's scoring layer on the candidates it actually ranks.

Model 2 was trained on Release 2, where each query's wrong candidates are keyword matches and
popular provisions. In the pipeline it reranks the top results of the library search, which are much
harder to tell apart, and there it ordered them worse than the search did. This tool keeps the
encoders, cross-attention and heads frozen and refits only the final scoring layer (one linear
layer) on Release 3, which adds each query's best uncited search results as wrong candidates.

    python -m tools.model2_calibration.refit features   # cache every pair's features (about an hour on CPU)
    python -m tools.model2_calibration.refit fit        # refit, measure, write the bundle
    python -m tools.model2_calibration.refit fit --dry-run

The refit is selected on the validation queries and judged on the test queries, both as deployed:
the search's top 50 for each held-out query, ordered by the pipeline's rank fusion. The bundle is
changed only when the refit beats the layer as trained on validation; the layer as trained is kept
beside the weights so the tool can be run again.

A full retrain on Release 3 (the Model 2 notebook on a GPU) supersedes this.
"""
import argparse
import json
import time
import uuid
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from legal_ai import config as paths
from legal_ai.library import LegalLibrary, _rows
from legal_ai.models.common import digest_file
from legal_ai.models.model2 import AUTHORITY_LIMIT, QUERY_LIMIT, Reranker
from legal_ai.pipeline import RERANK_K, RERANK_WEIGHT, fuse_ranks
from legal_ai.text import fit_facts

RELEASE = paths.DATA / "Model 2 Training Data" / "Release 3"
DEPTH = 50                       # search results the pipeline hands to Model 2
PACKAGE = 6                      # authorities the pipeline keeps
AS_TRAINED = "scoring-layer-as-trained.safetensors"
EPOCHS, EVERY, LR, SEED = 600, 20, 3e-4, 73
WEIGHT_DECAYS = (0.0, 0.01, 0.1)


def cache_path(bundle, split):
    key = json.loads((Path(bundle) / "model.json").read_text(encoding="utf-8"))
    key = key.get("scoring_layer_as_trained", {}).get("bundle_sha256", key["weight_sha256"])[:12]
    return paths.INDEX / f"model2-pair-features-{key}-{split}.npz"


@torch.inference_mode()
def pair_features(reranker, facts, hypothesis, candidates, texts, states):
    """The vector Model 2's scoring layer reads for each candidate. Authority encodings are cached."""
    tokenizer, model = reranker.tokenizer, reranker.model
    captured = []
    hook = model.applicability.register_forward_hook(lambda module, inputs, output: captured.append(inputs[0]))
    try:
        query = tokenizer(facts, hypothesis, return_tensors="pt")
        query_states = model.encode_query(query)
        missing = [a for a in candidates if a not in states]
        for begin in range(0, len(missing), 8):
            chunk = missing[begin:begin + 8]
            legal = tokenizer([texts[a] for a in chunk], padding=True, truncation=True, max_length=AUTHORITY_LIMIT,
                              return_tensors="pt")
            encoded = model.encode_authority(legal)
            for row, authority in enumerate(chunk):
                states[authority] = encoded[row, :int(legal["attention_mask"][row].sum())].to(torch.float16).clone()
        order = sorted(range(len(candidates)), key=lambda i: states[candidates[i]].shape[0])
        rows = [None] * len(candidates)
        for begin in range(0, len(order), 16):
            chunk = order[begin:begin + 16]
            longest = max(states[candidates[i]].shape[0] for i in chunk)
            legal_states = torch.zeros(len(chunk), longest, query_states.shape[-1])
            mask = torch.zeros(len(chunk), longest, dtype=torch.long)
            for row, i in enumerate(chunk):
                state = states[candidates[i]].to(torch.float32)
                legal_states[row, :state.shape[0]] = state
                mask[row, :state.shape[0]] = 1
            captured.clear()
            model.fuse(query_states.expand(len(chunk), -1, -1), query["attention_mask"].expand(len(chunk), -1),
                       legal_states, mask)
            for row, i in enumerate(chunk):
                rows[i] = captured[0][row].to(torch.float16).numpy()
    finally:
        hook.remove()
    return np.stack(rows)


def cache_features(bundle):
    """Write one feature file per split: training queries with their Release 3 candidates, and held-out
    queries with the search's top results."""
    reranker = Reranker(bundle, run_on=torch.device("cpu"))
    library = LegalLibrary(embedding_model="none")
    texts = {a["id"]: a["text"] for a in _rows(RELEASE / "authorities.jsonl")}
    queries = {q["id"]: q for q in _rows(RELEASE / "queries.jsonl")}
    grades = defaultdict(dict)
    for pair in _rows(RELEASE / "candidate-pairs.jsonl"):
        grades[pair["query_id"]][pair["authority_id"]] = int(pair["applicability_grade"])
    states = {}
    paths.INDEX.mkdir(parents=True, exist_ok=True)
    for split in ("validation", "test", "train"):
        target = cache_path(bundle, split)
        if target.is_file():
            print(split, "already cached:", target.name, flush=True)
            continue
        chosen = [q for q in queries.values() if q["split"] == split and
                  (split == "train" or q["label_source"] == "court citation") and any(grades[q["id"]].values())]
        features, owner, authority_ids, grade, started = [], [], [], [], time.time()
        for number, query in enumerate(chosen, 1):
            if split == "train":
                candidates = list(grades[query["id"]])
            else:           # as deployed: the search's order is the order of the rows
                text = (query["facts"] + " " + query["hypothesis"]).replace("[provision]", " ")
                candidates = [a.id for a, _ in library.search(text, k=DEPTH)]
            facts, _ = fit_facts(reranker.tokenizer, query["facts"], query["hypothesis"], QUERY_LIMIT)
            features.append(pair_features(reranker, facts, query["hypothesis"], candidates, texts, states))
            owner += [query["id"]] * len(candidates)
            authority_ids += candidates
            grade += [grades[query["id"]].get(a, 0) for a in candidates]
            if number % 25 == 0:
                print(f"{split}: {number}/{len(chosen)} queries, {time.time() - started:.0f}s, "
                      f"{len(states)} authorities encoded", flush=True)
        temporary = target.with_suffix(".partial.npz")
        np.savez(temporary, features=np.concatenate(features), query=np.array(owner), authority=np.array(authority_ids),
                 grade=np.array(grade, dtype=np.int8))
        temporary.replace(target)
        print("Saved", target.name, flush=True)


def load(bundle, split):
    stored = np.load(cache_path(bundle, split))
    groups = defaultdict(list)
    for row, query in enumerate(stored["query"]):
        groups[str(query)].append(row)
    cited = defaultdict(int)       # every provision the court cited, retrieved or not
    for pair in _rows(RELEASE / "candidate-pairs.jsonl"):
        cited[pair["query_id"]] += int(pair["applicability_grade"]) > 0
    return {"x": torch.from_numpy(stored["features"].astype(np.float32)), "grade": stored["grade"],
            "authority": [str(a) for a in stored["authority"]], "groups": dict(groups), "cited": cited}


def comparisons(data):
    """Row pairs (higher grade, lower grade) within each query."""
    higher, lower = [], []
    for rows in data["groups"].values():
        for a in rows:
            for b in rows:
                if data["grade"][a] > data["grade"][b]:
                    higher.append(a)
                    lower.append(b)
    return torch.tensor(higher), torch.tensor(lower)


def deployed_measures(data, scores, weight=RERANK_WEIGHT):
    """The share of each query's court-cited provisions that reach the package, for three orderings of
    the search's results."""
    totals = defaultdict(lambda: defaultdict(float))
    for query, rows in data["groups"].items():
        ids = [data["authority"][r] for r in rows]          # search order
        cited = {data["authority"][r] for r in rows if data["grade"][r] > 0}
        by_score = [ids[i] for i in sorted(range(len(rows)), key=lambda i: -float(scores[rows[i]]))]
        orders = {"search": ids, "model2": by_score, "fused": fuse_ranks(ids, by_score, weight, RERANK_K)}
        for name, order in orders.items():
            found = [a for a in order[:PACKAGE] if a in cited]
            totals[name]["recall"] += len(found) / data["cited"][query]
            totals[name]["any"] += bool(found)
            totals[name]["mrr"] += next((1 / (i + 1) for i, a in enumerate(order) if a in cited), 0.0)
    count = len(data["groups"])
    return {name: {f"recall@{PACKAGE}": round(v["recall"] / count, 3), f"any@{PACKAGE}": round(v["any"] / count, 3),
                   "mrr": round(v["mrr"] / count, 3)} for name, v in totals.items()}


def selection(report):
    return report["fused"][f"recall@{PACKAGE}"], report["fused"]["mrr"]


def fit(train, validation, start, weight_decay):
    torch.manual_seed(SEED)
    weight, bias = start[0].clone().requires_grad_(), start[1].clone().requires_grad_()
    optimizer = torch.optim.AdamW([weight, bias], lr=LR, weight_decay=weight_decay)
    higher, lower = comparisons(train)
    best = None
    for epoch in range(1, EPOCHS + 1):
        optimizer.zero_grad()
        scores = train["x"] @ weight + bias
        loss = F.softplus(scores[lower] - scores[higher]).mean()
        loss.backward()
        optimizer.step()
        if epoch % EVERY == 0:
            with torch.no_grad():
                report = deployed_measures(validation, validation["x"] @ weight + bias)
            if best is None or selection(report) > selection(best[0]):
                best = (report, epoch, weight.detach().clone(), bias.detach().clone(), float(loss))
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("features", "fit"))
    parser.add_argument("--bundle", type=Path, default=paths.MODEL2_BUNDLE)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", type=Path, help="Write the measures to this JSON file.")
    args = parser.parse_args()
    if args.command == "features":
        cache_features(args.bundle)
        return

    weights = load_file(str(args.bundle / "model.safetensors"))
    kept = args.bundle / AS_TRAINED
    if kept.is_file():
        weights.update(load_file(str(kept)))
    start = (weights["applicability.weight"].float()[0], weights["applicability.bias"].float()[0])
    train, validation, test = (load(args.bundle, s) for s in ("train", "validation", "test"))
    as_trained = {"validation": deployed_measures(validation, validation["x"] @ start[0] + start[1]),
                  "test": deployed_measures(test, test["x"] @ start[0] + start[1])}
    trials = []
    for weight_decay in WEIGHT_DECAYS:
        report, epoch, weight, bias, loss = fit(train, validation, start, weight_decay)
        trials.append({"weight_decay": weight_decay, "epoch": epoch, "training_loss": round(loss, 4),
                       "validation": report, "state": (weight, bias)})
        print(f"  weight decay {weight_decay}: best at epoch {epoch}, validation fused {report['fused']}", flush=True)
    chosen = max(trials, key=lambda t: selection(t["validation"]))
    weight, bias = chosen["state"]
    refit = {"validation": chosen["validation"], "test": deployed_measures(test, test["x"] @ weight + bias)}
    better = selection(refit["validation"]) > selection(as_trained["validation"])
    report = {
        "method": "scoring layer refitted on Release 3 with encoders, cross-attention and heads frozen",
        "measured_on": f"the library search's top {DEPTH} for each held-out court-citation query; package of {PACKAGE}; "
                       f"fused = rank fusion with the search order at weight {RERANK_WEIGHT}",
        "queries": {"train": len(train["groups"]), "validation": len(validation["groups"]), "test": len(test["groups"])},
        "weight_decay": chosen["weight_decay"], "epoch": chosen["epoch"],
        "trials": [{k: v for k, v in t.items() if k != "state"} for t in trials],
        "as_trained": as_trained, "refit": refit, "refit_better_on_validation": better,
    }
    print(json.dumps(report, indent=2))
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.dry_run:
        return
    if not better:
        print("The refit does not beat the layer as trained on validation; the bundle is unchanged.")
        return
    meta = json.loads((args.bundle / "model.json").read_text(encoding="utf-8"))
    if not kept.is_file():
        save_file({k: v.contiguous() for k, v in weights.items() if k.startswith("applicability.")}, str(kept))
        meta["scoring_layer_as_trained"] = {"file": AS_TRAINED, "sha256": digest_file(kept),
                                            "bundle_sha256": meta["weight_sha256"]}
    weights["applicability.weight"] = weight[None].to(weights["applicability.weight"].dtype).contiguous()
    weights["applicability.bias"] = bias[None].to(weights["applicability.bias"].dtype).contiguous()
    temporary = args.bundle / f".weights-{uuid.uuid4().hex}.partial"
    try:
        save_file(weights, str(temporary))
        temporary.replace(args.bundle / "model.safetensors")
    finally:
        temporary.unlink(missing_ok=True)
    meta["scoring_layer_refit"] = {k: report[k] for k in ("method", "measured_on", "weight_decay", "epoch", "as_trained", "refit")}
    meta["weight_sha256"] = digest_file(args.bundle / "model.safetensors")
    (args.bundle / "model.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("Wrote the refitted scoring layer to", args.bundle)


if __name__ == "__main__":
    main()
