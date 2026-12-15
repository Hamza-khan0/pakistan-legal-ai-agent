"""Score Model 3 on its own held-out packages and study its decision thresholds.

    python -m legal_ai.evaluate_gate predict --split validation --out predictions-validation.json
    python -m legal_ai.evaluate_gate report predictions-validation.json [--thresholds 0.5 0.5]
    python -m legal_ai.evaluate_gate calibrate predictions-validation.json

    python -m legal_ai.evaluate_gate calibrate predictions-validation.json --write
    python -m legal_ai.evaluate_gate deployed --ranks rerank-validation.json --out deployed-validation.json
    python -m legal_ai.evaluate_gate check deployed-validation.json [--write]

`predict` runs the trained gate over every package of a split and saves its probabilities beside the
labels. `report` scores saved predictions at given thresholds. `calibrate` finds the pair of gap
thresholds with the best balanced decision quality on the saved predictions; `--write` stores them in
the bundle's model.json, keeping the exported ones beside them.

Those packages are built by removing provisions from what a court cited. `deployed` scores the gate
on the packages the pipeline actually builds instead: the top six of the search and Model 2 for each
held-out query (the ranks saved by `python -m legal_ai.evaluate_rerank --save`). A package has an
authority gap when a provision the court relied on is not in it. `check` reports how well the gate's
authority-gap score separates the complete packages from the incomplete ones, with a 95% interval;
`--write` records the result in the bundle. The pipeline acts on the gate's decisions only when the
interval's lower end is at least 0.6, and otherwise reports them as advisory.
"""
import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch

from . import config as paths
from .library import _rows
from .models.common import attention_pool
from .models.model3 import AUTHORITY_LIMIT, DECISIONS, MAX_PACKAGE, SufficiencyGate
from .pipeline import fuse_ranks

RELEASE = paths.DATA / "Model 3 Training Data" / "Release 1"
RELIABLE_FROM = 0.6      # lowest acceptable lower end of the authority-gap AUROC interval on pipeline packages


@torch.inference_mode()
def package_outputs(model, tokenizer, package, authorities, cache):
    """The model's raw outputs for one package. Authority encodings are cached by id."""
    query = tokenizer(package["facts"], package["issue"], return_tensors="pt")
    ids = [item["authority_id"] for item in package["items"]]
    for begin in range(0, len(ids), 6):
        missing = [i for i in ids[begin:begin + 6] if i not in cache]
        if missing:
            legal = tokenizer([authorities[i]["text"] for i in missing], padding=True, truncation=True,
                              max_length=AUTHORITY_LIMIT, return_tensors="pt")
            encoded = model.legal_encoder(**legal).last_hidden_state
            for row, authority_id in enumerate(missing):
                cache[authority_id] = encoded[row, :int(legal["attention_mask"][row].sum())].to(torch.float16).clone()
    states = [cache[i].to(torch.float32) for i in ids]
    longest = max(s.shape[0] for s in states)
    authority = torch.zeros(len(states), longest, states[0].shape[1])
    amask = torch.zeros(len(states), longest, dtype=torch.long)
    for row, state in enumerate(states):
        authority[row, :state.shape[0]] = state
        amask[row, :state.shape[0]] = 1
    facts = model.fact_encoder(**query).last_hidden_state
    qmask = query["attention_mask"]
    n = authority.shape[0]
    issue = attention_pool(facts, qmask, model.query_pool)
    facts, qmask_n = facts.expand(n, -1, -1), qmask.expand(n, -1)
    for fact_cross, legal_cross in model.blocks:
        facts, authority = fact_cross(facts, authority, amask), legal_cross(authority, facts, qmask_n)
    items = model.item_projection(torch.cat((attention_pool(facts, qmask_n, model.query_pool),
                                             attention_pool(authority, amask, model.authority_pool)), dim=-1))
    token = model.package_token + model.issue_projection(issue)[:, None, :]
    encoded = model.set_norm(model.set_encoder(torch.cat((token, items[None]), dim=1)))[0]
    package_state, item_states = encoded[:1], encoded[1:]
    return {
        "authority_gap": float(model.authority_gap(package_state).sigmoid()),
        "fact_gap": float(model.fact_gap(package_state).sigmoid()),
        "missing_acts": model.missing_acts(package_state).sigmoid()[0].tolist(),
        "include": model.include(item_states).squeeze(-1).sigmoid().tolist(),
        "unsupported": model.unsupported(item_states).squeeze(-1).sigmoid().tolist(),
    }


def predict(split, out, limit=0):
    gate = SufficiencyGate(run_on=torch.device("cpu"))
    authorities = {a["id"]: a for a in _rows(RELEASE / "authorities.jsonl")}
    packages = [p for p in _rows(RELEASE / "packages.jsonl") if p["split"] == split]
    if limit:
        packages = packages[:limit]
    cache, rows, started = {}, [], time.time()
    for number, package in enumerate(packages, 1):
        scores = package_outputs(gate.model, gate.tokenizer, package, authorities, cache)
        rows.append({
            "id": package["id"], "query_id": package["query_id"], "variant": package["variant"],
            "label_source": package["label_source"], "authority_gap": package["authority_gap"],
            "fact_gap": package["fact_gap"], "decision": package["decision"], "missing_acts": package["missing_acts"],
            "items": [{"authority_id": i["authority_id"], "include": i["include"], "facts_support": i["facts_support"]}
                      for i in package["items"]],
            "scores": scores,
        })
        if number % 50 == 0:
            print(f"{number}/{len(packages)} packages, {time.time() - started:.0f}s", flush=True)
    Path(out).write_text(json.dumps({"split": split, "thresholds": gate.thresholds, "rows": rows}), encoding="utf-8")
    print(f"Saved {len(rows)} packages to {out}")


def deployed(ranks, out):
    """Score the gate on the pipeline's own packages for the queries in a saved rerank evaluation."""
    saved = json.loads(Path(ranks).read_text(encoding="utf-8"))
    release = paths.MODEL2_RELEASE
    queries = {q["id"]: q for q in _rows(release / "queries.jsonl")}
    authorities = {a["id"]: a for a in _rows(release / "authorities.jsonl")}
    grades = defaultdict(dict)
    for pair in _rows(release / "candidate-pairs.jsonl"):
        if int(pair["applicability_grade"]) > 0:
            grades[pair["query_id"]][pair["authority_id"]] = int(pair["applicability_grade"])
    gate = SufficiencyGate(run_on=torch.device("cpu"))
    cache, rows, started = {}, [], time.time()
    for number, entry in enumerate(saved["rows"], 1):
        query, cited = queries[entry["id"]], grades[entry["id"]]
        # Essential provisions as in Model 3's training data: the grade-2 ones, or every cited one.
        essential = {a for a, g in cited.items() if g == 2} or set(cited)
        chosen = fuse_ranks(entry["search"], entry["model2"])[:MAX_PACKAGE]
        package = {"facts": query["facts"], "issue": query["hypothesis"], "items": [{"authority_id": a} for a in chosen]}
        scores = package_outputs(gate.model, gate.tokenizer, package, authorities, cache)
        rows.append({
            "id": entry["id"], "query_id": entry["id"], "variant": "deployed", "label_source": "court citation",
            "authority_gap": int(not essential <= set(chosen)), "fact_gap": 0,
            "decision": "sufficient" if essential <= set(chosen) else "missing_authority", "missing_acts": [],
            "essential_found": len(essential & set(chosen)), "essential": len(essential),
            "items": [{"authority_id": a, "include": int(a in cited), "facts_support": None} for a in chosen],
            "scores": scores,
        })
        if number % 25 == 0:
            print(f"{number}/{len(saved['rows'])} packages, {time.time() - started:.0f}s", flush=True)
    Path(out).write_text(json.dumps({"split": saved["report"]["split"] + " (deployed packages)",
                                     "thresholds": gate.thresholds, "rows": rows}), encoding="utf-8")
    print(f"Saved {len(rows)} packages to {out}")


def deployed_check(rows, thresholds, split, resamples=2000, seed=7):
    """How well the gate separates the pipeline's complete packages from its incomplete ones."""
    scores = [r["scores"]["authority_gap"] for r in rows]
    gaps = [r["authority_gap"] for r in rows]
    if len(set(gaps)) < 2:
        raise ValueError("Gate evaluation requires both complete and incomplete packages.")
    rng, draws = random.Random(seed), []
    while len(draws) < resamples:
        picked = [rng.randrange(len(rows)) for _ in rows]
        value = auroc([scores[i] for i in picked], [gaps[i] for i in picked])
        if value is not None:
            draws.append(value)
    draws.sort()
    low, high = draws[int(0.025 * resamples)], draws[int(0.975 * resamples) - 1]
    proceeds = [r["scores"]["authority_gap"] < thresholds["authority_gap"] and r["scores"]["fact_gap"] < thresholds["fact_gap"]
                for r in rows]
    complete = [p for p, g in zip(proceeds, gaps) if not g]
    incomplete = [p for p, g in zip(proceeds, gaps) if g]
    return {
        "data": f"{len(rows)} packages the pipeline built for {split} court-citation queries",
        "packages_missing_an_essential_provision": sum(gaps),
        "authority_gap_auroc": round(auroc(scores, gaps), 3), "interval_95": [round(low, 3), round(high, 3)],
        "proceeds_on_complete_packages": f"{sum(complete)}/{len(complete)}",
        "proceeds_on_incomplete_packages": f"{sum(incomplete)}/{len(incomplete)}",
        "reliable_from": RELIABLE_FROM, "reliable": low >= RELIABLE_FROM,
    }


def write_thresholds(folder, thresholds, source):
    """Store calibrated thresholds in a bundle's model.json, keeping the exported ones."""
    path = Path(folder) / "model.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta.setdefault("thresholds_as_exported", dict(meta["thresholds"]))
    meta["thresholds"] = {**meta["thresholds_as_exported"], **thresholds}
    meta["threshold_calibration"] = source
    path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def auroc(scores, labels):
    pairs = sorted(zip(scores, labels))
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    rank_sum, index = 0.0, 0
    while index < len(pairs):
        end = index
        while end < len(pairs) and pairs[end][0] == pairs[index][0]:
            end += 1
        rank_sum += sum(label for _, label in pairs[index:end]) * (index + end + 1) / 2
        index = end
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def decisions(rows, t_authority, t_fact):
    return [DECISIONS[int(r["scores"]["authority_gap"] >= t_authority) + 2 * int(r["scores"]["fact_gap"] >= t_fact)]
            for r in rows]


def decision_report(rows, t_authority, t_fact):
    predicted = decisions(rows, t_authority, t_fact)
    truth = [r["decision"] for r in rows]
    report = {"thresholds": {"authority_gap": t_authority, "fact_gap": t_fact},
              "accuracy": sum(p == t for p, t in zip(predicted, truth)) / len(rows)}
    f1s = []
    for label in DECISIONS:
        tp = sum(p == label and t == label for p, t in zip(predicted, truth))
        fp = sum(p == label and t != label for p, t in zip(predicted, truth))
        fn = sum(p != label and t == label for p, t in zip(predicted, truth))
        f1s.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
        report[label] = {"predicted": tp + fp, "actual": tp + fn, "f1": round(f1s[-1], 3),
                         "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                         "recall": round(tp / (tp + fn), 3) if tp + fn else None}
    report["macro_f1"] = sum(f1s) / len(f1s)
    # The gate's two errors that matter most downstream.
    sufficient = [p for p, t in zip(predicted, truth) if t == "sufficient"]
    gapped = [p for p, t in zip(predicted, truth) if t != "sufficient"]
    report["proceeds_when_sufficient"] = round(sum(p == "sufficient" for p in sufficient) / len(sufficient), 3)
    report["proceeds_when_gap"] = round(sum(p == "sufficient" for p in gapped) / len(gapped), 3)
    by_variant = defaultdict(list)
    for row, p in zip(rows, predicted):
        by_variant[row["variant"]].append(p == row["decision"])
    report["by_variant"] = {v: round(sum(hits) / len(hits), 3) for v, hits in sorted(by_variant.items())}
    return report


def court(rows):
    return [r for r in rows if r["label_source"] == "court citation"]


def summary(rows):
    return {
        "packages": len(rows),
        "authority_gap_auroc": auroc([r["scores"]["authority_gap"] for r in rows], [r["authority_gap"] for r in rows]),
        "fact_gap_auroc": auroc([r["scores"]["fact_gap"] for r in rows], [r["fact_gap"] for r in rows]),
        "include_auroc": auroc([s for r in rows for s in r["scores"]["include"]],
                               [i["include"] for r in rows for i in r["items"]]),
    }


def calibrate(rows, steps=99):
    """Gap thresholds with the best macro-F1 over the four decisions."""
    grid = [(i + 1) / (steps + 1) for i in range(steps)]
    best = None
    for t_authority in grid:
        for t_fact in grid:
            predicted = decisions(rows, t_authority, t_fact)
            truth = [r["decision"] for r in rows]
            f1s = []
            for label in DECISIONS:
                tp = sum(p == label and t == label for p, t in zip(predicted, truth))
                total = sum(p == label for p in predicted) + sum(t == label for t in truth)
                f1s.append(2 * tp / total if total else 0.0)
            score = sum(f1s) / len(f1s)
            if best is None or score > best[0]:
                best = (score, t_authority, t_fact)
    return best


def support_threshold(rows, steps=99, precision=0.5):
    """The lowest threshold at which a "facts not established" flag is right at least half the time.
    Returns None when no threshold reaches that precision."""
    pairs = [(score, 1 - item["facts_support"]) for r in rows for score, item in zip(r["scores"]["unsupported"], r["items"])
             if item["facts_support"] is not None]
    for threshold in ((i + 1) / (steps + 1) for i in range(steps)):
        flagged = [y for score, y in pairs if score >= threshold]
        if flagged and sum(flagged) / len(flagged) >= precision:
            return threshold, round(sum(flagged) / len(flagged), 3), round(sum(flagged) / max(sum(y for _, y in pairs), 1), 3)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("predict")
    p.add_argument("--split", default="validation", choices=("train", "validation", "test"))
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    r = commands.add_parser("report")
    r.add_argument("predictions")
    r.add_argument("--thresholds", type=float, nargs=2, metavar=("AUTHORITY", "FACT"))
    c = commands.add_parser("calibrate")
    c.add_argument("predictions")
    c.add_argument("--write", action="store_true", help="Store the thresholds in the Model 3 bundle's model.json.")
    d = commands.add_parser("deployed")
    d.add_argument("--ranks", required=True, help="A file saved by python -m legal_ai.evaluate_rerank --save.")
    d.add_argument("--out", required=True)
    k = commands.add_parser("check")
    k.add_argument("predictions", help="A file saved by the deployed command.")
    k.add_argument("--write", action="store_true", help="Record the result in the Model 3 bundle's model.json.")
    args = parser.parse_args()
    if args.command == "check":
        saved = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
        path = paths.MODEL3_BUNDLE / "model.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        result = deployed_check(saved["rows"], meta["thresholds"], saved["split"].split(" ")[0])
        print(json.dumps(result, indent=2))
        if args.write:
            meta["deployed_check"] = result
            path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            print("Recorded in", path)
        return
    if args.command == "predict":
        predict(args.split, args.out, args.limit)
        return
    if args.command == "deployed":
        deployed(args.ranks, args.out)
        return
    saved = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    rows = court(saved["rows"])
    if args.command == "report":
        t = args.thresholds or (saved["thresholds"]["authority_gap"], saved["thresholds"]["fact_gap"])
        print(json.dumps({"split": saved["split"], **summary(rows), "decision": decision_report(rows, *t)}, indent=2))
    else:
        score, t_authority, t_fact = calibrate(rows)
        report = decision_report(rows, t_authority, t_fact)
        thresholds = {"authority_gap": t_authority, "fact_gap": t_fact}
        support = support_threshold(rows)
        if support:
            thresholds["unsupported"] = support[0]
        print(json.dumps({"split": saved["split"], "macro_f1": score, "thresholds": thresholds,
                          "unsupported_flag": dict(zip(("threshold", "precision", "recall"), support)) if support else None,
                          "decision": report}, indent=2))
        if args.write:
            write_thresholds(paths.MODEL3_BUNDLE, thresholds, {
                "method": "gap thresholds with the best macro-F1 over the four decisions; the facts-not-established "
                          "flag at the lowest threshold where it is right at least half the time",
                "data": f"{len(rows)} court-citation packages, {saved['split']} split",
                "macro_f1": round(score, 3), "accuracy": round(report["accuracy"], 3),
                "proceeds_when_sufficient": report["proceeds_when_sufficient"],
                "proceeds_when_gap": report["proceeds_when_gap"]})
            print("Wrote the thresholds to", paths.MODEL3_BUNDLE / "model.json")


if __name__ == "__main__":
    main()
