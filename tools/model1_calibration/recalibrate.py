"""Refit Model 1's four output heads so its label scores stop saturating.

Model 1 was trained with every unassessed label masked out of the loss. Each record assesses about
two labels per head, so nothing taught the heads that most labels are off, and a typical case scored
most of them above 0.5. This tool keeps the trained encoders and cross-attention frozen, and refits
only the four linear heads on the same training records with unassessed labels counted as
down-weighted negatives. It then calibrates one decision threshold per head on validation data and
writes both into the Inference bundle.

    python -m tools.model1_calibration.recalibrate            # measure, refit, write the bundle
    python -m tools.model1_calibration.recalibrate --dry-run  # measure only

Needs data/Model 1 Training Data/Release 1/training.json and the exported Inference bundle. The heads
as trained are kept beside the weights, so the tool can be run again and always starts from them.
"""
import argparse
import hashlib
import json
import uuid
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from legal_ai import config as paths
from legal_ai.models.common import digest_file
from legal_ai.models.model1 import CONTEXT_LIMIT, FACTS_LIMIT, FIELDS, HEADS, IssueFinder

DATA = paths.DATA / "Model 1 Training Data" / "Release 1" / "training.json"
UNASSESSED_WEIGHTS = (0.02, 0.05, 0.1, 0.25, 0.5)
EPOCHS, EVERY, LR, WEIGHT_DECAY, SEED = 400, 20, 1e-3, 0.01, 41
AS_TRAINED = "heads-as-trained.safetensors"


def load_records(path):
    raw = path.read_bytes()
    bundle = json.loads(raw)
    catalog = bundle["label_catalog"]
    splits = {"train": [], "validation": [], "test": []}
    for row in bundle["records"]:
        context = " | ".join(k + ": " + (row["context"][k] or "unknown") for k in FIELDS)
        targets = {}
        for h in HEADS:
            notes = row["labels"].get(h, {})
            positive, negative = set(notes.get("positive", [])), set(notes.get("negative", []))
            targets[h] = [1 if x in positive else 0 if x in negative else -1 for x in catalog[h]]
        splits[row["split"]].append((row["facts"], context, targets))
    return splits, catalog, hashlib.sha256(raw).hexdigest()


@torch.inference_mode()
def features(finder, records, batch=8):
    """The frozen model's pooled vector for each record."""
    out = []
    for begin in range(0, len(records), batch):
        chunk = records[begin:begin + batch]
        tokens = []
        for column, limit in ((0, FACTS_LIMIT), (1, CONTEXT_LIMIT)):
            encoded = finder.tokenizer([r[column] for r in chunk], padding=True, truncation=False,
                                       return_token_type_ids=False, return_tensors="pt")
            if encoded.input_ids.shape[1] > limit:
                raise ValueError(f"A record exceeds the model's {limit}-token input limit.")
            tokens.append(encoded)
        out.append(finder.model.pooled(*tokens).float())
        if (begin // batch) % 20 == 0:
            print(f"  features {begin + len(chunk)}/{len(records)}", flush=True)
    return torch.cat(out)


def cached_features(finder, splits, key):
    paths.INDEX.mkdir(parents=True, exist_ok=True)
    cache = paths.INDEX / f"model1-features-{key}.npz"
    if not cache.is_file():
        np.savez(cache, **{s: features(finder, records).numpy() for s, records in splits.items()})
    stored = np.load(cache)
    return {s: torch.from_numpy(stored[s]) for s in splits}


def target_tensor(records, head):
    return torch.tensor([r[2][head] for r in records])


def average_precision(scores, positive):
    order = scores.argsort(descending=True)
    hits = positive[order].float()
    if hits.sum() == 0:
        return None
    precision = hits.cumsum(0) / torch.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / hits.sum())


def measure(probabilities, targets, thresholds):
    """Ranking and calibration measures per head. Unassessed labels count as negatives for the
    ranking and F1 figures; `explicit_auroc` uses only the labels a record explicitly assessed."""
    report = {}
    for h in HEADS:
        p, y = probabilities[h], targets[h]
        rows = [i for i in range(len(y)) if (y[i] == 1).any()]
        top1 = sum(bool(y[i][p[i].argmax()] == 1) for i in rows) / len(rows)
        top2 = sum(bool((y[i][p[i].topk(min(2, p.shape[1])).indices] == 1).any()) for i in rows) / len(rows)
        precisions = [average_precision(p[i], y[i] == 1) for i in rows]
        predicted = p >= thresholds[h]
        tp = int((predicted & (y == 1)).sum())
        fp = int((predicted & (y != 1)).sum())
        fn = int((~predicted & (y == 1)).sum())
        positive, negative = p[y == 1], p[y == 0]
        if len(positive) and len(negative):
            auroc = float(((positive[:, None] > negative[None, :]).float().mean()
                           + 0.5 * (positive[:, None] == negative[None, :]).float().mean()))
        else:
            auroc = None
        report[h] = {
            "records": len(rows), "top1": round(top1, 3), "top2": round(top2, 3),
            "mean_average_precision": round(sum(precisions) / len(precisions), 3),
            "labels_at_or_above_threshold_median": float(predicted.sum(1).float().median()),
            "labels_at_or_above_threshold_mean": round(float(predicted.sum(1).float().mean()), 2),
            "f1_at_threshold": round(2 * tp / (2 * tp + fp + fn), 3) if 2 * tp + fp + fn else None,
            "threshold": thresholds[h], "explicit_auroc": None if auroc is None else round(auroc, 3),
        }
    return report


def probabilities(heads, x):
    return {h: torch.sigmoid(x @ w.T + b) for h, (w, b) in heads.items()}


def selection_score(report):
    return sum(r["mean_average_precision"] for r in report.values()) / len(report)


def fit(start, x, targets, unassessed_weight, validation):
    """Refit all four heads; return the state with the best validation ranking."""
    torch.manual_seed(SEED)
    params = {h: (w.clone().requires_grad_(), b.clone().requires_grad_()) for h, (w, b) in start.items()}
    optimizer = torch.optim.AdamW([t for pair in params.values() for t in pair], lr=LR, weight_decay=WEIGHT_DECAY)
    weights = {h: torch.where(targets[h] >= 0, 1.0, unassessed_weight) for h in HEADS}
    goals = {h: (targets[h] == 1).float() for h in HEADS}
    best = None
    half = {h: 0.5 for h in HEADS}
    for epoch in range(1, EPOCHS + 1):
        optimizer.zero_grad()
        loss = sum(F.binary_cross_entropy_with_logits(x @ w.T + b, goals[h], weight=weights[h])
                   for h, (w, b) in params.items())
        loss.backward()
        optimizer.step()
        if epoch % EVERY == 0:
            state = {h: (w.detach().clone(), b.detach().clone()) for h, (w, b) in params.items()}
            score = selection_score(measure(probabilities(state, validation[0]), validation[1], half))
            if best is None or score > best[0] + 1e-9:
                best = (score, epoch, state)
    return best


def calibrate(p, y, grid=tuple(i / 100 for i in range(5, 96, 5))):
    """The threshold with the best F1, counting unassessed labels as negatives."""
    def f1(t):
        predicted = p >= t
        tp = int((predicted & (y == 1)).sum())
        return 2 * tp / (2 * tp + int((predicted & (y != 1)).sum()) + int((~predicted & (y == 1)).sum()) or 1)
    return max(grid, key=lambda t: (f1(t), t))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", type=Path, default=paths.MODEL1_BUNDLE)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", type=Path, help="Write the before-and-after measures to this JSON file.")
    args = parser.parse_args()

    splits, catalog, data_sha = load_records(args.data)
    finder = IssueFinder(args.bundle, run_on=torch.device("cpu"))
    if finder.catalog != catalog:
        raise ValueError("The bundle's label catalogue differs from the training data.")
    meta = json.loads((args.bundle / "model.json").read_text(encoding="utf-8"))
    weights = load_file(str(args.bundle / "model.safetensors"))
    kept = args.bundle / AS_TRAINED
    if kept.is_file():      # a second run starts from the heads as trained, not from an earlier refit
        weights.update(load_file(str(kept)))
    encoder_key = hashlib.sha256("".join(sorted(
        f"{k}:{float(v.float().sum()):.6f}" for k, v in weights.items() if not k.startswith("outputs."))).encode()).hexdigest()[:12]
    print("Computing frozen features (cached after the first run)...", flush=True)
    x = cached_features(finder, splits, f"{encoder_key}-{data_sha[:12]}")
    targets = {s: {h: target_tensor(records, h) for h in HEADS} for s, records in splits.items()}
    start = {h: (weights[f"outputs.{h}.weight"].float(), weights[f"outputs.{h}.bias"].float()) for h in HEADS}
    half = {h: 0.5 for h in HEADS}
    before = {s: measure(probabilities(start, x[s]), targets[s], half) for s in ("validation", "test")}

    trials = []
    for weight in UNASSESSED_WEIGHTS:
        score, epoch, state = fit(start, x["train"], targets["train"], weight, (x["validation"], targets["validation"]))
        trials.append({"unassessed_weight": weight, "epoch": epoch, "validation_map": round(score, 4), "state": state})
        print(f"  unassessed weight {weight}: best validation MAP {score:.4f} at epoch {epoch}", flush=True)
    chosen = max(trials, key=lambda t: t["validation_map"])
    state = chosen["state"]
    validation_p = probabilities(state, x["validation"])
    thresholds = {h: calibrate(validation_p[h], targets["validation"][h]) for h in HEADS}
    after = {s: measure(probabilities(state, x[s]), targets[s], thresholds) for s in ("validation", "test")}
    report = {
        "method": "heads refitted on frozen features; unassessed labels as down-weighted negatives",
        "data_sha256": data_sha, "unassessed_weight": chosen["unassessed_weight"], "epoch": chosen["epoch"],
        "trials": [{k: v for k, v in t.items() if k != "state"} for t in trials],
        "thresholds": thresholds, "before": before, "after": after,
    }
    print(json.dumps(report, indent=2))
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.dry_run:
        return

    if not kept.is_file():
        save_file({k: v.contiguous() for k, v in weights.items() if k.startswith("outputs.")}, str(kept))
    for h, (w, b) in state.items():
        weights[f"outputs.{h}.weight"], weights[f"outputs.{h}.bias"] = w.contiguous(), b.contiguous()
    temporary = args.bundle / f".weights-{uuid.uuid4().hex}.partial"
    try:
        save_file(weights, str(temporary))
        temporary.replace(args.bundle / "model.safetensors")
    finally:
        temporary.unlink(missing_ok=True)
    meta.pop("thresholds_note", None)
    meta.update({
        "heads_as_trained": {"file": AS_TRAINED, "sha256": digest_file(kept),
                             "note": "The four heads before refitting, trained with unassessed labels masked out of the loss."},
        "calibration": {k: report[k] for k in ("method", "data_sha256", "unassessed_weight", "epoch")},
        "thresholds": thresholds,
        "validation": after["validation"], "test": after["test"],
        "weight_sha256": digest_file(args.bundle / "model.safetensors"),
    })
    (args.bundle / "model.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("Wrote the refitted heads and thresholds to", args.bundle)


if __name__ == "__main__":
    main()
