"""Load and validate the first Model 2 training release, with an optional tensor smoke test."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from .build import OUT, rows

SPLITS = ("train", "validation", "test")
HEAD_LABELS = {
    "factual_applicability": ("distinguishable", "background", "direct"),
    "legal_ingredient_matching": ("not_met", "partly_met", "met", "unknown"),
    "exception_or_conflict": ("not_triggered", "triggered", "unknown"),
    "authority_stance": ("adverse", "neutral", "supporting"),
}
UNASSESSED = -100


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_verified(folder, report, filename):
    path = folder / filename
    entry = report["files"][filename]
    require(sha256(path.read_bytes()).hexdigest() == entry["sha256"], f"Checksum mismatch: {filename}")
    records = list(rows(path))
    require(len(records) == entry["records"], f"Unexpected row count: {filename}")
    return records


def index_by_id(records):
    indexed = {row["id"]: row for row in records}
    require(len(indexed) == len(records), "Repeated record ID")
    return indexed


def load_dataset(folder):
    """Return model inputs and immutable ranking references, grouped by split."""
    folder = Path(folder)
    report = json.loads((folder / "verification-report.json").read_text(encoding="utf-8"))
    require(report["schema_version"] == 1, "Unsupported dataset schema")
    queries = index_by_id(read_verified(folder, report, "queries.jsonl"))
    authorities = index_by_id(read_verified(folder, report, "authorities.jsonl"))
    candidates = index_by_id(read_verified(folder, report, "candidate-pairs.jsonl"))
    comparisons = read_verified(folder, report, "ranking-comparisons.jsonl")
    data = {split: {"candidates": [], "comparisons": []} for split in SPLITS}
    groups = defaultdict(set)
    input_contexts = set()

    for query in queries.values():
        facts = " ".join(query["facts"].casefold().split())
        hypothesis = " ".join(query["hypothesis"].casefold().split())
        context = (facts, hypothesis)
        require(all(context) and context not in input_contexts, f"Blank or duplicate query: {query['id']}")
        input_contexts.add(context)
        if query["fact_source"]:
            groups[query["fact_source"]["family_id"]].add(query["split"])

    text_splits = defaultdict(set)
    for authority in authorities.values():
        groups[authority["source_group"]].add(authority["split"])
        text_splits[" ".join(authority["text"].casefold().split())].add(authority["split"])
    require(all(len(s) == 1 for s in groups.values()), "A source group crosses split boundaries")
    require(all(len(s) == 1 for s in text_splits.values()), "An identical authority text crosses splits")

    positions = {}
    candidate_keys = set()
    for candidate in candidates.values():
        qid, aid, split = candidate["query_id"], candidate["authority_id"], candidate["split"]
        query, authority = queries[qid], authorities[aid]
        require(split == query["split"] == authority["split"], f"Split mismatch: {candidate['id']}")
        group_key = (qid, aid)
        require(group_key not in candidate_keys, f"Repeated query/authority pair: {group_key}")
        candidate_keys.add(group_key)
        grade = candidate["applicability_grade"]
        require(grade in (0, 1, 2), "Bad applicability grade")
        require(candidate["factual_applicability"] == HEAD_LABELS["factual_applicability"][grade],
                f"Grade and factual applicability disagree: {candidate['id']}")
        labels = {
            name: UNASSESSED if candidate[name] is None else values.index(candidate[name])
            for name, values in HEAD_LABELS.items()
        }
        alignment = candidate["evidence_alignment"]
        require(bool(alignment) == (grade == 2), f"Evidence and grade disagree: {candidate['id']}")
        for evidence in alignment:
            for text, name in ((query["facts"], "facts_char_span"), (authority["text"], "authority_char_span")):
                start, end = evidence[name]
                require(0 <= start < end <= len(text), f"Invalid {name}: {candidate['id']}")
        positions[candidate["id"]] = len(data[split]["candidates"])
        data[split]["candidates"].append({
            "id": candidate["id"], "query_id": qid, "authority_id": aid, "facts": query["facts"],
            "hypothesis": query["hypothesis"], "authority_text": authority["text"],
            "labels": labels, "grade": grade, "evidence_alignment": alignment,
        })

    seen_comparisons = set()
    for row in comparisons:
        first, second = row["preferred_pair_id"], row["other_pair_id"]
        preferred, other = candidates[first], candidates[second]
        require((first, second) not in seen_comparisons, "Repeated ordered comparison")
        seen_comparisons.add((first, second))
        require(preferred["query_id"] == other["query_id"] == row["query_id"], "Comparison crosses queries")
        require(preferred["split"] == other["split"] == row["split"], "Comparison crosses splits")
        margin = preferred["applicability_grade"] - other["applicability_grade"]
        require(margin > 0 and margin == row["grade_margin"], "Incorrect comparison ordering")
        data[row["split"]]["comparisons"].append((positions[first], positions[second], margin))
    for split, split_data in data.items():
        require(bool(split_data["comparisons"]), f"No comparisons in {split}")
    return data


def token_mask(encoding, span, sequence):
    start, end = span
    return [
        sequence_id == sequence and a < b and a < end and b > start
        for sequence_id, (a, b) in zip(encoding.sequence_ids(), encoding["offset_mapping"])
    ]


def smoke_test(data, tokenizer_dir):
    """Exercise every split with real offsets, label masks and a rank-loss backward pass."""
    import torch
    import torch.nn.functional as functional
    from transformers import AutoTokenizer

    torch.manual_seed(2)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True, use_fast=True)
    require(tokenizer.is_fast, "Evidence projection requires a fast tokenizer")
    result = {}
    for split, section in data.items():
        candidates = section["candidates"]
        longest_facts, longest_authority, projected = 0, 0, 0
        for row in candidates:
            facts = tokenizer(row["facts"], row["hypothesis"], return_offsets_mapping=True)
            authority = tokenizer(row["authority_text"], return_offsets_mapping=True)
            longest_facts = max(longest_facts, len(facts["input_ids"]))
            longest_authority = max(longest_authority, len(authority["input_ids"]))
            for span in row["evidence_alignment"]:
                require(any(token_mask(facts, span["facts_char_span"], 0)), "Fact evidence has no token overlap")
                require(any(token_mask(authority, span["authority_char_span"], 0)),
                        "Authority evidence has no token overlap")
                projected += 1
        require(max(longest_facts, longest_authority) <= tokenizer.model_max_length, "A sequence exceeds the tokenizer limit")
        logits = [torch.zeros(len(candidates), len(values), requires_grad=True) for values in HEAD_LABELS.values()]
        losses = []
        for name, head_logits in zip(HEAD_LABELS, logits):
            targets = torch.tensor([r["labels"][name] for r in candidates])
            require(bool((targets != UNASSESSED).any()), f"No supervision for {split}/{name}")
            losses.append(functional.cross_entropy(head_logits, targets, ignore_index=UNASSESSED))
        preferred, other, _ = torch.tensor(section["comparisons"]).T
        scores = torch.zeros(len(candidates), requires_grad=True)
        losses.append(functional.softplus(scores[other] - scores[preferred]).mean())
        loss = torch.stack(losses).sum()
        require(bool(torch.isfinite(loss)), f"Nonfinite smoke loss in {split}")
        loss.backward()
        require(all(t.grad is not None and torch.isfinite(t.grad).all() for t in logits + [scores]),
                f"Invalid gradients in {split}")
        result[split] = {"longest_query_tokens": longest_facts, "longest_authority_tokens": longest_authority,
                         "projected_alignments": projected}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=OUT / "Release 1")
    parser.add_argument("--tokenizer", type=Path, help="Local fast tokenizer for the CPU smoke test")
    args = parser.parse_args()
    data = load_dataset(args.data)
    coverage = {
        split: {name: dict(Counter(
            "unassessed" if row["labels"][name] == UNASSESSED else values[row["labels"][name]]
            for row in section["candidates"]
        )) for name, values in HEAD_LABELS.items()}
        for split, section in data.items()
    }
    result = {"head_coverage": coverage}
    if args.tokenizer:
        result["cpu_smoke_test"] = smoke_test(data, args.tokenizer)
    report = args.data / "training-readiness.json"
    report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
