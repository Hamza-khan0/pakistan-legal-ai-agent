"""Stream a finished release and fail on broken provenance, labels, splits or counts."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .build import AUDIT, LIBRARY, MODEL, REVIEW, SPLITS, TEXT, split_for
from .quality import digest, mask, normalized
from .records import LICENSED
from .sources import PUBLISHED, checksum


def rows(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root):
    report = json.loads((root / AUDIT / "collection_report.json").read_text(encoding="utf-8"))
    count = report["counts"]
    ids = {}
    courts = Counter()
    groups = set()
    training_inputs = set()
    provenance = set()
    has_license = set()
    input_counts = Counter()
    accepted_counts = Counter()
    exclusions = Counter()
    expected_text = Counter()
    expected_model = defaultdict(Counter)
    needed_ids = {r["judgment_id"] for path in [*(root / MODEL).glob("*.jsonl"), *(root / REVIEW).glob("*.jsonl")] for r in rows(path)}
    evidence_text = {}
    for r in rows(root / LIBRARY / "judgments.jsonl"):
        key = r["judgment_id"]
        check(key == digest(" ".join(r["text"].casefold().split())) and key not in ids, "Invalid or duplicate judgment ID")
        check(r["split"] == split_for(r["family_id"]), "Cross-split family")
        check(len(r["text"].split()) == r["words"], "Incorrect word count")
        ids[key] = r["family_id"]
        if key in needed_ids:
            evidence_text[key] = " ".join(r["text"].split())
        courts[r["court"]] += 1
    for r in rows(root / AUDIT / "accepted_sources.jsonl"):
        key = r["judgment_id"]
        check(key in ids and r["locator"], "Broken source link")
        provenance.add(key)
        input_counts[r["source"]] += 1
        accepted_counts[r["source"]] += 1
        if r["source"] in LICENSED:
            has_license.add(key)
    for path in (root / LIBRARY / "case_index_without_text.jsonl", root / AUDIT / "needs_text_review.jsonl"):
        for r in rows(path):
            input_counts[r["source"]] += 1
            exclusions[r["reason"]] += 1
    check(provenance == set(ids), "Missing source occurrence")
    check(input_counts == count["input"] and accepted_counts == count["accepted"] and exclusions == count["excluded"], "Source counts do not reconcile")
    check(courts == count["library_by_court"] and len(ids) == report["distinct_texts"], "Library counts differ")
    check(len(set(ids.values())) == report["detected_families"], "Family count differs")
    for split in SPLITS:
        for r in rows(root / TEXT / f"{split}.jsonl"):
            key, family = r["judgment_id"], r["family_id"]
            check(key in has_license and family == ids[key] and r["split"] == split_for(family) == split, "Invalid training lineage")
            check(family not in groups and mask(r["text"]) == r["text"], "Repeated training family or unmasked identifier")
            groups.add(family)
            expected_text[split] += 1
    check(groups == {ids[k] for k in has_license} and expected_text == count["training_text"], "Incomplete training export")
    for path in [*(root / MODEL).glob("*.jsonl"), *(root / REVIEW).glob("*.jsonl")]:
        for r in rows(path):
            key, family = r["judgment_id"], r["family_id"]
            check(family == ids[key] and r["split"] == split_for(family), "Invalid example lineage")
            check(set(r["input"]) == {"reported_facts"} and r["targets"]["issues_to_research"] and r["lawyer_reviewed"] is False, "Invalid supervised schema")
            if path.parent.name == MODEL:
                check(key in has_license and r["split"] == path.stem, "Supervised split or source mismatch")
            facts = r["input"]["reported_facts"]
            fact_id = digest(normalized(facts))
            check(fact_id not in training_inputs, "Repeated model input")
            training_inputs.add(fact_id)
            evidence = r["evidence"]
            flat = evidence_text[key]
            if "end" in evidence:
                check(mask(flat[evidence["start"]:evidence["end"]]) == facts, "Fact evidence mismatch")
                if "question_start" in evidence:
                    target = r["targets"]["issues_to_research"][0].rstrip("?").casefold()
                    check(flat[evidence["question_start"]:evidence["question_end"]].strip().casefold() == target, "Question evidence mismatch")
                kind = "weak_examples" if path.parent.name == MODEL else "additional_review_candidates"
            else:
                start, anchor = evidence["start"], evidence["anchor"]
                check(flat[start:start+len(anchor)].casefold() == anchor.casefold(), "Adapted source anchor mismatch")
                kind = "adapted_examples"
            expected_model[kind][r["split"]] += 1
    for kind, split_counts in expected_model.items():
        check(split_counts == count[kind], "Supervised counts differ")
    manifest = root / AUDIT / "file_checksums.json"
    if manifest.exists():
        for path, expected in json.loads(manifest.read_text(encoding="utf-8")).items():
            check(checksum(root / path) == expected, f"Checksum mismatch: {path}")
    return {"judgment_texts": len(ids), "text_training_families": len(groups), "model_inputs_including_review": len(training_inputs)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=PUBLISHED)
    print(json.dumps(verify(parser.parse_args().folder), indent=2))
