"""Verify source lineage, exact passage text, split isolation and dataset hashes."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .common import compact, file_sha256, read_jsonl, sha256
from .passages import MAX_PASSAGE_WORDS, MIN_TRAINING_WORDS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(records, key):
    entries = {}
    for row in records:
        identifier = key(row)
        require(identifier not in entries, f"Duplicate record identifier: {identifier}")
        entries[identifier] = row
    return entries


def verify(output: Path, check_manifest: bool = True) -> dict:
    if check_manifest:
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        files = manifest["files"]
        local_files = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
        require(set(files) | {"manifest.json"} == local_files, "Dataset file list differs from the manifest")
        for relative, identity in files.items():
            path = output / relative
            require(path.stat().st_size == identity["bytes"], f"Size mismatch: {relative}")
            require(file_sha256(path) == identity["sha256"], f"SHA-256 mismatch: {relative}")

    docs = unique(read_jsonl(output / "documents.jsonl"), lambda row: row["document_id"])
    inventory = unique(read_jsonl(output / "inventory.jsonl"), lambda row: (row["archive"], row["member"]))
    recorded_pdf_ids = [row["document_id"] for row in inventory.values() if row["role"] == "source_pdf"]
    require(Counter(recorded_pdf_ids) == Counter(docs.keys()), "Inventory to document coverage differs")
    for doc in docs.values():
        source = inventory[(doc["archive"], doc["pdf_member"])]
        require(source["sha256"] == doc["pdf_sha256"], "Source PDF hash link is broken")
        if doc["text_member"]:
            sidecar = inventory[(doc["archive"], doc["text_member"])]
            require(sidecar["sha256"] == doc["text_sha256"], "Source text hash link is broken")
        representative = docs[doc["training_representative_id"]]
        require(representative["split"] == doc["split"], "Exact duplicate crosses a split")

    groups = defaultdict(set)
    for doc in docs.values():
        groups[doc["split_group_id"]].add(doc["split"])
    require(all(len(splits) == 1 for splits in groups.values()), "A source group crosses splits")
    for row in read_jsonl(output / "overlap.jsonl"):
        if row["split_together"]:
            require(docs[row["left"]]["split"] == docs[row["right"]]["split"], "A flagged overlap crosses splits")

    pages = unique(read_jsonl(output / "pages.jsonl"), lambda row: (row["document_id"], row["page"]))
    physical_pages = sum(doc["page_count"] for doc in docs.values())
    require(len(pages) == physical_pages, "Physical page count differs from document counts")
    for identifier, doc in docs.items():
        require(all((identifier, p) in pages for p in range(1, doc["page_count"] + 1)),
                f"Missing or incorrectly numbered page for {identifier}")
    review = unique(read_jsonl(output / "review_pages.jsonl"), lambda row: (row["document_id"], row["page"]))
    require(set(review) == {key for key, page in pages.items() if page["quality"] == "review"},
            "The extraction review queue is incomplete")

    passage_digests = {}
    eligible = set()
    page_spans = defaultdict(list)
    for row in read_jsonl(output / "passages.jsonl"):
        document_id, identifier = row["document_id"], row["passage_id"]
        doc = docs[document_id]
        require((row["split_group_id"], row["split"]) == (doc["split_group_id"], doc["split"]),
                f"Passage assigned to the wrong split or group: {identifier}")
        page_key = (document_id, row["page"])
        page = pages[page_key]
        require(page["quality"] == "usable" and not page["navigation_candidate"],
                f"Passage uses a withheld page: {identifier}")
        start, end = row["start_char"], row["end_char"]
        require(0 <= start < end <= len(page["text"]) and page["text"][start:end] == row["text"],
                f"Passage does not reproduce its cited text: {identifier}")
        digest = sha256(compact(row["text"]).encode("utf-8"))
        require(digest == row["text_sha256"], f"Passage fingerprint differs: {identifier}")
        require(0 < row["word_count"] <= MAX_PASSAGE_WORDS and row["word_count"] == len(row["text"].split()),
                f"Word count is inconsistent: {identifier}")
        require(identifier not in passage_digests, f"Duplicate passage ID: {identifier}")
        # Full-row identity also covers OCR and provision metadata in the train export.
        passage_digests[identifier] = sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        page_spans[page_key].append((start, end))
        if doc["training_representative_id"] == document_id and row["word_count"] >= MIN_TRAINING_WORDS:
            eligible.add(digest)

    for key, page in pages.items():
        if page["quality"] != "usable" or page["navigation_candidate"]:
            continue
        limit = 0
        text = page["text"]
        for start, end in sorted(page_spans[key]):
            require(start >= limit and not text[limit:start].strip(),
                    f"Passages overlap or omit source text at {key}")
            limit = end
        require(not text[limit:].strip(), f"Passages omit the end of page {key}")

    exported = set()
    split_counts = {}
    for split in ("train", "validation", "test"):
        split_counts[split] = 0
        for row in read_jsonl(output / "training" / f"{split}.jsonl"):
            identifier = row["passage_id"]
            digest = row["text_sha256"]
            require(row["split"] == split and digest in eligible, f"Unexpected training row: {identifier}")
            require(docs[row["document_id"]]["training_representative_id"] == row["document_id"]
                    and row["word_count"] >= MIN_TRAINING_WORDS, f"Ineligible training row: {identifier}")
            row_digest = sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8"))
            require(row_digest == passage_digests[identifier], f"Training row differs from reference: {identifier}")
            require(digest not in exported, f"Identical text exported more than once: {identifier}")
            exported.add(digest)
            split_counts[split] += 1
        require(split_counts[split] > 0, f"Empty {split} split")
    require(exported == eligible, "Some eligible unique text was not exported")

    seeds = list(read_jsonl(output / "subject_seeds.jsonl"))
    require(all(row["label_status"] == "weak_index_label" and row["document_id"] in docs for row in seeds),
            "Subject seeds must retain weak-label provenance")
    illustrations = list(read_jsonl(output / "model1_illustration_review.jsonl"))
    for row in illustrations:
        page = pages[(row["document_id"], row["page"])]
        require(row["review_status"] == "draft_scenario_and_labels_needed"
                and 0 <= row["start_char"] < row["end_char"] <= len(page["text"]),
                "An illustration review record has invalid status or source span")
    return {
        "documents": len(docs), "pages": len(pages), "passages": len(passage_digests),
        "split_passages": split_counts, "exact_duplicate_training_passages": 0,
        "split_groups_crossing_splits": 0, "weak_subject_records": len(seeds),
        "illustration_candidates": len(illustrations),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.output), indent=2))


if __name__ == "__main__":
    main()
