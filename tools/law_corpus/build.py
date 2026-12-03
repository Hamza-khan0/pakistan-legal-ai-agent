"""Build a versioned reference corpus and deduplicated legal-text training splits."""

import argparse
import json
import shutil
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from .common import file_sha256, read_jsonl, write_json, write_jsonl
from .deduplication import assign_splits, detect_overlaps, profile_pages
from .passages import MIN_TRAINING_WORDS, document_passages, mark_navigation
from .verify import verify


BUILD_REVISION = 1


def load_pages(work: Path, source: dict) -> tuple[dict, list[dict]]:
    records = read_jsonl(work / source["cache_file"])
    header = next(records)
    pages = list(records)
    if len(pages) != header["page_count"]:
        raise ValueError(f"Incomplete extraction checkpoint for {source['document_id']}")
    mark_navigation(pages)
    return header, pages


def profile_corpus(work: Path, sources: list[dict]):
    signatures = {}
    shared_pages = defaultdict(list)
    for source in sources:
        header, pages = load_pages(work, source)
        profile, signature, page_digests = profile_pages(pages)
        source.update(header)
        source.update(profile)
        source["authority_status"] = "unverified"
        document_id = source["document_id"]
        signatures[document_id] = signature
        for digest in page_digests:
            shared_pages[digest].append(document_id)
    return signatures, shared_pages


def weak_subject_seeds(sources: list[dict]):
    for source in sources:
        basis = source["subject_classification_basis"]
        if (
            basis in {"Title", "Opening text or source"}
            and source["indexed_document_type"] not in {"Gazette issue or extract", "Law code volume or index"}
            and source["usable_words"] > 0
            and source["document_id"] == source["training_representative_id"]
        ):
            yield {
                "document_id": source["document_id"], "label_status": "weak_index_label",
                "primary_subject": source["subject"], "additional_subject_tags": source["additional_subject_tags"],
                "classification_basis": basis, "source_index": "Document_Index.csv",
                "split_group_id": source["split_group_id"], "split": source["split"],
            }


def jurisdiction_profile(sources: list[dict]) -> dict:
    counts = defaultdict(Counter)
    for source in sources:
        region = counts[source["jurisdiction"]]
        region["pdfs"] += 1
        region["physical_pages"] += source["page_count"]
        region["usable_pages"] += source["quality_counts"].get("usable", 0)
        region["pages_in_review"] += source["quality_counts"].get("review", 0)
    return {region: dict(total) for region, total in sorted(counts.items())}


def write_record(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def export_text(work: Path, staging: Path, sources: list[dict]) -> dict:
    training = staging / "training"
    training.mkdir()
    annotations = []
    page_counts, methods, review_reasons, scripts = (Counter() for _ in range(4))
    export_counts = Counter()
    splits = {split: Counter() for split in ("train", "validation", "test")}
    split_documents = defaultdict(set)
    seen_training_text = set()
    with ExitStack() as stack:
        def output(file):
            return stack.enter_context(file.open("w", encoding="utf-8", newline="\n"))

        page_file = output(staging / "pages.jsonl")
        passage_file = output(staging / "passages.jsonl")
        review_file = output(staging / "review_pages.jsonl")
        split_files = {split: output(training / f"{split}.jsonl") for split in splits}
        ordered = sorted(sources, key=lambda row: (
            row["source_publisher_hint"] != "government_host",
            row["document_id"],
        ))
        for source in ordered:
            _, pages = load_pages(work, source)
            document_id = source["document_id"]
            for page in pages:
                write_record(page_file, {"document_id": document_id, **page})
                quality = page["quality"]
                page_counts[quality] += 1
                methods[page["extraction"]] += 1
                if page["ocr_languages"]:
                    page_counts["ocr_attempted"] += 1
                if quality == "usable":
                    scripts[page["script"]] += 1
                    if page["extraction"] == "tesseract_ocr":
                        page_counts["usable_ocr"] += 1
                    if page["navigation_candidate"]:
                        page_counts["usable_navigation"] += 1
                if "removed_running_counters" in page:
                    page_counts["running_counter_removed"] += 1
                if quality == "review":
                    review_reasons.update(page["reasons"])
                    write_record(review_file, {
                        "document_id": document_id, "page": page["page"], "title": source["title"],
                        "jurisdiction": source["jurisdiction"], "source_url": source["source_url"],
                        "reasons": page["reasons"], "ocr_confidence": page["ocr_confidence"],
                    })

            for passage in document_passages(source, pages, annotations):
                write_record(passage_file, passage)
                export_counts["reference_passages"] += 1
                export_counts["provision_hints"] += passage["provision_hint"] is not None
                if source["training_representative_id"] != document_id:
                    export_counts["passages_in_exact_duplicate_sources"] += 1
                    continue
                if passage["word_count"] < MIN_TRAINING_WORDS:
                    export_counts["short_reference_only_passages"] += 1
                    continue
                digest = passage["text_sha256"]
                if digest in seen_training_text:
                    export_counts["duplicate_passages_excluded"] += 1
                    continue
                seen_training_text.add(digest)
                split = source["split"]
                write_record(split_files[split], passage)
                split_documents[split].add(document_id)
                splits[split]["passages"] += 1
                splits[split]["whitespace_words"] += passage["word_count"]

    write_jsonl(staging / "model1_illustration_review.jsonl", annotations)
    return {
        "page_counts": dict(page_counts), "extraction_methods": dict(methods),
        "usable_page_scripts": dict(scripts), "page_review_reasons": dict(review_reasons),
        "passage_counts": dict(export_counts),
        "splits": {
            split: {**counts, "represented_documents": len(split_documents[split])}
            for split, counts in splits.items()
        },
    }


def dataset_card(audit: dict) -> str:
    assets = audit["asset_counts"]
    pages = audit["page_counts"]
    counts = audit["passage_counts"]
    checks = audit["validation"]
    rows = [
        "# Pakistan laws corpus v1",
        "",
        "This build turns the supplied federal and provincial/territorial ZIPs into a page-linked legal reference corpus and a deduplicated legal-text dataset. The inputs include statutes, amendments, rules, regulations, gazettes, code volumes and related material. Source URLs and publication labels are recorded as supplied. Current legal validity and redistribution rights are unverified.",
        "",
        "## Intake and cleaning",
        "",
        f"- Reconciled {assets.get('source_pdf', 0):,} PDFs and {assets.get('supplied_text', 0):,} text exports across the document index and the source-path crosswalk. Checked every PDF against its indexed SHA-256. Listed the remaining {assets.get('collection_metadata', 0):,} collection and metadata files in the inventory.",
        f"- Kept all {checks['pages']:,} physical pages in the page records. Marked {pages.get('usable', 0):,} as usable, {pages.get('likely_blank', 0):,} as likely blank, and {pages.get('review', 0):,} for extraction review.",
        f"- Attempted OCR on {pages.get('ocr_attempted', 0):,} pages with missing, sparse or suspect text. Accepted {pages.get('usable_ocr', 0):,} OCR pages after text-signal and mean-confidence checks.",
        f"- Applied Unicode NFC and safe whitespace cleanup. Removed a repeated page counter only where an edge number followed a consistent document-wide sequence, affecting {pages.get('running_counter_removed', 0):,} pages. Original files were retained intact.",
        f"- Kept text from {pages.get('usable_navigation', 0):,} usable navigation pages in the page records and withheld it from passage export. Kept detected headings, substantive punctuation, provisos, explanations, footnotes and any table spacing present in the selected extraction.",
        f"- Recorded {audit['sources_without_usable_body']:,} source documents with no usable body text after extraction and navigation filtering.",
        f"- Exported {counts['reference_passages']:,} reference passages of up to 260 whitespace-delimited words. {counts.get('provision_hints', 0):,} have a machine-detected heading hint. The hint is optional and physical PDF page numbers are the reference.",
        "",
        "## Overlap and splits",
        "",
        f"- Retained all source records. Detected {audit['duplicate_source_records']:,} extra copies with matching PDF bytes or complete normalized text, with one representative per exact-match group for training.",
        f"- Grouped candidate related copies and editions using normalized titles, source URLs, identical substantial pages and estimated whole-document similarity. Kept distinct editions and scopes as separate references.",
        f"- Excluded {counts.get('short_reference_only_passages', 0):,} passages under 12 words and {counts.get('duplicate_passages_excluded', 0):,} additional exact passage repeats from the training files. Training contains one copy of each normalized passage.",
        "",
        "| Split | Passages | Whitespace words | Source documents represented |",
        "|---|---:|---:|---:|",
    ]
    rows.extend(
        f"| {name} | {split.get('passages', 0):,} | {split.get('whitespace_words', 0):,} | {split['represented_documents']:,} |"
        for name, split in audit["splits"].items()
    )
    rows.extend([
        "",
        "The group-based split targets 80/10/10 by usable source-text word count. Full source groups stay together, which can shift actual proportions. Exact passage isolation was verified. Independently published versions, translated copies, and partial overlaps can escape the similarity heuristic.",
        "",
        "## Source and label coverage",
        "",
        "| Archive jurisdiction | PDFs | Physical pages | Usable pages | Pages in review |",
        "|---|---:|---:|---:|---:|",
    ])
    rows.extend(
        f"| {region} | {region_counts['pdfs']:,} | {region_counts['physical_pages']:,} | "
        f"{region_counts['usable_pages']:,} | {region_counts['pages_in_review']:,} |"
        for region, region_counts in audit["jurisdiction_profile"].items()
    )
    rows.extend([
        "",
        f"Published {checks['weak_subject_records']:,} inherited subject-tag records for review. Those are document-level weak labels. Also located {checks['illustration_candidates']:,} statutory illustration passages as starting points for case annotation. They still need neutral fact-only summaries, clearly marked facts and goals, and reviewed issue, remedy and missing-fact labels. The number of approved supervised Model 1 examples in this build is **zero**.",
        "",
        "## Files",
        "",
        "- [Manifest](manifest.json) fingerprints both input archives and every output file.",
        "- [Inventory](inventory.jsonl), [documents](documents.jsonl), [pages](pages.jsonl) and [passages](passages.jsonl) preserve source lineage.",
        "- [Overlap findings](overlap.jsonl) and [extraction review](review_pages.jsonl) list the records behind audit counts.",
        "- [Subject seeds](subject_seeds.jsonl) and [illustration review queue](model1_illustration_review.jsonl) are available for annotation.",
        "- [Training](training/train.jsonl), [validation](training/validation.jsonl) and [test](training/test.jsonl) contain the text to load.",
        "- [Machine-readable audit](audit.json) includes exact counts, extraction methods, split and verification results.",
        "",
        "Use the `text` field for domain adaptation or corpus experiments. Choose token limits with the eventual tokenizer. Scans, complex tables and multilingual pages warrant visual comparison against the PDFs before legal reliance.",
    ])
    return "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="A new directory for this corpus version")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    sources = list(read_jsonl(args.work / "sources.jsonl"))
    intake = json.loads((args.work / "intake.json").read_text(encoding="utf-8"))
    inventory = list(read_jsonl(args.work / "inventory.jsonl"))
    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Profiling extracted pages for {len(sources)} PDFs...", flush=True)
    signatures, shared_pages = profile_corpus(args.work, sources)
    print("Finding exact, partial, title and near-text overlaps...", flush=True)
    groups, representations, relations = detect_overlaps(sources, signatures, shared_pages)
    assign_splits(sources, groups, representations)
    with TemporaryDirectory(dir=args.output.parent, prefix=".corpus-build-") as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        write_jsonl(staging / "documents.jsonl", (
            {key: value for key, value in source.items() if key != "cache_file"} for source in sources
        ))
        shutil.copyfile(args.work / "inventory.jsonl", staging / "inventory.jsonl")
        write_jsonl(staging / "overlap.jsonl", relations)
        write_jsonl(staging / "subject_seeds.jsonl", weak_subject_seeds(sources))
        print("Exporting page, passage, review and grouped training records...", flush=True)
        audit = export_text(args.work, staging, sources)
        audit.update({
            "asset_counts": dict(Counter(entry["role"] for entry in inventory)),
            "jurisdiction_profile": jurisdiction_profile(sources),
            "index_document_types": dict(Counter(source["indexed_document_type"] for source in sources)),
            "publisher_hints": dict(Counter(source["source_publisher_hint"] for source in sources)),
            "sidecar_alignment": dict(Counter(source["sidecar_alignment"] for source in sources)),
            "sources_without_usable_body": sum(source["usable_words"] == 0 for source in sources),
            "duplicate_source_records": sum(source["training_representative_id"] != source["document_id"] for source in sources),
            "overlap_relations": dict(Counter(relation["method"] for relation in relations)),
            "split_groups": len({source["split_group_id"] for source in sources}),
            "approved_model1_examples": 0,
        })
        print("Checking coverage, provenance and split membership...", flush=True)
        audit["validation"] = verify(staging, check_manifest=False)
        write_json(staging / "audit.json", audit)
        (staging / "DATA_CARD.md").write_text(dataset_card(audit), encoding="utf-8", newline="\n")
        files = {
            path.relative_to(staging).as_posix(): {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
            for path in sorted(staging.rglob("*")) if path.is_file()
        }
        write_json(staging / "manifest.json", {"build_revision": BUILD_REVISION, "intake": intake, "files": files})
        staging.rename(args.output)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
