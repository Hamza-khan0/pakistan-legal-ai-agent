"""Create the judgment library, group-aware splits and evidence-linked Model 1 examples."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path, PurePosixPath
import re
import sqlite3
import tempfile

from .issues import weak_example
from .quality import Families, clean, digest, docket_key, mask, normalized, screening
from .records import LABELED, LICENSED, all_rows
from .sindh import FOLDER, HOME
from .sources import PUBLISHED, RAW, SOURCES, checksum
from .vignettes import EXAMPLES

LIBRARY = "Judgment Library"
TEXT = "Judgment Text for Training"
MODEL = "Model 1 - Facts and Research Issues"
AUDIT = "Sources and Quality Checks"
REVIEW = "Model 1 - Additional Cases for Review"
SPLITS = ("train", "validation", "test")


def split_for(family):
    value = int(digest("pak-judgment-v1/" + family)[:8], 16) % 100
    return "train" if value < 80 else "validation" if value < 90 else "test"


def write(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def valid_value(value):
    return value and str(value).casefold() not in {"n/a", "nil", "null", "-", "none", "unknown"}


def year_from_date(value):
    for fmt in ("%d-%b-%y", "%d-%m-%Y", "%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y"):
        try:
            day = datetime.strptime(value, fmt).date()
            return day.year if day <= datetime.now(timezone.utc).date() else None
        except (TypeError, ValueError):
            pass
    return None


class Outputs:
    def __init__(self, root, stack):
        self.handles = {}
        for folder, names in (
            (LIBRARY, ["judgments", "case_index_without_text"]),
            (TEXT, SPLITS),
            (MODEL, SPLITS),
            (REVIEW, ["fact_and_issue_candidates"]),
            (AUDIT, ["accepted_sources", "needs_text_review"]),
        ):
            (root / folder).mkdir()
            for name in names:
                self.handles[folder, name] = stack.enter_context((root / folder / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n"))

    def put(self, folder, name, record):
        write(self.handles[folder, name], record)


def prepare(root):
    families = Families()
    metadata = {}
    licensed = set()
    curated = {}
    case_examples = {v.file: v for v in EXAMPLES}
    counts = defaultdict(Counter)
    with ExitStack() as stack:
        out = Outputs(root, stack)
        db = sqlite3.connect(root / "working.sqlite")
        stack.callback(db.close)
        db.execute("CREATE TABLE documents (id TEXT PRIMARY KEY, body TEXT NOT NULL)")
        for row in all_rows():
            source = row["source"]
            counts["input"][source] += 1
            if counts["input"][source] == 1:
                print(f"Processing {source}", flush=True)
            text = clean(row["text"])
            reason = screening(row, text)
            row.pop("text")
            info = {k: v for k, v in row.items() if valid_value(v)}
            if reason:
                counts["excluded"][reason] += 1
                folder, file = (LIBRARY, "case_index_without_text") if row.get("metadata_only") else (AUDIT, "needs_text_review")
                out.put(folder, file, {**info, "reason": reason})
                continue
            case_id = digest(" ".join(text.casefold().split()))
            docket = docket_key(text)
            families.find(case_id)
            if docket:
                families.register(case_id, row["court"], docket)
            if valid_value(row.get("docket_as_supplied")):
                docket_line = re.sub(r"\s*\([SD]\.B\.\).*", "", row["docket_as_supplied"], flags=re.I)
                families.register(case_id, row["court"], "supplied/" + normalized(docket_line))
            for neutral in re.findall(r"\b(?:19|20)\d{2}\s*(?:LHC\s*\d+|SHC\s+[A-Z]{2,4}\s+\d+)\b", row.get("citation") or "", re.I):
                families.register(case_id, row["court"], "citation/" + normalized(neutral))
            if case_id not in metadata:
                families.add(case_id, normalized(text))
                db.execute("INSERT INTO documents VALUES (?,?)", (case_id, text))
                metadata[case_id] = {"court": row["court"], "words": len(text.split()), "sources": [],
                                     "original_case_urls": [], "source_dates": [], "citations": [], "titles": [],
                                     "heading_docket_key": docket}
            meta = metadata[case_id]
            for key, value in (("sources", source), ("original_case_urls", row.get("source_case_url")),
                               ("source_dates", row.get("decision_date_as_supplied")), ("citations", row.get("citation")),
                               ("titles", row.get("title"))):
                if valid_value(value) and value not in meta[key]:
                    meta[key].append(value)
            if source in LICENSED:
                licensed.add(case_id)
            file = PurePosixPath(row["locator"]).name
            if source == LABELED and file in case_examples:
                curated[case_id] = (case_examples[file], row["locator"], text)
            out.put(AUDIT, "accepted_sources", {**info, "judgment_id": case_id})
            counts["accepted"][source] += 1
        db.commit()
        # Select one reusable text per detected dispute for conservative training.
        best = {}
        for key in sorted(licensed):
            family = families.find(key)
            if family not in best or metadata[key]["words"] > metadata[best[family]]["words"]:
                best[family] = key
        winners = set(best.values())
        seen_examples = set()
        review_families = set()
        for key, text in db.execute("SELECT id, body FROM documents ORDER BY id"):
            meta = metadata[key]
            family = families.find(key)
            split = split_for(family)
            lineage = {"judgment_id": key, "family_id": family, "split": split}
            out.put(LIBRARY, "judgments", {**lineage, **meta, "text": text})
            counts["library_by_court"][meta["court"]] += 1
            counts["library_by_split"][split] += 1
            year = next((y for d in meta["source_dates"] if (y := year_from_date(d))), None)
            counts["library_by_supplied_decision_year"][str(year) if year else "unknown"] += 1
            if key in winners:
                out.put(TEXT, split, {**lineage, "text": mask(text)})
                counts["training_text"][split] += 1
                example = weak_example(text)
                if example:
                    input_key = digest(normalized(example["input"]["reported_facts"]))
                    if input_key not in seen_examples:
                        out.put(MODEL, split, {**lineage, **example})
                        counts["weak_examples"][split] += 1
                        counts["weak_rules"][example["rule"]] += 1
                        seen_examples.add(input_key)
            elif family not in best and family not in review_families:
                example = weak_example(text)
                if example:
                    input_key = digest(normalized(example["input"]["reported_facts"]))
                    if input_key not in seen_examples:
                        out.put(REVIEW, "fact_and_issue_candidates", {**lineage, **example})
                        counts["additional_review_candidates"][split] += 1
                        review_families.add(family)
                        seen_examples.add(input_key)
            if key in curated:
                v, locator, source_text = curated[key]
                flat = " ".join(source_text.split())
                start = flat.casefold().index(v.anchor.casefold())
                out.put(MODEL, split, {**lineage, "input": {"reported_facts": v.facts},
                        "targets": {"domains": v.domains, "issues_to_research": v.issues, "missing_information": v.missing},
                        "label_method": "assistant-authored from the case narrative", "lawyer_reviewed": False,
                        "evidence": {"source": LABELED, "locator": locator, "anchor": v.anchor,
                                     "start": start, "view": "whitespace-collapsed source occurrence"}})
                counts["adapted_examples"][split] += 1
        if len(curated) != len(EXAMPLES):
            raise ValueError(f"Only {len(curated)} of {len(EXAMPLES)} adapted examples resolved")
    (root / "working.sqlite").unlink()
    sources = {name: {"download_url": url, "sha256": checksum(RAW / name)} for name, url in SOURCES.items()}
    sources[FOLDER.name] = {"bulletin": HOME, "report_index": "https://caselaw.shc.gov.pk/caselaw/public/rpt-afr",
                            "download_results_sha256": checksum(FOLDER / "Download results.json")}
    report = {"built_at_utc": datetime.now(timezone.utc).isoformat(), "counts": counts,
              "distinct_texts": len(metadata), "detected_families": len({families.find(key) for key in metadata}),
              "texts_with_dataset_license": len(licensed), "sources": sources}
    (root / AUDIT / "collection_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PUBLISHED)
    target = parser.parse_args().output.resolve()
    if target.exists():
        raise SystemExit(f"Choose a new output directory. Already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    from .verify import verify
    with tempfile.TemporaryDirectory(dir=target.parent, prefix="Preparing judgments - ") as temp:
        staging = Path(temp) / "release"
        staging.mkdir()
        report = prepare(staging)
        verify(staging)
        files = {p.relative_to(staging).as_posix(): checksum(p) for p in sorted(staging.rglob("*")) if p.is_file()}
        (staging / AUDIT / "file_checksums.json").write_text(json.dumps(files, indent=2), encoding="utf-8")
        staging.rename(target)
    print(f"Verified {report['distinct_texts']:,} distinct judgment texts in {target}", flush=True)


if __name__ == "__main__":
    main()
