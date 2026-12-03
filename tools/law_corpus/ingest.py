"""Inventory supplied ZIPs, verify their index and recover page-level text."""

import argparse
import csv
import io
import json
import re
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from zipfile import ZipFile

import pymupdf

from .common import compact, file_sha256, sha256, write_json, write_jsonl
from .extraction import EXTRACTION_REVISION, extract_document, run_ocr


def read_csv(payload: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline="")))


def source_url(raw: str) -> tuple[str, str, bool]:
    parts = urlsplit(raw)
    host = (parts.hostname or "").lower()
    if parts.scheme not in {"http", "https"} or not host or parts.username or parts.password:
        raise ValueError("Expected an HTTP(S) source URL without credentials")
    signed_fields = {"expires", "signature", "key-pair-id"}
    query = parse_qsl(parts.query, keep_blank_values=True)
    stable_query = [pair for pair in query if pair[0].casefold() not in signed_fields]
    if len(stable_query) != len(query):
        return urlunsplit(parts._replace(query=urlencode(stable_query))), host, True
    return raw, host, False


def publisher_kind(host: str) -> str:
    if host.endswith((".gov.pk", ".gob.pk", ".gok.pk")) or host == "pakp.gov.pk":
        return "government_host"
    if host == "wipo.int" or host.endswith(".wipo.int"):
        return "intergovernmental_mirror"
    return "other_host"


def make_document(row: dict, label: str, pdf_member: str, text_member: str | None) -> dict:
    url, host, removed = source_url(row["PDF source URL"].strip())
    pdf_hash = row["SHA-256"].strip().lower()
    if not re.fullmatch("[a-f0-9]{64}", pdf_hash):
        raise ValueError(f"Missing or invalid PDF hash: {pdf_member}")
    identity = "\n".join((pdf_hash, pdf_member))
    return {
        "document_id": "pk-law-" + sha256(identity.encode("utf-8"))[:20],
        "title": compact(row["Document title or identifier"]),
        "jurisdiction": compact(row["Jurisdiction"]),
        "subject": compact(row["Primary legal subject"]),
        "additional_subject_tags": [
            compact(tag) for tag in re.split(r"[;|]", row["Additional subject tags"]) if tag.strip()
        ],
        "indexed_document_type": compact(row["Document type"]),
        "subject_classification_basis": compact(row["Classification basis"]),
        "source_url": url,
        "source_host": host,
        "source_publisher_hint": publisher_kind(host),
        "source_url_signed_parameters_removed": removed,
        "archive": label,
        "pdf_member": pdf_member,
        "text_member": text_member,
        "pdf_sha256": pdf_hash,
        "original_collection_archive": row["Original archive"],
        "original_collection_member": row["Original PDF path"],
    }


def inventory_archives(archive_paths: list[Path]) -> tuple[list[dict], list[dict], list[dict]]:
    archive_records = [
        {"archive": path.name, "bytes": path.stat().st_size, "sha256": file_sha256(path)}
        for path in archive_paths
    ]
    if len({path.name for path in archive_paths}) != len(archive_paths):
        raise ValueError("Input archives must have distinct filenames")

    with ExitStack() as stack:
        files = {path.name: stack.enter_context(ZipFile(path)) for path in archive_paths}
        assets = {}
        metadata = {}
        inventory = []
        for name, archive in sorted(files.items()):
            seen = set()
            for member in archive.infolist():
                if member.is_dir():
                    continue
                if member.filename in seen:
                    raise ValueError(f"Repeated ZIP member path in {name}: {member.filename}")
                seen.add(member.filename)
                parts = PurePosixPath(member.filename).parts
                if PurePosixPath(member.filename).is_absolute() or ".." in parts or "\\" in member.filename:
                    raise ValueError(f"Unsafe ZIP member path: {member.filename}")
                relative = "/".join(parts[1:])
                is_pdf = relative.startswith("PDFs/") and relative.lower().endswith(".pdf")
                is_text = relative.startswith("Text/") and relative.lower().endswith(".txt")
                record = {
                    "archive": name, "member": member.filename, "bytes": member.file_size,
                    "zip_crc32": f"{member.CRC:08x}",
                    "role": "source_pdf" if is_pdf else "supplied_text" if is_text else "collection_metadata",
                }
                if not is_pdf:
                    record["sha256"] = sha256(archive.read(member))
                if is_pdf or is_text:
                    if relative in assets:
                        raise ValueError(f"Ambiguous asset path across archives: {relative}")
                    assets[relative] = record
                if relative in {"Document_Index.csv", "Source_Path_Map.csv"}:
                    if relative in metadata:
                        raise ValueError(f"Multiple metadata files named {relative}")
                    metadata[relative] = archive.read(member)
                inventory.append(record)

        index = read_csv(metadata["Document_Index.csv"])
        crosswalk = read_csv(metadata["Source_Path_Map.csv"])
        crosswalk_by_path = {row["New PDF path"]: row for row in crosswalk}
        index_paths = {row["PDF path"] for row in index}
        pdf_paths = {path for path, record in assets.items() if record["role"] == "source_pdf"}
        if (
            len(index_paths) != len(index) or len(crosswalk_by_path) != len(crosswalk)
            or index_paths != pdf_paths or set(crosswalk_by_path) != pdf_paths
        ):
            raise ValueError("PDF paths in the archives, document index and source crosswalk differ")

        documents = []
        matched_sidecars = set()
        for row in index:
            pdf_path = row["PDF path"]
            indexed = crosswalk_by_path[pdf_path]
            if any(
                row[index_col] != indexed[crosswalk_col]
                for index_col, crosswalk_col in (
                    ("SHA-256", "SHA-256"), ("PDF source URL", "Source URL"),
                    ("Original PDF path", "Original PDF path"), ("Original archive", "Original archive"),
                )
            ):
                raise ValueError(f"Document index and source crosswalk disagree for {pdf_path}")
            source = assets[pdf_path]
            text_path = row["Text path"]
            supplied = assets[text_path] if text_path else None
            if supplied and (
                supplied["role"] != "supplied_text" or supplied["archive"] != source["archive"]
                or text_path in matched_sidecars
            ):
                raise ValueError(f"Ambiguous PDF-to-text pairing for {pdf_path}")
            if supplied:
                matched_sidecars.add(text_path)
            document = make_document(row, source["archive"], source["member"], supplied["member"] if supplied else None)
            document["text_sha256"] = supplied["sha256"] if supplied else None
            document["pdf_bytes"] = source["bytes"]
            parts = PurePosixPath(pdf_path).parts
            if parts[1:3] != (document["jurisdiction"], document["subject"]):
                raise ValueError(f"Index jurisdiction/subject disagree with the source path: {pdf_path}")
            source["sha256"] = document["pdf_sha256"]
            source["document_id"] = document["document_id"]
            if supplied:
                supplied["document_id"] = document["document_id"]
            documents.append(document)

        all_sidecars = {path for path, record in assets.items() if record["role"] == "supplied_text"}
        if matched_sidecars != all_sidecars:
            raise ValueError(f"Unpaired text sidecars: {sorted(all_sidecars - matched_sidecars)}")
    return sorted(documents, key=lambda row: row["document_id"]), inventory, archive_records


def ocr_profile(directory: Path | None) -> tuple[dict, dict]:
    if directory is None:
        return {"tesseract": None, "tessdata_dir": None}, {"enabled": False}
    executable = shutil.which("tesseract")
    if not executable:
        raise ValueError("Tesseract is required when --tessdata-dir is supplied")
    weights = {language: file_sha256(directory / f"{language}.traineddata") for language in ("eng", "urd")}
    version = subprocess.check_output([executable, "--version"], text=True).splitlines()[0].strip()
    config = {"tesseract": executable, "tessdata_dir": str(directory.resolve())}
    # Check the output format and model loading before processing the archive.
    sample = pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.IRect(0, 0, 120, 120), False)
    sample.clear_with(255)
    run_ocr(sample.tobytes("png"), 160, config, "urd+eng")
    return config, {"enabled": True, "version": version, "weights_sha256": weights}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument("--work", type=Path, required=True, help="Local extraction and checkpoint directory")
    parser.add_argument("--tessdata-dir", type=Path, help="Directory containing eng and urd traineddata")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")

    config, ocr = ocr_profile(args.tessdata_dir)
    print("Reading archives and reconciling both indexes...", flush=True)
    sources, inventory, archives = inventory_archives(args.archives)
    profile = {
        "extractor_revision": EXTRACTION_REVISION,
        "pymupdf": pymupdf.VersionBind,
        "ocr": ocr,
        "archives": archives,
    }
    profile_id = sha256(json.dumps(profile, sort_keys=True).encode("utf-8"))[:20]
    cache_folder = Path("Saved PDF Text") / f"Extraction Run {profile_id}"
    cache = args.work / cache_folder
    cache.mkdir(parents=True, exist_ok=True)
    archive_paths = {path.name: str(path.resolve()) for path in args.archives}
    jobs = []
    cache_counts = Counter()
    for source in sources:
        source["cache_file"] = (cache_folder / f"{source['document_id']}.jsonl").as_posix()
        cache_path = args.work / source["cache_file"]
        if cache_path.exists():
            cache_counts["cached"] += 1
            continue
        jobs.append({
            **source, "archive_path": archive_paths[source["archive"]],
            "cache_path": str(cache_path), "ocr_config": config,
        })
    jobs.sort(key=lambda job: (-job["pdf_bytes"], job["document_id"]))
    print(f"{len(sources)} PDFs, {cache_counts['cached']} complete checkpoints, {len(jobs)} to process", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as workers:
        futures = [workers.submit(extract_document, job) for job in jobs]
        for count, future in enumerate(as_completed(futures), 1):
            future.result()
            if count % 25 == 0 or count == len(jobs):
                print(f"New extraction complete for {count}/{len(jobs)} PDFs", flush=True)
    write_jsonl(args.work / "sources.jsonl", sources)
    write_jsonl(args.work / "inventory.jsonl", inventory)
    write_json(args.work / "intake.json", {**profile, "profile_id": profile_id})
    print(f"Inventory and page checkpoints ready in {args.work}", flush=True)


if __name__ == "__main__":
    main()
