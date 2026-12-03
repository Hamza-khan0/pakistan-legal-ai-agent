"""Yield one source occurrence at a time, with its unambiguous archive locator."""
import csv
import gzip
import json
import io
import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import PurePosixPath
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

import pymupdf
import pyarrow.parquet as pq
from bs4 import BeautifulSoup

from .sindh import FOLDER
from .sources import RAW, SOURCES

SUPREME = "Supreme Court of Pakistan"
LAHORE = "Lahore High Court"
SINDH = "Sindh High Court"
FCC = "Federal Constitutional Court of Pakistan"
LABELED = "Supreme Court - labeled text.zip"
JUDGES = "Supreme Court - judges collection.zip"
LICENSED = {LABELED, JUDGES, "Lahore High Court - judgment texts.jsonl", "Supreme Court - scraped PDFs.zip"}
csv.field_size_limit(32_000_000)


def pdf_fields(data):
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            pages = [page.get_text() for page in doc]
        return {"text": "\n\n".join(pages), "pdf_sha256": sha256(data).hexdigest(), "pages": len(pages),
                "sparse_pages": [i for i, p in enumerate(pages, 1) if len(p.split()) < 8]}
    except (RuntimeError, ValueError, OSError) as exc:
        return {"text": "", "extraction_error": type(exc).__name__}


def archive_rows(path):
    with ZipFile(path) as archive:
        metadata = {}
        if path.name.startswith("Supreme Court - scraped"):
            meta_file = next(n for n in archive.namelist() if n.endswith("/data/SupremeCourt_Judgments.json"))
            for record in json.loads(archive.read(meta_file))["Judgments"]:
                metadata[PurePosixPath(record["Download"]).name] = record
        for name in sorted(archive.namelist()):
            if name.endswith("/"):
                continue
            member = PurePosixPath(name)
            info = {"locator": name, "court": SUPREME}
            if path.name == LABELED and member.suffix.lower() == ".txt":
                yield {**info, "collection_category": member.parent.name,
                       "text": archive.read(name).decode("utf-8-sig", errors="replace")}
                continue
            if path.name.startswith("Peshawar"):
                if "/corpus_texts/" in name and name.endswith(".txt"):
                    category = member.parent.name
                    yield {**info, "court": "Peshawar High Court" if category.startswith("Peshawar") else "Unverified district court",
                           "collection_category": category,
                           "text": archive.read(name).decode("utf-8-sig", errors="replace")}
                continue
            if member.suffix.lower() != ".pdf":
                continue
            if path.name.startswith("Supreme Court - scraped") and "/judgementpdfs/" not in name:
                continue
            if member.name in metadata:
                m = metadata[member.name]
                info.update(title=m["CaseTitle"], docket_as_supplied=m["CaseNo"], collection_category=m["CaseSubject"],
                            decision_date_as_supplied=m["JudgmentDate"])
            if path.name.startswith("Federal Constitutional"):
                info["court"] = FCC
            elif path.name.startswith("Lahore"):
                info.update(court=LAHORE, citation=member.stem)
            yield {**info, **pdf_fields(archive.read(name))}


def source_rows(name):
    path = RAW / name
    if path.suffix == ".zip":
        yield from archive_rows(path)
    elif path.suffix == ".parquet":
        for i, row in enumerate(pq.read_table(path).to_pylist(), 1):
            info = row["case_details"]
            yield {"court": SUPREME, "locator": f"row {i}: {info['id']}", "text": row["text"],
                   "source_case_url": info.get("url") or None}
    elif path.suffix == ".jsonl":
        with path.open(encoding="utf-8-sig") as source:
            for line in source:
                row = json.loads(line)
                yield {"court": LAHORE, "locator": row["path"], "citation": row["id"], "text": row["text"]}
    elif path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as source:
            for i, row in enumerate(csv.DictReader(source), 1):
                if name.startswith("Federal Service Tribunal"):
                    yield {"court": "Federal Service Tribunal", "locator": f"row id {row['id']}",
                           "title": row["case_name_full"], "citation": row["citation"],
                           "source_case_url": row["source_url"], "decision_date_as_supplied": row["decision_date"],
                           "docket_as_supplied": row["appeal_number"], "text": row["full_text"],
                           "metadata_only": not bool(row["full_text"].strip())}
                else:
                    yield {"court": SUPREME, "locator": f"row {i}: {row['title']}", "text": row["content"],
                           "title": row["Case Title"], "collection_category": row["Case Subject"],
                           "decision_date_as_supplied": row["Judgment Date"], "docket_as_supplied": row["Case No"]}
    else:
        raise ValueError(name)


def sindh_rows():
    results = json.loads((FOLDER / "Download results.json").read_text(encoding="utf-8"))
    for row in results:
        info = {"source": FOLDER.name, "locator": row["file"], "source_case_url": row["url"],
                "court": SINDH, "title": row["title"], "citation": row["citation"],
                "docket_as_supplied": row.get("docket"), "collection_category": row.get("category"),
                "decision_date_as_supplied": row.get("order_date")}
        if row["status"] == "saved":
            path = FOLDER / row["file"]
            data = path.read_bytes()
            if path.suffix == ".htm":
                soup = BeautifulSoup(data, "html.parser")
                for tag in soup.select("style, script, head"):
                    tag.decompose()
                fields = {"text": soup.get_text(" ", strip=True), "html_sha256": sha256(data).hexdigest()}
            elif path.suffix == ".docx":
                try:
                    with ZipFile(io.BytesIO(data)) as archive:
                        xml = ET.fromstring(archive.read("word/document.xml"))
                    fields = {"text": "\n".join("".join(p.itertext()) for p in xml.findall(".//{*}p")),
                              "docx_sha256": sha256(data).hexdigest()}
                except (BadZipFile, KeyError, ET.ParseError) as exc:
                    fields = {"text": "", "extraction_error": type(exc).__name__}
            else:
                fields = pdf_fields(data)
            yield {**info, **fields}
        else:
            yield {**info, "text": "", "extraction_error": row["status"]}


def cached_rows(name):
    from .sources import ROOT, checksum
    path = RAW / name if name in SOURCES else FOLDER / "Download results.json"
    folder = ROOT / "Saved Text From Downloads"
    folder.mkdir(exist_ok=True)
    key = checksum(path)
    revision = "v2" if name.startswith("Peshawar") else "v1"
    cache = folder / f"{name} - {key[:12]} - {revision}.jsonl.gz"
    if not cache.exists():
        temp = cache.with_suffix(f".{uuid4().hex}.partial")
        rows = source_rows(name) if name in SOURCES else sindh_rows()
        with gzip.open(temp, "wt", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps({"source": name, **row}, ensure_ascii=False) + "\n")
        temp.replace(cache)
    with gzip.open(cache, "rt", encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def all_rows():
    for name in [*SOURCES, FOLDER.name]:
        yield from cached_rows(name)
