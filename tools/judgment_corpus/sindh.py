"""Collect the distinct linked decisions from the Sindh High Court's public bulletin."""
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from time import sleep
from threading import local
from urllib.parse import parse_qs, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from .sources import RAW

HOME = "https://caselaw.shc.gov.pk/caselaw/public/home"
FOLDER = RAW / "Sindh High Court - official decisions"
WORKER = local()


def fetch_pdf(record):
    target = FOLDER / record["file"]
    for existing in [target, target.with_suffix(".htm"), target.with_suffix(".docx")]:
        if existing.exists():
            return {**record, "file": existing.name, "status": "saved"}
    if not hasattr(WORKER, "session"):
        WORKER.session = requests.Session()
    for attempt in range(3):
        try:
            response = WORKER.session.get(record["url"], timeout=(12, 40))
            response.raise_for_status()
            data = response.content
            if data.startswith(b"PK\x03\x04"):
                target = target.with_suffix(".docx")
            elif b"microsoft word" in data[:8000].lower() and b"<html" in data[:1000].lower():
                target = target.with_suffix(".htm")
            elif b"%PDF-" not in data[:1000]:
                return {**record, "status": "missing file" if b"file not found" in data[:150].lower() else "unrecognized document format"}
            partial = target.with_suffix(".partial")
            partial.write_bytes(response.content)
            partial.replace(target)
            return {**record, "file": target.name, "status": "saved"}
        except requests.RequestException as exc:
            if attempt == 2:
                return {**record, "status": type(exc).__name__}
            sleep(2 ** attempt)


def page(url, snapshot):
    if not snapshot.exists():
        response = requests.get(url, timeout=90)
        response.raise_for_status()
        snapshot.write_bytes(response.content)
    return BeautifulSoup(snapshot.read_bytes(), "html.parser")


def read_links(url, soup, records):
    base = urljoin(url, soup.base["href"])
    for link in soup.select('a[href*="download-file.php?doc="]'):
        url = urljoin(base, link["href"])
        params = parse_qs(urlparse(url).query)
        doc = params["doc"][0]
        if doc not in records:
            records[doc] = {"url": url, "file": sha256(doc.encode()).hexdigest()[:24] + ".pdf",
                            "title": " ".join(link.stripped_strings), "citation": params.get("citation", [None])[0]}
        tr = link.find_parent("tr")
        cells = [c.get_text(" ", strip=True) for c in tr.select(":scope > td")] if tr else []
        if len(cells) == 12:
            records[doc].update(docket=cells[2], category=cells[3], title=cells[5], order_date=cells[6])


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    records = {}
    read_links(HOME, page(HOME, FOLDER / "Public bulletin.html"), records)
    roster_url = urljoin(HOME, "rpt-afr")
    roster = page(roster_url, FOLDER / "Reportable decisions index.html")
    base = urljoin(roster_url, roster.base["href"])
    reports = {a["href"] for a in roster.select('a[href*="/AFR/AFR"]')}
    if not reports:
        raise ValueError("Court roster has no reportable decisions links")
    for href in sorted(reports):
        url = urljoin(base, href)
        name = href.split("/")[-3]
        read_links(url, page(url, FOLDER / f"Reportable decisions - judge {name}.html"), records)
    if not records:
        raise ValueError("Public bulletin has no document links")
    print(f"Found {len(records)} distinct documents across bulletin and {len(reports)} reports", flush=True)
    (FOLDER / "Discovered documents.json").write_text(json.dumps(list(records.values()), ensure_ascii=False), encoding="utf-8")
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(fetch_pdf, records.values()))
    manifest = FOLDER / "Download results.json"
    partial = manifest.with_suffix(".partial")
    partial.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    partial.replace(manifest)
    print(f"Saved {sum(r['status'] == 'saved' for r in results)} of {len(results)} distinct bulletin links")


if __name__ == "__main__":
    main()
