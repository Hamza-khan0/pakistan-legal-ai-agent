"""Collect newly listed Sindh High Court documents relative to the first judicial release."""
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from tools.judgment_corpus.records import pdf_fields
from tools.judgment_corpus.sindh import FOLDER, HOME, read_links

ROOT = Path(__file__).resolve().parents[2] / "data" / "Model 1 Training Data"
ONLINE = ROOT / "Online source snapshots"


def collect(refresh=False):
    ONLINE.mkdir(parents=True, exist_ok=True)
    page = ONLINE / "public bulletin.html"
    pinned = Path(__file__).with_name("sindh_supplement.json")
    if refresh or not pinned.exists():
        response = requests.get(HOME, timeout=45)
        response.raise_for_status()
        page.write_bytes(response.content)
        links = {}
        read_links(HOME, BeautifulSoup(page.read_bytes(), "html.parser"), links)
        existing = {r["file"] for r in json.loads((FOLDER / "Download results.json").read_text(encoding="utf8"))}
        new = [r for r in links.values() if r["file"] not in existing]
    else:
        new = json.loads(pinned.read_text(encoding="utf8"))

    def get(r):
        p = ONLINE / r["file"]
        try:
            if not p.exists():
                response = requests.get(r["url"], timeout=35)
                response.raise_for_status()
                p.write_bytes(response.content)
            data = p.read_bytes()
            if r.get("sha256") and sha256(data).hexdigest()!=r["sha256"]:
                raise RuntimeError(f"Source changed: {p.name}")
            if b"%PDF-" in data[:1000]:
                text = pdf_fields(data)["text"]
            elif b"<html" in data[:1000].lower() and b"microsoft word" in data[:8000].lower():
                soup = BeautifulSoup(data,"html.parser")
                for node in soup.select("head,script,style"):
                    node.decompose()
                text = soup.get_text(" ", strip=True)
            else:
                text = ""
            return {**r,"sha256":sha256(data).hexdigest(),"text":text}
        except (ValueError,OSError,requests.RequestException) as exc:
            return {**r,"text":"","error":type(exc).__name__}

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(get,new))
    dest = ONLINE / "new decisions.jsonl"
    temp = dest.with_suffix(".partial")
    temp.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf8")
    temp.replace(dest)
    print("Supplement entries",len(rows),"with text",sum(bool(r["text"].strip()) for r in rows))


if __name__ == "__main__":
    collect()
