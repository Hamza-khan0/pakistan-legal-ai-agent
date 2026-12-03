"""Pinned public snapshots. Only data files are read from downloaded archives."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import sleep

import requests

ROOT = Path(__file__).resolve().parents[2] / "data" / "Pakistani Court Judgments"
RAW = ROOT / "Original Downloads"
PUBLISHED = ROOT / "Cleaned Judgments - Version 1"


def github(repo, commit):
    return f"https://codeload.github.com/{repo}/zip/{commit}"


def kaggle(dataset):
    return f"https://www.kaggle.com/api/v1/datasets/download/{dataset}?datasetVersionNumber=1"


SOURCES = {
    "Lahore High Court - judgment texts.jsonl": "https://raw.githubusercontent.com/Hamza-AI-07/Lahore-High-Court-Judgements-Search-Engine/c4b589926ef342019e7e5f14a2353bda2c651420/data/index/corpus.jsonl",
    "Lahore High Court - decisions.zip": github("xstreaminnovation/lhc_judgements_data", "1535480c79f1e2a03afb386b87973d9efef1da5e"),
    "Peshawar High Court and district courts - research texts.zip": github("hafeezahmadyt/legal-grammar-corpus-explorer", "08a7c24859c90b5fcf352fe8dca6d25f73cd81a0"),
    "Supreme Court - labeled text.zip": kaggle("muhammadahmad246/labeled-legal-cases-for-supreme-court-of-pakistan"),
    "Supreme Court - judges collection.zip": kaggle("ammarshafiq/supreme-court-of-pakistan-judgments-dataset"),
    "Supreme Court - scraped PDFs.zip": github("sarim-01/Selenium-Web-Scraper", "fe706e3cd264f151d12c0e01e7b5f14bd4e032a3"),
    "Supreme Court - case links.parquet": "https://huggingface.co/datasets/mahwizzzz/Pak-Law/resolve/6deea90297e08500e523c4a772ec51eb13e58bfc/data/train-00000-of-00001.parquet",
    "Supreme Court - case subjects.csv": "https://raw.githubusercontent.com/hase3b/SCPRAG/93ca4c6da18a161b8b48c5c67bcb0165871c8329/Corpus/CSV/SCP_Judgements_with_Metadata.csv",
    "Federal Constitutional Court - decisions.zip": github("mariya-haque/fccp-judgments-rag", "bfcddf96d4bf6688853528de38d88e83c8ec837a"),
    "Federal Service Tribunal - index.csv": "https://raw.githubusercontent.com/hamdan-ishfaq/FYP_LEGAL_CASE/25db011dd96a0ea606821e514f82db6570e9d07b/dataset/fst_cases.csv",
}


def checksum(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(item):
    name, url = item
    path = RAW / name
    if path.exists():
        return
    partial = path.with_suffix(path.suffix + ".partial")
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=(20, 100)) as response:
                response.raise_for_status()
                with partial.open("wb") as writer:
                    for chunk in response.iter_content(1024 * 1024):
                        writer.write(chunk)
            if path.suffix == ".zip":
                from zipfile import ZipFile
                with ZipFile(partial) as archive:
                    if not archive.namelist():
                        raise ValueError("Empty ZIP file")
            partial.replace(path)
            print(f"Downloaded {name} ({path.stat().st_size:,} bytes)", flush=True)
            return
        except (OSError, ValueError, requests.RequestException):
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, SOURCES.items()))


if __name__ == "__main__":
    main()
