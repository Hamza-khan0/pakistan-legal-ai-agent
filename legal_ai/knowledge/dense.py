"""Offline cosine search over a versioned canonical index. Downloads require --fetch."""
import argparse
import hashlib
import os
import tempfile
import urllib.request
from itertools import zip_longest

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from legal_ai import config
from .store import Knowledge, FIELDS, JOIN

MODEL = "minishlab/potion-base-8M"
REVISION = "bf8b056651a2c21b8d2565580b8569da283cab23"
HASHES = {
    "model.safetensors": "f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2",
    "tokenizer.json": "e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50",
}
KINDS = ("section", "article", "rule", "page", "judgment")


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Encoder:
    def __init__(self, directory, fetch=False):
        for name, expected in HASHES.items():
            path = directory / name
            if fetch and not path.exists():
                directory.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=directory) as temp:
                    staged = os.path.join(temp, name)
                    urllib.request.urlretrieve(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}", staged)
                    with open(staged, "rb") as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                            raise ValueError(f"Bad download for {name}")
                    os.replace(staged, path)
            if checksum(path) != expected:
                raise ValueError(f"Embedding file checksum mismatch for {name}")
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.weights = load_file(directory / "model.safetensors")["embeddings"]
        self.unknown = self.tokenizer.token_to_id("[UNK]")

    def encode(self, text):
        ids = [i for i in self.tokenizer.encode(text, add_special_tokens=False).ids if i != self.unknown]
        vector = np.zeros(self.weights.shape[1], dtype=np.float32)
        for i in range(0, len(ids), 2048):
            vector += self.weights[ids[i:i + 2048]].sum(axis=0)
        return vector / max(float(np.linalg.norm(vector)), 1e-12)


def index_path(store, directory):
    return directory / f"potion-v1-{REVISION[:8]}-{checksum(store.path)}.npy"


def catalogue(store):
    with store.connect() as db:
        return [dict(r) for r in db.execute(f"SELECT {FIELDS} FROM {JOIN} WHERE u.kind IN {KINDS} ORDER BY u.id")]


def build(store, directory=config.INDEX, fetch=False):
    encoder = Encoder(directory / MODEL.split("/")[-1], fetch)
    target = index_path(store, directory)
    rows = catalogue(store)
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        staged = os.path.join(temp, "vectors.npy")
        matrix = np.lib.format.open_memmap(staged, mode="w+", dtype="float32", shape=(len(rows), 256))
        for i, row in enumerate(rows):
            body = store.show(row["ref"])["text"]
            matrix[i] = encoder.encode(row["title"] + "\n" + body)
            if i % 5000 == 0:
                print(i, "/", len(rows), flush=True)
        del matrix
        if target != index_path(store, directory):
            raise RuntimeError("Library changed during embedding. Rebuild the vectors.")
        os.replace(staged, target)
    print("Indexed", len(rows), "authorities")


class Dense:
    def __init__(self, store, directory=config.INDEX):
        self.matrix = np.load(index_path(store, directory), mmap_mode="r")
        self.encoder = Encoder(directory / MODEL.split("/")[-1])
        self.rows = catalogue(store)
        if self.matrix.shape != (len(self.rows), 256) or not np.isfinite(self.matrix).all():
            raise ValueError("Invalid dense index. Run python -m legal_ai.knowledge.dense")

    def add_contexts(self, records):
        """Map training-only fact patterns to their cited provisions by nearest case."""
        self.contexts = []
        vectors = []
        for ref, region, family, text in records:
            self.contexts.append((ref, region, family))
            vectors.append(self.encoder.encode(text))
        self.patterns = np.array(vectors)

    def search(self, text, scope, acts, k):
        query = self.encoder.encode(text)
        scores = self.matrix @ query
        provisions, judgments, pages, matches = [], [], [], []
        if getattr(self, "contexts", None):
            similarity = self.patterns @ query
            for i in np.argsort(-similarity, kind="stable"):
                ref, region, family = self.contexts[i]
                if similarity[i] <= 0 or len(matches) >= k:
                    break
                if (not scope or region in scope) and (not acts or family in acts) and ref not in matches:
                    matches.append(ref)
        for i in np.argsort(-scores, kind="stable"):
            if scores[i] <= 0:
                break
            row = self.rows[i]
            if (not scope or row["jurisdiction"] in scope) and (not acts or row["family"] in acts):
                group = {"judgment": judgments, "page": pages}.get(row["kind"], provisions)
                if len(group) < k:
                    group.append(row["ref"])
        groups = (matches, provisions, judgments, pages)
        return list(dict.fromkeys(ref for batch in zip_longest(*groups) for ref in batch if ref))[:k]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    build(Knowledge(), fetch=parser.parse_args().fetch)
