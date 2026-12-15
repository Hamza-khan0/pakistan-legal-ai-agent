"""The legal library and its search: keywords (BM25), the citing-context ranker and meaning (vectors).

The library holds the statute catalogue Model 2 and Model 3 were trained on: 2,877 provisions of
twelve Pakistani enactments, each with its Act, source PDF and page. Three channels rank it and
reciprocal rank fusion merges them:

- **keywords**: BM25 over the provision text;
- **citing context**: BM25 over the provision text plus the facts of training cases whose court cited
  it (Model 2's strongest non-learned baseline);
- **meaning**: cosine similarity of sentence embeddings (Qwen3-Embedding-0.6B by default), cached
  under data/Legal Library Index.

A search can be limited to some Acts (Model 3's "search again, narrower") and can leave out
authorities already seen.
"""
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config as paths
from .models.common import ACT_NAMES

TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = set("""a an the of to in on for by with and or not be is are was were been being as at from that this
these those it its he she they his her their him them which who whom whose shall may any such said under section
sections article articles provision code act order rule rules court""".split())
RRF_K = 60
CHANNEL_DEPTH = 200
# Weighted reciprocal rank fusion. Tuned on Model 2's validation court-citation queries
# (python -m legal_ai.evaluate_search): equal weights let weak BM25 drag recall@30 from 0.58 to 0.45;
# keywords at 0.2 give 0.59. The meaning weight is provisional until vectors are measured the same way.
CHANNEL_WEIGHTS = {"citing_context": 1.0, "keywords": 0.2, "meaning": 0.5}


@dataclass(frozen=True)
class Authority:
    id: str
    act: str
    unit: str
    number: str
    citation: str
    text: str
    url: str | None
    page: int | None
    document_id: str | None
    page_char_start: int | None = None
    truncated: bool | None = None

    @property
    def act_name(self):
        return ACT_NAMES.get(self.act, self.act)


def tokens(text):
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, documents, k1=1.2, b=0.75):
        self.tf = [Counter(tokens(d)) for d in documents]
        self.lengths = np.array([sum(tf.values()) for tf in self.tf], dtype=np.float64)
        self.avg = float(self.lengths.mean()) if len(documents) else 1.0
        df = Counter(t for tf in self.tf for t in tf)
        n = len(documents)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.postings = defaultdict(list)
        for index, tf in enumerate(self.tf):
            for term, count in tf.items():
                self.postings[term].append((index, count))
        self.k1, self.b = k1, b

    def scores(self, text):
        out = np.zeros(len(self.tf))
        for term in set(tokens(text)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for index, count in self.postings[term]:
                norm = count + self.k1 * (1 - self.b + self.b * self.lengths[index] / self.avg)
                out[index] += idf * count * (self.k1 + 1) / norm
        return out


def fuse(channel_scores, k, allowed=None, weighted=True):
    """Weighted reciprocal rank fusion of per-channel score arrays.

    Returns (index, fused score, {channel: rank}) for the k best documents, best first. A document
    counts in a channel only when its score there is positive and it is among that channel's best
    CHANNEL_DEPTH allowed documents."""
    fused = defaultdict(float)
    ranks = defaultdict(dict)
    for name, scores in channel_scores.items():
        order = [i for i in np.argsort(-scores, kind="stable")
                 if (allowed is None or allowed[i]) and scores[i] > 0][:CHANNEL_DEPTH]
        weight = CHANNEL_WEIGHTS.get(name, 1.0) if weighted else 1.0
        for rank, index in enumerate(order):
            fused[index] += weight / (RRF_K + rank + 1)
            ranks[index][name] = rank + 1
    best = sorted(fused, key=lambda i: (-fused[i], i))[:k]
    return [(i, fused[i], ranks[i]) for i in best]


def _rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def load_catalogue(release=paths.MODEL2_RELEASE):
    """The shared statute provisions of a Model 2 release, verified against its report."""
    release = Path(release)
    report = json.loads((release / "verification-report.json").read_text(encoding="utf-8"))
    path = release / "authorities.jsonl"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != report["files"]["authorities.jsonl"]["sha256"]:
        raise ValueError(f"Checksum mismatch: {path}")
    out = []
    for row in _rows(path):
        source = row["source"]
        if row["split"] is not None or source.get("kind") != "statute provision":
            continue
        full_words = source.get("provision_words")
        excerpt = row["text"][row.get("text_prefix_chars", 0):]
        truncated = len(excerpt.split()) < full_words if full_words is not None else None
        out.append(Authority(id=row["id"], act=source["act"], unit=source["unit"], number=str(source["number"]),
                             citation=row["title"], text=row["text"], url=source.get("url"),
                             page=source.get("pdf_page_1_based"), document_id=source.get("document_id"),
                             page_char_start=source.get("page_char_start"), truncated=truncated))
    return out, digest


def citing_contexts(release=paths.MODEL2_RELEASE):
    """For each provision, the training-split court-citation queries whose court cited it."""
    release = Path(release)
    queries = {q["id"]: q for q in _rows(release / "queries.jsonl")}
    contexts = defaultdict(list)
    for pair in _rows(release / "candidate-pairs.jsonl"):
        if pair["split"] == "train" and pair.get("label_source") == "court citation" and int(pair["applicability_grade"]) > 0:
            q = queries[pair["query_id"]]
            contexts[pair["authority_id"]].append((q["facts"] + " " + q["hypothesis"]).replace("[provision]", " "))
    return contexts


class Embedder:
    """Sentence embeddings for meaning-based search, with the catalogue's vectors cached on disk."""

    def __init__(self, model_name=paths.EMBEDDING_MODEL, cache=paths.INDEX):
        from sentence_transformers import SentenceTransformer
        self.name = model_name
        self.cache = Path(cache)
        # Never downloads: fetch the model once on purpose (see docs/pipeline.md).
        self.model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
        self.query_prompt = "query" if "query" in (getattr(self.model, "prompts", None) or {}) else None

    def documents(self, texts, key):
        slug = re.sub(r"[^A-Za-z0-9]+", "-", self.name).strip("-")
        path = self.cache / f"{slug}-{key[:16]}.npy"
        if path.is_file():
            vectors = np.load(path)
            if vectors.shape[0] == len(texts):
                return vectors
        vectors = self.model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True,
                                    convert_to_numpy=True).astype(np.float32)
        self.cache.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".partial.npy")
        np.save(temporary, vectors)
        temporary.replace(path)
        return vectors

    def query(self, text):
        return self.model.encode([text], prompt_name=self.query_prompt, normalize_embeddings=True,
                                 convert_to_numpy=True)[0].astype(np.float32)


class LegalLibrary:
    def __init__(self, release=paths.MODEL2_RELEASE, embedding_model=paths.EMBEDDING_MODEL, index=paths.INDEX):
        self.authorities, self.digest = load_catalogue(release)
        self.by_id = {a.id: a for a in self.authorities}
        self.acts = np.array([a.act for a in self.authorities])
        contexts = citing_contexts(release)
        self.training_contexts = contexts
        self.channels = {
            "keywords": BM25([a.text for a in self.authorities]).scores,
            "citing_context": BM25([" ".join([a.text, *contexts.get(a.id, [])]) for a in self.authorities]).scores,
        }
        self.embedder = None
        self.vector_status = "off"
        if embedding_model and embedding_model.lower() != "none":
            try:
                self.embedder = Embedder(embedding_model, index)
            except OSError as error:
                self.vector_status = f"unavailable: {embedding_model} is not in the local model cache ({type(error).__name__})"
            else:
                vectors = self.embedder.documents([a.text for a in self.authorities], self.digest)
                self.channels["meaning"] = lambda text: vectors @ self.embedder.query(text)
                self.vector_status = f"on: {embedding_model}"

    def act_names(self):
        return {a: ACT_NAMES.get(a, a) for a in sorted(set(self.acts))}

    def search(self, text, k=30, acts=None, exclude=(), channels=None):
        """The k best authorities for `text`, fused across channels.

        Returns (Authority, {"fused": score, <channel>: rank}) pairs, best first."""
        allowed = np.ones(len(self.authorities), dtype=bool)
        if acts:
            allowed &= np.isin(self.acts, list(acts))
        for authority_id in exclude:
            index = self._index(authority_id)
            if index is not None:
                allowed[index] = False
        scores = {name: scorer(text) for name, scorer in self.channels.items() if not channels or name in channels}
        best = fuse(scores, k, allowed, weighted=not channels or len(channels) > 1)
        return [(self.authorities[i], {"fused": score, **ranks}) for i, score, ranks in best]

    def _index(self, authority_id):
        if not hasattr(self, "_positions"):
            self._positions = {a.id: i for i, a in enumerate(self.authorities)}
        return self._positions.get(authority_id)
