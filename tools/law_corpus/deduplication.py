"""Group overlapping sources conservatively and split them together."""

from collections import Counter, defaultdict
from heapq import nsmallest
from itertools import combinations, pairwise
import re
import unicodedata
from zlib import crc32

from .common import compact, sha256


SIGNATURE_SIZE = 256
NEAR_DOCUMENT_THRESHOLD = 0.78
SPLIT_RATIOS = {"train": 0.8, "validation": 0.1, "test": 0.1}
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


class Groups:
    def __init__(self, keys):
        self.parents = {key: key for key in keys}

    def root(self, key):
        while key != self.parents[key]:
            self.parents[key] = self.parents[self.parents[key]]
            key = self.parents[key]
        return key

    def join(self, left, right):
        first, second = sorted((self.root(left), self.root(right)))
        self.parents[second] = first


def normalized_title(title: str) -> str:
    title = unicodedata.normalize("NFKC", title).casefold()
    if re.match(r"(?:the )?constitution of (?:the )?(?:islamic republic of )?pakistan\b", title):
        return "constitution of pakistan"
    title = re.sub(r"\s*\((?:as )?(?:amended|updated|modified|revised|consolidated)\b[^)]*\)", "", title)
    title = re.sub(r"\s*\([^)]*\b(?:copy|mirror|edition)\)\s*$", "", title)
    title = re.sub(r"^the\s+", "", title)
    words = TOKEN.findall(title)
    return " ".join(words) if len(words) >= 4 else ""


def document_signature(text: str) -> list[int]:
    words = TOKEN.findall(text.casefold())
    shingles = {
        crc32(" ".join(window).encode("utf-8"))
        for window in zip(words, words[1:], words[2:], words[3:], words[4:])
    }
    return nsmallest(SIGNATURE_SIZE, shingles)


def profile_pages(pages: list[dict]) -> tuple[dict, list[int], set[str]]:
    quality_counts = Counter(page["quality"] for page in pages)
    visible = [page for page in pages if page["quality"] == "usable" and not page["navigation_candidate"]]
    content = [compact(page["text"]) for page in visible]
    merged = " ".join(content)
    all_text = " ".join(compact(page["text"]) for page in pages if page["text"])
    clean_full_document = not quality_counts["review"] and len(all_text.split()) >= 80
    profile = {
        "quality_counts": dict(quality_counts),
        "usable_words": len(merged.split()),
        "full_text_sha256": sha256(all_text.encode("utf-8")) if clean_full_document else None,
        "extraction_counts": dict(Counter(page["extraction"] for page in pages)),
        "navigation_candidates": sum(page["navigation_candidate"] for page in pages),
    }
    shared_pages = {
        sha256(text.encode("utf-8"))
        for text in content if len(text.split()) >= 120
    }
    return profile, document_signature(merged), shared_pages


def grouped_links(grouped, method, groups, relations, representations=None):
    for members in grouped.values():
        entries = sorted(set(members))
        for left, right in pairwise(entries):
            groups.join(left, right)
            if representations is not None:
                representations.join(left, right)
            relations.append({"left": left, "right": right, "method": method, "split_together": True})


def detect_overlaps(documents: list[dict], signatures: dict, shared_pages: dict) -> tuple[Groups, Groups, list[dict]]:
    ids = [row["document_id"] for row in documents]
    groups, representations = Groups(ids), Groups(ids)
    relations = []
    by_bytes, by_text, by_title, by_url = (defaultdict(list) for _ in range(4))
    for row in documents:
        document_id = row["document_id"]
        by_bytes[row["pdf_sha256"]].append(document_id)
        if row["full_text_sha256"]:
            by_text[row["full_text_sha256"]].append(document_id)
        title = normalized_title(row["title"])
        if title:
            by_title[title].append(document_id)
        by_url[row["source_url"]].append(document_id)

    grouped_links(by_bytes, "identical_pdf_bytes", groups, relations, representations)
    grouped_links(by_text, "identical_complete_text", groups, relations, representations)
    grouped_links(by_title, "same_normalized_title", groups, relations)
    grouped_links(by_url, "same_source_url", groups, relations)

    shared = Counter(
        pair for members in shared_pages.values() for pair in combinations(sorted(set(members)), 2)
    )
    for (left, right), count in sorted(shared.items()):
        groups.join(left, right)
        relations.append({
            "left": left, "right": right, "method": "identical_substantive_page",
            "shared_pages": count, "split_together": True,
        })

    shingle_index = defaultdict(list)
    for document_id, shingle_hashes in signatures.items():
        for value in shingle_hashes:
            shingle_index[value].append(document_id)
    candidates = Counter(
        pair for members in shingle_index.values() for pair in combinations(sorted(members), 2)
    )
    signature_sets = {key: set(values) for key, values in signatures.items()}
    for (left, right), count in sorted(candidates.items()):
        if count < 36:
            continue
        first, second = signature_sets[left], signature_sets[right]
        sample = nsmallest(SIGNATURE_SIZE, first | second)
        intersection = first & second
        similarity = sum(value in intersection for value in sample) / len(sample)
        if similarity < 0.50:
            continue
        same_split = similarity >= NEAR_DOCUMENT_THRESHOLD
        if same_split:
            groups.join(left, right)
        relations.append({
            "left": left, "right": right, "method": "near_document_text",
            "estimated_jaccard": round(similarity, 4), "split_together": same_split,
        })
    return groups, representations, relations


def assign_splits(documents: list[dict], groups: Groups, representations: Groups):
    members, equivalent = defaultdict(list), defaultdict(list)
    for row in documents:
        document_id = row["document_id"]
        members[groups.root(document_id)].append(row)
        equivalent[representations.root(document_id)].append(row)

    for rows in equivalent.values():
        representative = min(rows, key=lambda row: (
            row["source_publisher_hint"] != "government_host",
            -row["usable_words"],
            row["document_id"],
        ))["document_id"]
        for row in rows:
            row["training_representative_id"] = representative

    weights = {
        group: sum(row["usable_words"] for row in rows if row["document_id"] == row["training_representative_id"])
        for group, rows in members.items()
    }
    total = sum(weights.values())
    targets = {split: ratio * total for split, ratio in SPLIT_RATIOS.items()}
    assigned = Counter()
    remaining = sum(weight > 0 for weight in weights.values())
    for key, weight in sorted(weights.items(), key=lambda item: (-item[1], item[0])):
        group_id = key.replace("pk-law-", "pk-group-", 1)
        empty = [candidate for candidate in SPLIT_RATIOS if assigned[candidate] == 0]
        # Reserve enough groups for every split even when the next group is
        # larger than its target share, as happens with small pilot corpora.
        candidates = empty if weight > 0 and remaining <= len(empty) else SPLIT_RATIOS
        split = min(candidates, key=lambda candidate: (
            max(0, assigned[candidate] + weight - targets[candidate]) / max(targets[candidate], 1),
            assigned[candidate] / max(targets[candidate], 1),
            sha256(f"{group_id}:{candidate}".encode("utf-8")),
        ))
        assigned[split] += weight
        remaining -= weight > 0
        for row in members[key]:
            row["split_group_id"] = group_id
            row["split"] = split
