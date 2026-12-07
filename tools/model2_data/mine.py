"""Find case-to-provision links worth annotating for the Model 2 train split."""
import json
import re
from collections import Counter
from hashlib import sha256

from tools.judgment_corpus.issues import narrative
from tools.judgment_corpus.quality import mask

from .build import CASES, OUT, flatten, rows

# Require provision number, instrument name and a locally checkable issue cue.
CUES = {
    "further_inquiry": (r"\b497\s*\(\s*2\s*\)", r"further inquiry", r"cr\s*\.?\s*p\s*\.?\s*c|criminal procedure"),
    "attestation": (r"\b(?:art(?:icle)?\.?)\s*79\b", r"attest(?:ing|ation)", r"qan[ou]+n|shahad[ae]t"),
    "signature": (r"\b(?:art(?:icle)?\.?)\s*78\b", r"signature|handwriting", r"qan[ou]+n|shahad[ae]t"),
    "dishonour": (r"\b(?:s(?:ection)?\.?)\s*92\b", r"dishonou?r", r"negotiable instruments"),
    "transfer_decree": (r"\b(?:s(?:ection)?\.?)\s*39\b", r"transfer|sent for execution", r"\bc\s*\.?\s*p\s*\.?\s*c\b|civil procedure"),
    "tax_return": (r"\b(?:s(?:ection)?\.?)\s*114\b", r"return", r"income tax ordinance"),
    "tax_amend": (r"\b(?:s(?:ection)?\.?)\s*122\b", r"amend(?:ment|ed|ing)", r"income tax ordinance"),
}


def main():
    folder = OUT / "Pilot 1"
    ref = {r["id"]: r for r in rows(folder / "authorities.jsonl")}
    excluded = {r["source_group"] for r in ref.values()}
    excluded.update(r["fact_source"]["family_id"] for r in rows(folder / "queries.jsonl") if r["fact_source"])
    patterns = {a: tuple(re.compile(p, re.I) for p in cues) for a, cues in CUES.items()}
    assert all(ref[a]["split"] == "train" for a in patterns)
    by_authority = Counter()
    used_families = set()
    seen_facts = set()
    scanned = 0
    output = folder / "additional-annotation-queue.jsonl"
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for doc in rows(CASES / "judgments.jsonl"):
            family = doc["family_id"]
            if (doc["court"] != "Sindh High Court" or doc["split"] != "train"
                    or family in excluded or family in used_families or not doc["original_case_urls"]):
                continue
            scanned += 1
            text = flatten(doc["text"])
            for authority, (provision, issue, instrument) in patterns.items():
                if by_authority[authority] >= 150:
                    continue
                match = next((m for m in provision.finditer(text)
                              if issue.search(text[max(0,m.start()-170):m.end()+170])
                              and instrument.search(text[max(0,m.start()-145):m.end()+145])), None)
                if not match:
                    continue
                found = narrative(text)
                if not found or found[1] > match.start():
                    continue
                start, end, facts = found
                form = re.sub(r"[\W_]+", "", facts.casefold())
                if form in seen_facts or re.search(r"\b(?:findings|hereby|accordingly|set aside|correctly held)\b|[\ufffd]", facts, re.I):
                    continue
                row = {
                    "judgment_id": doc["judgment_id"], "case_family_id": family,
                    "court": doc["court"], "source_url": doc["original_case_urls"][0],
                    "facts_preview": mask(facts), "facts_char_span": [start, end],
                    "citation_char_span": list(match.span()), "cited_provision_candidate_id": authority,
                    "offset_basis": "whitespace-normalized judgment before identifier masking",
                    "status": "unassessed", "eligible_split_after_review": "train",
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                used_families.add(family)
                seen_facts.add(form)
                by_authority[authority] += 1
                break
    report_file = folder / "verification-report.json"
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report["annotation_queue"] = {"scanned_sindh_train_documents": scanned,
        "candidates": sum(by_authority.values()), "by_authority": by_authority,
        "sha256": sha256(output.read_bytes()).hexdigest()}
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["annotation_queue"], indent=2))


if __name__ == "__main__":
    main()
