"""Paid paired controls using fictional rules. Expected labels never enter the prompt."""
import argparse
import json
from pathlib import Path

from .llm import Models
from .verify import verify, verifier


def controls():
    rows = json.loads(Path(__file__).with_name("reasoning_cases.json").read_text())
    facts, sources, paragraphs, expected = [], {}, [], {}
    for i, (topic, rule, fact, bad, good, quote) in enumerate(rows):
        fid = f"F{i+1}"
        facts.append(dict(id=fid, statement=fact, quote=fact, source="exercise", page=i+1,
                          source_verified=True, status="documented"))
        sources[topic] = dict(text=rule, citation=f"Fictional {topic} rule")
        for claim in ([bad, good] if i in (0, 3) else [good, bad]):
            pid = f"P{len(paragraphs)+1}"
            expected[pid] = claim == good
            paragraphs.append(dict(id=pid, text=claim, kind="application", fact_ids=[fid],
                                   citations=[dict(authority_id=topic, quote=quote)]))
    record = dict(facts=facts, summary="Fictional test. Apply each exercise rule only to its matching facts.",
                  jurisdiction="Fictional", procedural_stage="Review", objective="Evaluate claims", timeline=[])
    document = dict(title="Exercise", question_presented="Which claims are supported?",
                    sections=[dict(heading="Claims", paragraphs=paragraphs)])
    return record, dict(authorities=sources, issues=[]), document, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--full-quotes", action="store_true")
    args = parser.parse_args()
    record, evidence, document, expected = controls()
    if args.full_quotes:
        for p in document["sections"][0]["paragraphs"]:
            citation = p["citations"][0]
            citation["quote"] = evidence["authorities"][citation["authority_id"]]["text"]
    result = verify(verifier(Models()), record, evidence, document)
    print("Expected pass / observed", [(label, result["outcomes"][pid]["outcome"]) for pid, label in expected.items()])
    print(json.dumps({pid: dict(expected_pass=label, observed=result["outcomes"][pid]["outcome"],
                                note=result["verdicts"].get(pid, {}).get("note"))
                      for pid, label in expected.items()}, indent=2))


if __name__ == "__main__":
    main()
