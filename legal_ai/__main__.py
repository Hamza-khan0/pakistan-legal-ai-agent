"""Run the evidence pipeline on one case.

    python -m legal_ai --facts "The petitioner ..." --objective "Bail" --jurisdiction Punjab
    python -m legal_ai --facts-file case.txt --issue "The accused should be released on bail." --json report.json
    python -m legal_ai --facts-file case.txt --interactive      # answer Model 3's questions as they come
"""
import argparse
import json
import sys
from pathlib import Path

from .pipeline import Case, Pipeline
from .report import markdown


def ask(issue, questions):
    print(f"\nModel 3 needs more facts for: {issue.question}", file=sys.stderr)
    for q in questions:
        print(f"  - {q}", file=sys.stderr)
    return input("Add facts (blank to skip): ")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--facts")
    source.add_argument("--facts-file", type=Path)
    parser.add_argument("--objective")
    parser.add_argument("--jurisdiction")
    parser.add_argument("--stage", dest="procedural_stage")
    parser.add_argument("--issue", action="append", default=[], help="a hypothesis to test; repeat for several")
    parser.add_argument("--interactive", action="store_true", help="ask for missing facts instead of stopping")
    parser.add_argument("--no-vectors", action="store_true", help="search by keywords and citing context only")
    parser.add_argument("--json", type=Path, help="also write the full report as JSON")
    parser.add_argument("--markdown", type=Path, help="write the report here instead of printing it")
    args = parser.parse_args()
    facts = args.facts if args.facts is not None else args.facts_file.read_text(encoding="utf-8")
    options = {"clarify": ask} if args.interactive else {}
    if args.no_vectors:
        options["embedding_model"] = "none"
    pipeline = Pipeline.load(**options)
    report = pipeline.run(Case(facts=facts, objective=args.objective, jurisdiction=args.jurisdiction,
                               procedural_stage=args.procedural_stage, issues=args.issue))
    text = markdown(report)
    if args.markdown:
        args.markdown.write_text(text, encoding="utf-8")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(text)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
