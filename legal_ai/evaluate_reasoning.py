"""Opt-in paid reasoning evaluation with a fixed evidence set and fictional client."""
import argparse
import json
from dataclasses import asdict

from . import config, review
from .knowledge.store import Knowledge
from .llm import Models
from .system import LegalSystem

STATEMENT = ("Synthetic exercise in Karachi. I issued a cheque for Rs 50,000. The bank returned it. "
             "The recipient says it repaid a loan. I say it was security. There is no bank memo in the file.")
REF = "pk-law-d9ca499b14f06ef85604:section:489F"


class FixedEvidence:
    """Isolate reasoning from retrieval variability. Every request sees the same source."""
    issue_finder = None

    def components(self):
        return {"gate": "Fixed evidence, advisory"}

    def run_issue(self, facts, issue, jurisdiction=None):
        row = Knowledge().show(REF)
        meta = {k: row[k] for k in ("ref", "kind", "date", "jurisdiction", "court", "tier", "first", "last")}
        item = dict(authority_id=REF, citation=row["title"] + " section 489-F", passage=row["text"],
                    heading="Cheque", act="ppc", url=row["metadata"]["source_url"], page=row["first"],
                    provenance=meta, truncated=False, include=None, facts_unsupported=None,
                    facts_support="unassessed", stance="neutral", stance_probability=None)
        package = dict(supporting=[], adverse=[], neutral=[item], excluded=[])
        final = dict(package=package, decision="unchecked", probabilities={}, open_questions=[])
        return dict(issue=asdict(issue), final=final, status="unchecked", library_gap=None, rounds=[],
                    model2_top=[], facts_used=facts, facts_omitted=[])


def run():
    system = LegalSystem(FixedEvidence(), Models(), planned_issues=1, research_rounds=0,
                         verify_retries=1, progress=lambda stage: print(stage, flush=True))
    result = system.run(text=STATEMENT, objective="Assess the disputed cheque using only the supplied section.",
                        jurisdiction="Sindh", document="concise research memo of at most six paragraphs")
    directory = config.DATA / "Case Runs" / "Reasoning reviews" / result["id"]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "result.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    write_packet(result, directory)
    print(directory)
    print(result["llm"]["usage"], result["memo"]["status"], result["verification"]["attempts"])
    for role, work in result["analysis"]["specialists"].items():
        print(role, len(work["findings"]), "retained,", len(work["conditional"]), "conditional,",
              len(work["rejected"]), "rejected")


def write_packet(result, directory):
    packet = ("# Synthetic case · awaiting lawyer review\n\n" + STATEMENT +
              "\n\nFixed source set. Check every fact, condition, exception, adverse reading and currency of law.\n\n"
              + review.markdown(result))
    packet += "\n\n## Specialist working notes · unapproved\n"
    for role, work in result["analysis"]["specialists"].items():
        packet += f"\n### {role.title()}\n"
        for finding in work["findings"]:
            packet += f"\n- {finding['point']} {finding['reasoning']}\n"
            packet += "  Facts · " + (", ".join(finding["fact_ids"]) or "none") + "\n"
            for cite in finding["citations"]:
                packet += f"  - `{cite['authority_id']}` · “{cite['quote']}”\n"
        for lead in work.get("conditional", []):
            packet += f"\n- Conditional on {', '.join(lead['missing'])} · {lead['finding']['point']}\n"
        for entry in work.get("rejected", []):
            packet += f"\n- Rejected ({', '.join(entry['reasons'])}) · {entry['finding']['point']}\n"
    packet += "\n## Independent assessment · pending\n\nReviewer and date __________\n\n"
    packet += "| Paragraph | Facts supported | Authority applicable and current | Reasoning and corrections |\n|---|---|---|---|\n"
    for pid in result["verification"]["outcomes"]:
        packet += f"| {pid} | | | |\n"
    (directory / "review.md").write_text(packet, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.parse_args()
    run()
