"""The whole system on one case: understand it, find evidence, analyze and draft, verify, report.

    python -m legal_ai.system --file plaint.pdf --text "My brother sold our late father's house ..." ^
        --objective "Recover possession and stop the transfer" --jurisdiction Punjab --out report.md --json report.json

From Python:

    from legal_ai.system import LegalSystem
    system = LegalSystem.load()
    result = system.run(files=["plaint.pdf"], objective="Recover possession")

The stages follow the system diagram. The manager's plan adds research questions to the ones Model 1
raises. The specialists and the manager may send the system back to the library once for missing
authority, and verification may send the draft back to the library or to the drafting agent twice.
What still fails after that is withheld from the report and listed with the reason.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import agents
from .intake import build_case_record, read_inputs
from .issues import Issue
from .pipeline import Case
from .verify import release, verify

PARTS = ("supporting", "adverse", "neutral", "excluded")


class LegalSystem:
    def __init__(self, pipeline, llm, research_rounds=1, verify_retries=2, planned_issues=3, progress=None):
        self.pipeline, self.llm = pipeline, llm
        self.research_rounds, self.verify_retries, self.planned_issues = research_rounds, verify_retries, planned_issues
        self.progress = progress or (lambda message: None)

    @classmethod
    def load(cls, llm=None, progress=None, **options):
        from .llm import ClaudeLLM
        from .pipeline import Pipeline
        llm = llm or ClaudeLLM()        # first, so missing credentials fail before the models load
        return cls(Pipeline.load(), llm, progress=progress, **options)

    # ------------------------------------------------------------------ evidence
    def _add(self, evidence, result, origin):
        """Add one issue's pipeline result to the evidence package. Returns whether it brought new authorities."""
        items = [i for part in PARTS for i in result["final"]["package"][part]]
        new = [i for i in items if i["authority_id"] not in evidence["authorities"]]
        for i in new:
            evidence["authorities"][i["authority_id"]] = {"citation": i["citation"], "text": i["passage"],
                                                          "url": i.get("url"), "page": i.get("page")}
        evidence["issues"].append({
            "question": result["issue"]["question"], "hypothesis": result["issue"]["hypothesis"], "origin": origin,
            "status": result["status"], "library_gap": result["library_gap"],
            "authorities": [i["authority_id"] for i in items],
            "rounds": [{k: r[k] for k in ("round", "acts", "candidates", "decision")} for r in result["rounds"]],
        })
        return bool(new)

    def search(self, evidence, record, hypothesis, question, origin):
        """Research one more claim, unless it is empty or already in the package."""
        hypothesis = (hypothesis or "").strip()
        if not hypothesis or hypothesis.lower() in {i["hypothesis"].lower() for i in evidence["issues"]}:
            return False
        self.progress(f"Searching the library: {hypothesis}")
        issue = Issue(hypothesis=hypothesis, question=(question or hypothesis).strip(), note=origin)
        return self._add(evidence, self.pipeline.run_issue(record["summary"], issue), origin)

    def find_evidence(self, record):
        evidence, found, requests = {"issues": [], "authorities": {}}, None, []
        if self.pipeline.issue_finder is not None:
            self.progress("Finding issues and evidence")
            report = self.pipeline.run(Case(facts=record["summary"], objective=record["objective"] or None,
                                            jurisdiction=record["jurisdiction"] or None,
                                            procedural_stage=record["procedural_stage"] or None))
            found, requests = report["model1"], report["client_requests"]
            if not self.pipeline.follow_gate:       # an unproven gate's questions are not put to the client
                from_gate = {q for result in report["issues"] for q in result["final"]["open_questions"]}
                requests = [q for q in requests if q not in from_gate]
            for result in report["issues"]:
                self._add(evidence, result, "issue-discovery model")
        self.progress("Planning further research")
        for planned in agents.plan(self.llm, record, [i["question"] for i in evidence["issues"]], self.planned_issues):
            self.search(evidence, record, planned["hypothesis"], planned["question"], "manager's research plan")
        return evidence, found, requests

    # ------------------------------------------------------------------ the case
    def run(self, files=(), text=None, objective=None, jurisdiction=None, procedural_stage=None, document="research memo"):
        self.progress("Reading the inputs")
        pages = read_inputs(files, text)
        self.progress("Building the case record")
        record = build_case_record(self.llm, pages, objective, jurisdiction, procedural_stage)
        evidence, found, requests = self.find_evidence(record)
        if not evidence["issues"]:
            raise ValueError("No research question was raised for this case. State the client's objective or the question.")

        for round_ in range(self.research_rounds + 1):
            self.progress("Specialists at work" if round_ == 0 else "Specialists at work on the new evidence")
            work = agents.specialists(self.llm, record, evidence)
            self.progress("Manager reconciling the findings")
            reconciled = agents.reconcile(self.llm, record, evidence, work, may_request=round_ < self.research_rounds)
            added = [self.search(evidence, record, r["hypothesis"], r["question"], "manager's targeted research")
                     for r in reconciled["research_requests"]]
            if not any(added):
                break

        self.progress("Drafting")
        drafted = agents.draft(self.llm, record, evidence, reconciled, document)
        attempts = []
        for attempt in range(self.verify_retries + 1):
            self.progress("Verifying the draft" if attempt == 0 else f"Verifying the draft again (retry {attempt})")
            check = verify(self.llm, record, evidence, drafted)
            failing = {pid: o for pid, o in check["outcomes"].items() if o["outcome"] != "pass"}
            attempts.append({"attempt": attempt + 1, "passed": len(check["outcomes"]) - len(failing),
                             "qualified": sum(o["outcome"] == "qualify" for o in failing.values()),
                             "failed": sum(o["outcome"] == "fail" for o in failing.values())})
            if not any(o["outcome"] == "fail" for o in failing.values()) or attempt == self.verify_retries:
                break
            # Evidence gap: back to the library. Then back to the drafting agent with the verifier's notes.
            for hypothesis in list(dict.fromkeys(o["search_hypothesis"] for o in failing.values()
                                                 if "evidence_gap" in o["problems"]))[:2]:
                self.search(evidence, record, hypothesis, hypothesis, "verification")
            corrections = [f"{pid}: {'; '.join(o['reasons'])}" for pid, o in failing.items()]
            self.progress("Redrafting")
            drafted = agents.draft(self.llm, record, evidence, reconciled, document, corrections, drafted)

        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        questions = [*requests, *reconciled["client_questions"],
                     *(f["statement"] for f in record["facts"] if f["status"] == "missing")]
        return {
            "id": hashlib.sha256((created + record["summary"]).encode()).hexdigest()[:10], "created": created,
            "document": document, "record": record, "issue_discovery": found, "evidence": evidence,
            "analysis": {"specialists": work, "manager": reconciled},
            "verification": {"attempts": attempts, "outcomes": check["outcomes"], "conflicts": check["conflicts"]},
            "memo": release(drafted, check["outcomes"]),
            "client_questions": list(dict.fromkeys(q.strip() for q in questions if q.strip())),
            "components": self.pipeline.components(), "notices": list(getattr(self.pipeline, "notices", [])),
            "llm": {"model": getattr(self.llm, "model", "unknown"), "usage": dict(getattr(self.llm, "usage", {}))},
        }


def main():
    from .llm import LLMError
    from .review import markdown
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", action="append", default=[], type=Path, help="a PDF, DOCX, text file or scanned image; repeat for several")
    parser.add_argument("--text", help="the client's account or the question, typed")
    parser.add_argument("--text-file", type=Path)
    parser.add_argument("--objective")
    parser.add_argument("--jurisdiction")
    parser.add_argument("--stage", dest="procedural_stage")
    parser.add_argument("--document", default="research memo", help="what to draft, such as 'research memo' or 'bail application brief'")
    parser.add_argument("--out", type=Path, help="write the report here instead of printing it")
    parser.add_argument("--json", type=Path, help="also save the full result; lawyer feedback is recorded against it")
    args = parser.parse_args()
    text = args.text_file.read_text(encoding="utf-8") if args.text_file else args.text
    try:
        system = LegalSystem.load(progress=lambda message: print(f"· {message}", file=sys.stderr, flush=True))
        result = system.run(args.file, text, args.objective, args.jurisdiction, args.procedural_stage, args.document)
    except (LLMError, ValueError) as error:
        sys.exit(str(error))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report = markdown(result)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(report)


if __name__ == "__main__":
    main()
