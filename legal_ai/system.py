"""The whole system on one case, as a LangGraph graph: understand it, find evidence, analyze and draft, verify, report.

    python -m legal_ai.system --file plaint.pdf --text "My brother sold our late father's house ..." ^
        --objective "Recover possession and stop the transfer" --jurisdiction Punjab --out report.md --json report.json

From Python:

    from legal_ai.system import LegalSystem
    system = LegalSystem.load()
    result = system.run(files=["plaint.pdf"], objective="Recover possession")

Each stage of the system diagram is a node, and the diagram's return arrows are conditional edges:

    read_inputs -> case_record -> find_evidence -> plan_research
        -> the five specialists, side by side -> reconcile
        -> targeted_research -> the specialists again        (once, when the manager asks for authority)
        -> draft -> verify
        -> return_to_evidence -> draft -> verify             (an evidence gap; at most twice)
        -> draft -> verify                                   (a reasoning or drafting error; at most twice)
        -> report

What still fails verification after the retries is withheld from the report and listed with the reason.
`python -m legal_ai.system --graph` prints the graph as a Mermaid diagram.
"""
import argparse
import copy
import hashlib
import json
import operator
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from . import agents
from .intake import SourcePage, build_case_record, read_inputs, recorder
from .issues import Issue
from .pipeline import Case
from .verify import release, verifier, verify

PARTS = ("supporting", "adverse", "neutral", "excluded")
SPECIALISTS = {role: f"{role}_specialist" for role in agents.ROLES}
DONE = {
    "read_inputs": "Read the inputs", "case_record": "Built the case record",
    "find_evidence": "Found issues and evidence", "plan_research": "Planned and ran further research",
    **{node: f"{role.capitalize()} specialist reported" for role, node in SPECIALISTS.items()},
    "reconcile": "Manager reconciled the findings", "targeted_research": "Ran the manager's targeted research",
    "draft": "Drafted", "verify": "Verified the draft", "return_to_evidence": "Searched the library for the gaps verification found",
    "report": "Report ready",
}


def merge(current, new):
    return {**(current or {}), **new}


class CaseState(TypedDict, total=False):
    # the request
    files: list
    text: str | None
    objective: str | None
    jurisdiction: str | None
    procedural_stage: str | None
    document: str
    # understand the case
    pages: list
    record: dict
    # find evidence
    evidence: dict
    issue_discovery: dict | None
    client_requests: list
    # analyze and draft
    work: Annotated[dict, merge]            # each specialist adds its own report
    reconciled: dict
    rounds: int                             # how many times the manager has reconciled
    new_evidence: bool
    drafted: dict
    # verify
    check: dict
    attempts: Annotated[list, operator.add]
    corrections: list
    searches: list
    result: dict


class LegalSystem:
    def __init__(self, pipeline, models, research_rounds=1, verify_retries=2, planned_issues=3, progress=None,
                 checkpointer=None):
        self.pipeline, self.models = pipeline, models
        self.research_rounds, self.verify_retries, self.planned_issues = research_rounds, verify_retries, planned_issues
        self.progress = progress or (lambda message: None)
        self.recorder, self.team, self.verifier = recorder(models), agents.team(models), verifier(models)
        self.checkpointer = checkpointer
        self.graph = self.build().compile(checkpointer=checkpointer)

    @classmethod
    def load(cls, models=None, progress=None, **options):
        from .llm import Models
        from .pipeline import Pipeline
        models = models or Models()     # first, so a missing key or model name fails before the models load
        return cls(Pipeline.load(), models, progress=progress, **options)

    # ------------------------------------------------------------------ the graph
    def build(self):
        graph = StateGraph(CaseState)
        for name in ("read_inputs", "case_record", "find_evidence", "plan_research", "reconcile", "targeted_research",
                     "draft", "verify", "return_to_evidence", "report"):
            graph.add_node(name, getattr(self, name))
        for role, node in SPECIALISTS.items():
            graph.add_node(node, self.specialist(role))
        team = list(SPECIALISTS.values())

        graph.add_edge(START, "read_inputs")
        graph.add_edge("read_inputs", "case_record")
        graph.add_edge("case_record", "find_evidence")
        graph.add_edge("find_evidence", "plan_research")
        for node in team:
            graph.add_edge("plan_research", node)
        graph.add_edge(team, "reconcile")                       # waits for all five
        graph.add_conditional_edges("reconcile", self.after_reconcile, ["targeted_research", "draft"])
        graph.add_conditional_edges("targeted_research", self.after_research, [*team, "draft"])
        graph.add_edge("draft", "verify")
        graph.add_conditional_edges("verify", self.after_verify, ["return_to_evidence", "draft", "report"])
        graph.add_edge("return_to_evidence", "draft")
        graph.add_edge("report", END)
        return graph

    # ------------------------------------------------------------------ evidence helpers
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

    def _search(self, evidence, record, hypothesis, question, origin):
        """Research one more claim, unless it is empty or already in the package."""
        hypothesis = (hypothesis or "").strip()
        if not hypothesis or hypothesis.lower() in {i["hypothesis"].lower() for i in evidence["issues"]}:
            return False
        issue = Issue(hypothesis=hypothesis, question=(question or hypothesis).strip(), note=origin)
        return self._add(evidence, self.pipeline.run_issue(record["summary"], issue), origin)

    # ------------------------------------------------------------------ nodes: understand the case
    def read_inputs(self, state):
        return {"pages": [asdict(p) for p in read_inputs(state.get("files") or (), state.get("text"))]}

    def case_record(self, state):
        pages = [SourcePage(**p) for p in state["pages"]]
        return {"record": build_case_record(self.recorder, pages, state.get("objective"), state.get("jurisdiction"),
                                            state.get("procedural_stage"))}

    # ------------------------------------------------------------------ nodes: find evidence
    def find_evidence(self, state):
        record = state["record"]
        evidence, found, requests = {"issues": [], "authorities": {}}, None, []
        if self.pipeline.issue_finder is not None:
            report = self.pipeline.run(Case(facts=record["summary"], objective=record["objective"] or None,
                                            jurisdiction=record["jurisdiction"] or None,
                                            procedural_stage=record["procedural_stage"] or None))
            found, requests = report["model1"], report["client_requests"]
            if not self.pipeline.follow_gate:       # an unproven gate's questions are not put to the client
                from_gate = {q for result in report["issues"] for q in result["final"]["open_questions"]}
                requests = [q for q in requests if q not in from_gate]
            for result in report["issues"]:
                self._add(evidence, result, "issue-discovery model")
        return {"evidence": evidence, "issue_discovery": found, "client_requests": requests}

    def plan_research(self, state):
        record, evidence = state["record"], copy.deepcopy(state["evidence"])
        for planned in agents.plan(self.team, record, [i["question"] for i in evidence["issues"]], self.planned_issues):
            self._search(evidence, record, planned["hypothesis"], planned["question"], "manager's research plan")
        if not evidence["issues"]:
            raise ValueError("No research question was raised for this case. State the client's objective or the question.")
        return {"evidence": evidence}

    # ------------------------------------------------------------------ nodes: analyze and draft
    def specialist(self, role):
        def node(state):
            return {"work": {role: agents.specialist(self.team, role, state["record"], state["evidence"])}}
        return node

    def reconcile(self, state):
        rounds = state.get("rounds", 0)
        reconciled = agents.reconcile(self.team, state["record"], state["evidence"], state["work"],
                                      may_request=rounds < self.research_rounds)
        return {"reconciled": reconciled, "rounds": rounds + 1}

    def after_reconcile(self, state):
        return "targeted_research" if state["reconciled"]["research_requests"] else "draft"

    def targeted_research(self, state):
        record, evidence = state["record"], copy.deepcopy(state["evidence"])
        added = [self._search(evidence, record, r["hypothesis"], r["question"], "manager's targeted research")
                 for r in state["reconciled"]["research_requests"]]
        return {"evidence": evidence, "new_evidence": any(added)}

    def after_research(self, state):
        return list(SPECIALISTS.values()) if state["new_evidence"] else "draft"

    def draft(self, state):
        corrections = state.get("corrections")
        return {"drafted": agents.draft(self.team, state["record"], state["evidence"], state["reconciled"],
                                        state.get("document") or "research memo", corrections,
                                        state["drafted"] if corrections else None)}

    # ------------------------------------------------------------------ nodes: verify
    def verify(self, state):
        check = verify(self.verifier, state["record"], state["evidence"], state["drafted"])
        failing = {pid: o for pid, o in check["outcomes"].items() if o["outcome"] != "pass"}
        failed = sum(o["outcome"] == "fail" for o in failing.values())
        tally = {"attempt": len(state.get("attempts") or []) + 1, "passed": len(check["outcomes"]) - len(failing),
                 "qualified": len(failing) - failed, "failed": failed}
        searches = list(dict.fromkeys(o["search_hypothesis"] for o in failing.values()
                                      if "evidence_gap" in o["problems"] and o["search_hypothesis"].strip()))[:2]
        return {"check": check, "attempts": [tally], "searches": searches,
                "corrections": [f"{pid}: {'; '.join(o['reasons'])}" for pid, o in failing.items()]}

    def after_verify(self, state):
        last = state["attempts"][-1]
        if not last["failed"] or last["attempt"] > self.verify_retries:
            return "report"
        return "return_to_evidence" if state["searches"] else "draft"

    def return_to_evidence(self, state):
        record, evidence = state["record"], copy.deepcopy(state["evidence"])
        for hypothesis in state["searches"]:
            self._search(evidence, record, hypothesis, hypothesis, "verification")
        return {"evidence": evidence}

    # ------------------------------------------------------------------ node: report
    def report(self, state):
        record, reconciled, check = state["record"], state["reconciled"], state["check"]
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        questions = [*state["client_requests"], *reconciled["client_questions"],
                     *(f["statement"] for f in record["facts"] if f["status"] == "missing")]
        return {"result": {
            "id": hashlib.sha256((created + record["summary"]).encode()).hexdigest()[:10], "created": created,
            "document": state.get("document") or "research memo", "record": record,
            "issue_discovery": state["issue_discovery"], "evidence": state["evidence"],
            "analysis": {"specialists": state["work"], "manager": reconciled},
            "verification": {"attempts": state["attempts"], "outcomes": check["outcomes"], "conflicts": check["conflicts"]},
            "memo": release(state["drafted"], check["outcomes"]),
            "client_questions": list(dict.fromkeys(q.strip() for q in questions if q.strip())),
            "components": self.pipeline.components(), "notices": list(getattr(self.pipeline, "notices", [])),
            "llm": self.models.describe(),
        }}

    # ------------------------------------------------------------------ run a case
    def run(self, files=(), text=None, objective=None, jurisdiction=None, procedural_stage=None, document="research memo",
            thread_id=None):
        """Run the graph on one case and return the result. `thread_id` names the run for a checkpointer."""
        case = {"files": [str(f) for f in files], "text": text, "objective": objective, "jurisdiction": jurisdiction,
                "procedural_stage": procedural_stage, "document": document}
        config = {"recursion_limit": 30 + 8 * (self.research_rounds + self.verify_retries)}
        if self.checkpointer is not None:
            config["configurable"] = {"thread_id": thread_id or datetime.now(timezone.utc).strftime("case-%Y%m%d-%H%M%S")}
        result = None
        for update in self.graph.stream(case, config, stream_mode="updates"):
            for node, change in update.items():
                self.progress(DONE.get(node, node))
                if node == "report":
                    result = change["result"]
        return result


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
    parser.add_argument("--graph", action="store_true", help="print the graph as a Mermaid diagram and stop")
    args = parser.parse_args()
    if args.graph:
        print(mermaid())
        return
    text = args.text_file.read_text(encoding="utf-8") if args.text_file else args.text
    try:
        system = LegalSystem.load(progress=lambda message: print(f"- {message}", file=sys.stderr, flush=True))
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


def mermaid():
    """The graph as a Mermaid diagram. It needs no models or keys."""
    class Nothing:
        def structured(self, role, label, schema):
            from langchain_core.runnables import RunnableLambda
            return RunnableLambda(lambda prompt: {})
    return LegalSystem(None, Nothing()).graph.get_graph().draw_mermaid()


if __name__ == "__main__":
    main()
