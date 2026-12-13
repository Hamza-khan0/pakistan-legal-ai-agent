"""The whole system on one case, as a LangGraph graph: understand it, find evidence, analyze and draft, verify, report.

    python -m legal_ai.system --file plaint.pdf --text "My brother sold our late father's house ..." ^
        --objective "Recover possession and stop the transfer" --jurisdiction Punjab --out report.md --json report.json
    python -m legal_ai.system --case <id> --message "Redraft this as a legal notice"
    python -m legal_ai.system --cases

From Python, one call for a finished report:

    from legal_ai.system import LegalSystem
    system = LegalSystem.load()
    result = system.run(files=["plaint.pdf"], objective="Recover possession")

Or as a conversation, which is what an interface uses. Each call yields events (see events.py):

    for event in system.start(text="...", ask=True): ...        # may end waiting on a `question` event
    for event in system.answer(thread_id, "In May 2024"): ...   # the lawyer's answer; the case continues
    for event in system.message(thread_id, "Also consider limitation"): ...   # a follow-up after the report

Each stage of the system diagram is a node, and the diagram's return arrows are conditional edges:

    read_inputs -> case_record -> find_evidence -> plan_research
        -> the five specialists, side by side -> reconcile
        -> targeted_research -> the specialists again        (once, when the manager asks for authority)
        -> ask_client -> case_record ...                     (pauses for missing facts when asked to; once)
        -> draft -> verify
        -> return_to_evidence -> draft -> verify             (an evidence gap; at most twice)
        -> draft -> verify                                   (a reasoning or drafting error; at most twice)
        -> report
    follow_up -> case_record | the specialists | draft | end (a later message on the same case)

The state is saved after every node, so a case survives a restart, can wait for an answer, and can be
retried from the step that failed. What still fails verification after the retries is withheld from the
report and listed with the reason. `python -m legal_ai.system --graph` prints the graph as a Mermaid diagram.
"""
import argparse
import copy
import hashlib
import json
import sys
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from . import agents, events
from . import config as paths
from .intake import SourcePage, build_case_record, read_inputs, recorder
from .issues import Issue
from .pipeline import Case
from .verify import release, verifier, verify

PARTS = ("supporting", "adverse", "neutral", "excluded")
SPECIALISTS = {role: f"{role}{events.SPECIALIST}" for role in agents.ROLES}
# What a restart of the analysis clears: the loop counters and the last verification.
FRESH = {"rounds": 0, "attempts": None, "corrections": None, "searches": [], "instruction": None}


def merge(current, new):
    return {**(current or {}), **new}


def extend(current, new):
    """Add to a list; None empties it."""
    return [] if new is None else [*(current or []), *new]


def saver(path=None):
    """A checkpointer that keeps case runs in a SQLite file, so they survive a restart."""
    import sqlite3
    from langgraph.checkpoint.sqlite import SqliteSaver
    path = Path(path or paths.RUNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))


class CaseState(TypedDict, total=False):
    # the request
    files: list
    text: str | None
    objective: str | None
    jurisdiction: str | None
    procedural_stage: str | None
    document: str
    ask: bool                               # pause for the lawyer when facts are missing
    # a later message on the same case
    message: str | None
    route: str | None
    reply: str | None
    instruction: str | None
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
    asked: bool
    restart: bool
    drafted: dict
    # verify
    check: dict
    attempts: Annotated[list, extend]
    corrections: list
    searches: list
    result: dict


class LegalSystem:
    def __init__(self, pipeline, models, research_rounds=1, verify_retries=2, planned_issues=3, progress=None,
                 checkpointer=None, feedback_path=None):
        self.pipeline, self.models = pipeline, models
        self.research_rounds, self.verify_retries, self.planned_issues = research_rounds, verify_retries, planned_issues
        self.progress = progress or (lambda message: None)
        self.recorder, self.team, self.verifier = recorder(models), agents.team(models), verifier(models)
        self.checkpointer = checkpointer if checkpointer is not None else InMemorySaver()
        self.feedback_path = feedback_path
        self.graph = self.build().compile(checkpointer=self.checkpointer)

    @classmethod
    def load(cls, models=None, progress=None, saved=True, **options):
        """The system with the trained models and the models named in .env. `saved` keeps runs on disk."""
        from .llm import Models
        from .pipeline import Pipeline
        models = models or Models()     # first, so a missing key or model name fails before the models load
        if saved and "checkpointer" not in options:
            options["checkpointer"] = saver()
        return cls(Pipeline.load(), models, progress=progress, **options)

    # ------------------------------------------------------------------ the graph
    def build(self):
        graph = StateGraph(CaseState)
        for name in ("follow_up", "read_inputs", "case_record", "find_evidence", "plan_research", "reconcile",
                     "targeted_research", "ask_client", "draft", "verify", "return_to_evidence", "report"):
            graph.add_node(name, getattr(self, name))
        for role, node in SPECIALISTS.items():
            graph.add_node(node, self.specialist(role))
        team = list(SPECIALISTS.values())

        graph.add_conditional_edges(START, self.entry, ["follow_up", "read_inputs"])
        graph.add_conditional_edges("follow_up", self.after_follow_up, ["case_record", *team, "draft", END])
        graph.add_edge("read_inputs", "case_record")
        graph.add_edge("case_record", "find_evidence")
        graph.add_edge("find_evidence", "plan_research")
        for node in team:
            graph.add_edge("plan_research", node)
        graph.add_edge(team, "reconcile")                       # waits for all five
        graph.add_conditional_edges("reconcile", self.after_reconcile, ["targeted_research", "ask_client"])
        graph.add_conditional_edges("targeted_research", self.after_research, [*team, "ask_client"])
        graph.add_conditional_edges("ask_client", self.after_ask, ["case_record", "draft"])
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
        return "targeted_research" if state["reconciled"]["research_requests"] else "ask_client"

    def targeted_research(self, state):
        record, evidence = state["record"], copy.deepcopy(state["evidence"])
        added = [self._search(evidence, record, r["hypothesis"], r["question"], "manager's targeted research")
                 for r in state["reconciled"]["research_requests"]]
        return {"evidence": evidence, "new_evidence": any(added)}

    def after_research(self, state):
        return list(SPECIALISTS.values()) if state["new_evidence"] else "ask_client"

    def _questions(self, state):
        """What to put to the client: Model 1's missing facts, the manager's questions and the record's gaps."""
        questions = [*state["client_requests"], *state["reconciled"]["client_questions"],
                     *(f["statement"] for f in state["record"]["facts"] if f["status"] == "missing")]
        return list(dict.fromkeys(q.strip() for q in questions if q.strip()))

    def ask_client(self, state):
        """Pause for the lawyer's answers to the open questions, once, when the case was started with ask=True.
        An answer becomes a new input page and the case is run again from the case record."""
        questions = self._questions(state)
        if not state.get("ask") or state.get("asked") or not questions:
            return {"restart": False}
        answers = interrupt({"questions": questions})
        if isinstance(answers, dict):
            answers = "\n".join(f"{q}\n{a.strip()}" for q, a in answers.items() if a and a.strip())
        elif isinstance(answers, (list, tuple)):
            answers = "\n".join(f"{q}\n{a.strip()}" for q, a in zip(questions, answers) if a and a.strip())
        else:
            answers = (answers or "").strip()
            if answers:
                answers = "The client was asked:\n" + "\n".join(f"- {q}" for q in questions) + "\nThe answer given:\n" + answers
        if not answers:
            return {"asked": True, "restart": False}
        return {**FRESH, "asked": True, "restart": True, "pages": self._with_page(state, "client's answers", answers)}

    def after_ask(self, state):
        return "case_record" if state.get("restart") else "draft"

    @staticmethod
    def _with_page(state, source, text):
        number = sum(p["source"] == source for p in state["pages"]) + 1
        return [*state["pages"], {"source": source, "page": number, "text": text, "ocr": False}]

    def draft(self, state):
        corrections, instruction = state.get("corrections"), state.get("instruction")
        return {"drafted": agents.draft(self.team, state["record"], state["evidence"], state["reconciled"],
                                        state.get("document") or "research memo", corrections,
                                        state.get("drafted") if corrections or instruction else None, instruction)}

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
        return {"result": {
            "id": hashlib.sha256((created + record["summary"]).encode()).hexdigest()[:10], "created": created,
            "document": state.get("document") or "research memo", "record": record,
            "issue_discovery": state["issue_discovery"], "evidence": state["evidence"],
            "analysis": {"specialists": state["work"], "manager": reconciled},
            "verification": {"attempts": state["attempts"], "outcomes": check["outcomes"], "conflicts": check["conflicts"]},
            "memo": release(state["drafted"], check["outcomes"]),
            "client_questions": self._questions(state),
            "components": self.pipeline.components(), "notices": list(getattr(self.pipeline, "notices", [])),
            "llm": self.models.describe(),
        }}

    # ------------------------------------------------------------------ a later message on the same case
    def entry(self, state):
        return "follow_up" if state.get("message") and state.get("result") else "read_inputs"

    def follow_up(self, state):
        """Work out what the lawyer's message asks for and set the state up for it."""
        from .review import record_feedback
        message, result = state["message"], state["result"]
        asked = agents.route(self.team, state["record"], result["memo"], message)
        kind = asked["kind"]
        update = {"message": None, "route": kind, "reply": asked["reply"]}
        if kind == "new_fact" and asked["fact"].strip():
            update.update(FRESH, pages=self._with_page(state, "lawyer's message", asked["fact"].strip()))
        elif kind == "new_question" and asked["hypothesis"].strip():
            evidence = copy.deepcopy(state["evidence"])
            self._search(evidence, state["record"], asked["hypothesis"], asked["question"], "lawyer's follow-up")
            if len(evidence["issues"]) > len(state["evidence"]["issues"]):
                update.update(FRESH, evidence=evidence)
            else:
                update.update(route="other", reply="That question is already part of this case's research.")
        elif kind == "redraft" and (asked["instruction"].strip() or asked["document"].strip()):
            update.update(FRESH, document=asked["document"].strip() or state.get("document") or "research memo",
                          instruction=asked["instruction"].strip() or f"Write it as a {asked['document'].strip()}.")
        elif kind == "feedback":
            note, target = asked["note"].strip() or message, asked["target"].strip() or None
            try:
                record_feedback(result, asked["feedback_kind"], note, target, path=self.feedback_path)
            except ValueError:          # the target named is not in this report: keep the correction without it
                record_feedback(result, asked["feedback_kind"], note, None, path=self.feedback_path)
        else:
            update["route"] = "other"
        return update

    def after_follow_up(self, state):
        return {"new_fact": "case_record", "new_question": list(SPECIALISTS.values()), "redraft": "draft"}.get(state["route"], END)

    # ------------------------------------------------------------------ run a case, as events
    def _config(self, thread_id):
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 60 + 10 * (self.research_rounds + self.verify_retries)}

    def _events(self, payload, thread_id, raise_errors=False):
        from .llm import LLMError
        yield {"type": "run_started", "thread_id": thread_id}
        status, failed_at = "done", None
        try:
            for mode, chunk in self.graph.stream(payload, self._config(thread_id), stream_mode=["tasks", "updates"]):
                if mode == "updates":
                    for paused in chunk.get("__interrupt__", ()):
                        status = "waiting"
                        yield {"type": "question", "thread_id": thread_id, "questions": paused.value["questions"]}
                    continue
                stage = chunk["name"]
                if "input" in chunk:
                    yield {"type": "stage_started", "thread_id": thread_id, "stage": stage, "label": events.label(stage)}
                elif chunk.get("error"):
                    failed_at = stage
                elif not chunk.get("interrupts"):
                    update = chunk.get("result") or {}
                    yield {"type": "stage_finished", "thread_id": thread_id, "stage": stage, "label": events.label(stage),
                           "summary": events.summary(stage, update)}
                    if stage == "report":
                        yield {"type": "report", "thread_id": thread_id, "result": update["result"]}
                    if stage == "follow_up":
                        yield {"type": "reply", "thread_id": thread_id, "text": update["reply"]}
        except (LLMError, ValueError) as error:
            if raise_errors:
                raise
            status = "failed"
            yield {"type": "failed", "thread_id": thread_id, "stage": failed_at, "message": str(error)}
        yield {"type": "run_finished", "thread_id": thread_id, "status": status}

    def start(self, files=(), text=None, objective=None, jurisdiction=None, procedural_stage=None, document="research memo",
              ask=False, thread_id=None, raise_errors=False):
        """Begin a case. Yields events; the first carries the thread id that names the case from then on."""
        thread_id = thread_id or datetime.now(timezone.utc).strftime("case-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        case = {"files": [str(f) for f in files], "text": text, "objective": objective, "jurisdiction": jurisdiction,
                "procedural_stage": procedural_stage, "document": document, "ask": ask}
        return self._events(case, thread_id, raise_errors)

    def answer(self, thread_id, answers, raise_errors=False):
        """Continue a case that is waiting on a question. `answers` is free text, a list in the questions'
        order, or a dict of question to answer. Empty answers continue without the facts."""
        if self.snapshot(thread_id)["status"] != "waiting":
            raise ValueError(f"Case {thread_id} is not waiting for an answer.")
        return self._events(Command(resume=answers), thread_id, raise_errors)

    def message(self, thread_id, text, raise_errors=False):
        """Send a follow-up message on a reported case: a new fact, a new question, a redraft or a correction."""
        if self.snapshot(thread_id)["status"] != "done":
            raise ValueError(f"Case {thread_id} has no finished report to follow up on.")
        if not text or not text.strip():
            raise ValueError("The message is empty.")
        return self._events({"message": text.strip()}, thread_id, raise_errors)

    def retry(self, thread_id, raise_errors=False):
        """Run a failed case again from the step that failed."""
        if self.snapshot(thread_id)["status"] != "stopped":
            raise ValueError(f"Case {thread_id} has no failed step to retry.")
        return self._events(None, thread_id, raise_errors)

    def snapshot(self, thread_id):
        """Where a case stands: new, waiting (for an answer), stopped (a step failed) or done."""
        state = self.graph.get_state(self._config(thread_id))
        values = state.values or {}
        questions = [q for task in state.tasks for paused in task.interrupts for q in paused.value["questions"]]
        status = "new" if not values else "waiting" if questions else "stopped" if state.next else "done"
        return {"thread_id": thread_id, "status": status, "questions": questions, "next": list(state.next),
                "summary": (values.get("record") or {}).get("summary"), "result": values.get("result")}

    def cases(self):
        """Every saved case, newest first by id, without its report."""
        ids = sorted({c.config["configurable"]["thread_id"] for c in self.checkpointer.list(None)}, reverse=True)
        return [{k: v for k, v in self.snapshot(i).items() if k != "result"} for i in ids]

    def run(self, files=(), text=None, objective=None, jurisdiction=None, procedural_stage=None, document="research memo",
            thread_id=None, clarify=None):
        """Run one case to its report and return the result. `clarify(questions)` answers the client
        questions when given; without it the case does not pause. Errors are raised."""
        stream = self.start(files, text, objective, jurisdiction, procedural_stage, document, ask=clarify is not None,
                            thread_id=thread_id, raise_errors=True)
        return self._drain(stream, clarify)

    def _drain(self, stream, clarify=None):
        """Follow a stream of events to its end, reporting progress. Returns the report, if one was produced."""
        result = None
        while stream is not None:
            following = None
            for event in stream:
                if event["type"] == "stage_finished":
                    self.progress(event["label"])
                elif event["type"] == "report":
                    result = event["result"]
                elif event["type"] == "question":
                    following = self.answer(event["thread_id"], clarify(event["questions"]) if clarify else "", raise_errors=True)
            stream = following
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
    parser.add_argument("--ask", action="store_true", help="pause and ask here in the terminal when facts are missing")
    parser.add_argument("--case", help="the id of a saved case, with --message")
    parser.add_argument("--message", help="a follow-up on a saved case: a new fact, a new question, a redraft or a correction")
    parser.add_argument("--cases", action="store_true", help="list the saved cases and stop")
    parser.add_argument("--out", type=Path, help="write the report here instead of printing it")
    parser.add_argument("--json", type=Path, help="also save the full result; lawyer feedback is recorded against it")
    parser.add_argument("--graph", action="store_true", help="print the graph as a Mermaid diagram and stop")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.graph:
        print(mermaid())
        return
    if bool(args.case) != bool(args.message):
        parser.error("--case and --message go together")

    def clarify(questions):
        print("\nThe case needs these facts. Answer in one go, or press Enter to continue without them:", file=sys.stderr)
        for question in questions:
            print(f"  - {question}", file=sys.stderr)
        return input("> ")

    try:
        system = LegalSystem.load(progress=lambda message: print(f"- {message}", file=sys.stderr, flush=True))
        if args.cases:
            for case in system.cases():
                print(f"{case['thread_id']}  {case['status']:8s} {(case['summary'] or '')[:90]}")
            return
        if args.message:
            replies = []
            stream = (e for e in system.message(args.case, args.message, raise_errors=True)
                      if e["type"] != "reply" or replies.append(e["text"]) or True)
            result = system._drain(stream)
            print("\n".join(replies), file=sys.stderr)
        else:
            text = args.text_file.read_text(encoding="utf-8") if args.text_file else args.text
            stream = system.start(args.file, text, args.objective, args.jurisdiction, args.procedural_stage, args.document,
                                  ask=args.ask, raise_errors=True)
            first = next(stream)
            print(f"Case {first['thread_id']}", file=sys.stderr)
            result = system._drain(stream, clarify if args.ask else None)
    except (LLMError, ValueError) as error:
        sys.exit(str(error))
    if result is None:
        return
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report = markdown(result)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    else:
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
