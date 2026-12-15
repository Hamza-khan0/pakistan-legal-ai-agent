"""The stages around the evidence pipeline: intake, agents, verification and review.

The LangGraph graph and the LangChain chains are the real ones. Only the model at the end of each
chain is scripted.
"""
import json
import re

import jsonschema
import pytest
import torch

pytest.importorskip("langgraph")
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from legal_ai import agents, review
from legal_ai.contracts import Draft, add_evidence
from legal_ai.intake import build_case_record, quoted_in, read_inputs, recorder
from legal_ai.llm import LLMError, Models
from legal_ai.models.model1 import IssueFinder
from legal_ai.models.model2 import Reranker
from legal_ai.models.model3 import StandInGate, SufficiencyGate
from legal_ai.pipeline import Pipeline
from legal_ai.system import LegalSystem
from legal_ai.verify import check_citations, gate, release

STATEMENT = ("My brother Aslam sold our late father's house in Lahore to a neighbour in March 2021 using a power "
             "of attorney that I never signed. I learned of the sale deed last month. He says I agreed orally.")


class ScriptedModels:
    """Stands in for llm.Models: answers each agent from a handler named after the first word of its
    label, and checks the answer against the agent's schema."""

    def __init__(self, **handlers):
        self.handlers, self.calls = handlers, []

    def structured(self, role, label, schema):
        key = label.split()[0]

        def run(prompt):
            system, human = prompt.to_messages()
            self.calls.append(key)
            answer = self.handlers[key](system.content, human.content)
            jsonschema.validate(answer, schema)
            return json.loads(json.dumps(answer))

        return RunnableLambda(run, name=label)

    def describe(self):
        return {"models": {"all": "scripted"}, "effort": None, "usage": {}}


def authorities_in(context):
    """(id, opening words of the text) for each authority the agents were shown."""
    return [(i, t[:40]) for i, t in re.findall(r"^id: (.+)\ncitation: .+\ntext: (.+)$", context, flags=re.M)]


def record_answer(context, task):
    return {
        "summary": "The client alleges his brother sold their late father's house in Lahore under a forged power of attorney.",
        "objective": "", "jurisdiction": "Punjab", "procedural_stage": "",
        "goals": ["Set the sale aside"],
        "facts": [
            {"id": "F1", "statement": "The brother sold the house in March 2021.", "status": "alleged",
             "source": "statement", "page": 1, "quote": "sold our late father's house in Lahore"},
            {"id": "F2", "statement": "The client signed the power of attorney.", "status": "disputed",
             "source": "statement", "page": 1, "quote": "he signed it before a notary"},
            {"id": "F3", "statement": "Date the client learned of the sale deed.", "status": "missing",
             "source": "", "page": 0, "quote": ""},
        ],
        "timeline": [{"date": "March 2021", "event": "Sale of the house", "fact_ids": ["F1"]}],
    }


def plan_answer(context, task):
    return {"issues": [{"question": "Can the sale deed be cancelled?", "hypothesis": "The sale deed is liable to be cancelled.",
                        "reason": "The client denies signing the power of attorney."}]}


def findings_answer(context, task):
    authority, words = authorities_in(context)[0]
    return {"findings": [{"issue": "Can the sale deed be cancelled?", "point": "The provision bears on the claim.",
                          "reasoning": "Its text addresses the point.", "citations": [{"authority_id": authority, "quote": words}],
                          "fact_ids": ["F1"], "confidence": "medium"}],
            "gaps": [{"kind": "fact", "description": "When the client learned of the sale.", "search_hypothesis": ""}]}


def positions_answer(requests=()):
    def answer(context, task):
        authority, words = authorities_in(context)[0]
        return {"positions": [{"issue": "Can the sale deed be cancelled?", "position": "Arguable.", "reasoning": "On the text.",
                               "citations": [{"authority_id": authority, "quote": words}], "fact_ids": ["F1"],
                               "strength": "arguable", "disagreement": "", "depends_on": ["F3"]}],
                "research_requests": [{"question": h, "hypothesis": h, "reason": "needed"} for h in requests]
                                     if "Do not request further research" not in task else [],
                "client_questions": ["When did you learn of the sale deed?"]}
    return answer


def draft_answer(misquote_first=False, uncited=False):
    """A two-paragraph memo. With `misquote_first`, the first attempt quotes words the authority does not contain."""
    def answer(context, task):
        authority, words = authorities_in(context)[0]
        quote = "words that appear nowhere in the provision" if misquote_first and "Previous draft" not in task else words
        law = {"id": "P1", "kind": "law", "text": "The provision governs the claim.",
               "citations": [] if uncited else [{"authority_id": authority, "quote": quote}], "fact_ids": []}
        caveat = {"id": "P2", "kind": "caveat", "text": "The advice depends on when the client learned of the sale.",
                  "citations": [], "fact_ids": ["F3"]}
        return {"title": "Memo", "question_presented": "Can the sale deed be cancelled?",
                "sections": [{"heading": "Analysis", "paragraphs": [law]},
                             {"heading": "What depends on missing facts or authority", "paragraphs": [caveat]}]}
    return answer


def verdicts_answer(**overrides):
    def answer(context, task):
        ids = re.findall(r"^(P\d+) \(", task, flags=re.M)
        base = {"verdict": "supported", "problem": "none", "note": "", "search_hypothesis": ""}
        return {"paragraphs": [{"id": i, **base, **overrides.get(i, {})} for i in ids], "conflicts": []}
    return answer


@pytest.fixture(scope="module")
def pipeline(library, model2_bundle):
    return Pipeline(library, Reranker(model2_bundle, run_on=torch.device("cpu")), StandInGate())


def system_with(pipeline, **handlers):
    script = {"case": record_answer, "plan": plan_answer, "manager": positions_answer(),
              "drafting": draft_answer(), "verification": verdicts_answer(),
              **{role: findings_answer for role in agents.ROLES}, **handlers}
    models = ScriptedModels(**script)
    return LegalSystem(pipeline, models), models


# ---------------------------------------------------------------- intake
def test_quotations_match_despite_line_breaks_and_curly_quotes():
    assert quoted_in("the  father’s\nhouse", "He sold the father's house in Lahore.")
    assert not quoted_in("the mother's house", "He sold the father's house in Lahore.")
    assert not quoted_in("  ", "anything")


def test_pdf_pages_keep_their_numbers(tmp_path):
    import fitz
    path = tmp_path / "notice.pdf"
    with fitz.open() as document:
        for words in ("Legal notice dated 4 May 2024 demanding possession of the house.", "Reply denying the claim in full."):
            document.new_page().insert_text((72, 72), words)
        document.save(path)
    pages = read_inputs([path], text="The client's account.")
    assert [(p.source, p.page) for p in pages] == [("statement", 1), ("notice.pdf", 1), ("notice.pdf", 2)]
    assert "demanding possession" in pages[1].text and not pages[1].ocr
    with pytest.raises(ValueError, match="Unsupported input"):
        read_inputs([tmp_path / "sheet.xlsx"])
    with pytest.raises(ValueError, match="needs a statement"):
        read_inputs(text="  ")


def test_a_scanned_page_is_read_by_ocr(tmp_path):
    import fitz
    pytesseract = pytest.importorskip("pytesseract")
    try:
        pytesseract.get_tesseract_version()
    except Exception:
        pytest.skip("Tesseract OCR is not installed")
    with fitz.open() as typed:
        typed.new_page().insert_text((72, 100), "Possession was handed over on 4 May 2024.", fontsize=20)
        picture = typed[0].get_pixmap(dpi=150)
    path = tmp_path / "scan.pdf"
    with fitz.open() as scan:                       # a page that is only a picture of the words
        page = scan.new_page()
        page.insert_image(page.rect, pixmap=picture)
        scan.save(path)
    (page,) = read_inputs([path])
    assert page.ocr and "Possession was handed over" in page.text


def test_a_fact_whose_quotation_is_not_in_the_inputs_is_marked():
    record = build_case_record(recorder(ScriptedModels(case=record_answer)), read_inputs(text=STATEMENT),
                               objective="Recover the house")
    checked = {f["id"]: f["source_verified"] for f in record["facts"]}
    assert checked == {"F1": True, "F2": False, "F3": None}
    assert record["objective"] == "Recover the house" and record["jurisdiction"] == "Punjab"
    assert "[its quotation was not found in the inputs]" in agents.render_record(record)


# ---------------------------------------------------------------- verification
EVIDENCE = {"issues": [], "authorities": {"statute:sra:39": {
    "citation": "Specific Relief Act, 1877, s. 39", "url": None, "page": 12,
    "text": "Any person against whom a written instrument is void or voidable may sue to have it adjudged void."}}}
RECORD = {"facts": [{"id": "F1", "statement": "x", "status": "alleged"}]}


def memo(*paragraphs):
    return {"title": "Memo", "question_presented": "Q", "sections": [{"heading": "Analysis", "paragraphs": [
        {"id": f"P{n}", "fact_ids": [], "citations": [], "text": f"Paragraph {n}.", **p} for n, p in enumerate(paragraphs, 1)]}]}


def test_citations_are_checked_against_the_package_and_the_record():
    good = {"authority_id": "statute:sra:39", "quote": "may sue to have it adjudged void"}
    document = memo(
        {"kind": "law", "citations": [good], "fact_ids": ["F1"]},
        {"kind": "law", "citations": [{"authority_id": "statute:sra:39", "quote": "shall be cancelled on demand"}]},
        {"kind": "law", "citations": [{"authority_id": "PLD 2001 SC 1", "quote": "anything"}]},
        {"kind": "application"},
        {"kind": "fact", "fact_ids": ["F9"]},
        {"kind": "caveat"})
    found = check_citations(document, EVIDENCE, RECORD)
    assert found["P1"] == [] and found["P6"] == []
    assert "not in its text" in found["P2"][0]["note"]
    assert "not in the evidence package" in found["P3"][0]["note"]
    assert found["P4"][0]["problem"] == "evidence_gap"
    assert "F9" in found["P5"][0]["note"]


def test_the_gate_passes_qualifies_or_fails_each_paragraph():
    document = memo({"kind": "law"}, {"kind": "law"}, {"kind": "law"}, {"kind": "law"})
    verdict = lambda v, problem="none", note="": {"verdict": v, "problem": problem, "note": note, "search_hypothesis": "The deed is void."}
    outcomes = gate(document, {"P1": [], "P2": [], "P3": [], "P4": [{"problem": "drafting_error", "note": "misquoted"}]},
                    {"P1": verdict("supported"), "P2": verdict("partly_supported", "fact_gap", "the date is unknown"),
                     "P4": verdict("supported")})
    assert [outcomes[f"P{n}"]["outcome"] for n in (1, 2, 3, 4)] == ["pass", "qualify", "fail", "fail"]
    assert "no verdict" in outcomes["P3"]["reasons"][0]
    released = release(document, outcomes)
    assert released["status"] == "released with qualifications"
    assert [p["id"] for p in released["sections"][0]["paragraphs"]] == ["P1", "P2"]
    assert released["sections"][0]["paragraphs"][1]["qualification"] == "the date is unknown"
    assert [w["id"] for w in released["withheld"]] == ["P3", "P4"]


def test_nothing_is_released_when_no_legal_point_passes():
    document = memo({"kind": "law"}, {"kind": "caveat"})
    outcomes = gate(document, {}, {"P1": {"verdict": "unsupported", "problem": "reasoning_error", "note": "does not follow",
                                         "search_hypothesis": ""},
                                  "P2": {"verdict": "supported", "problem": "none", "note": "", "search_hypothesis": ""}})
    assert release(document, outcomes)["status"].startswith("withheld")


def test_repeated_ids_cannot_overwrite_a_failed_citation():
    citation = {"authority_id": "statute:sra:39", "quote": "may sue"}
    raw = memo({"kind": "law"}, {"kind": "law", "id": "P1", "citations": [citation]})
    with pytest.raises(ValueError, match="duplicate paragraph"):
        check_citations(raw, EVIDENCE, RECORD)
    document = Draft.model_validate(raw).numbered()
    rules = check_citations(document, EVIDENCE, RECORD)
    verdicts = {key: {"verdict": "supported", "problem": "none"} for key in rules}
    report = release(document, gate(document, rules, verdicts))
    assert [p["id"] for p in report["withheld"]] == ["P1"]
    assert report["sections"][0]["paragraphs"][0]["id"] == "P2"
    with pytest.raises(ValueError, match="verification outcome"):
        release(document, {"P1": {"outcome": "pass"}})


@pytest.mark.parametrize("bad", ["duplicate", "unknown", "contradiction"])
def test_invalid_verifier_stops_before_report(pipeline, bad):
    def malformed(context, task):
        result = verdicts_answer()(context, task)
        first, second = result["paragraphs"]
        if bad == "contradiction":
            first["problem"] = "fact_gap"
        else:
            second["id"] = first["id"] if bad == "duplicate" else "P99"
        return result

    system, _ = system_with(pipeline, verification=malformed)
    events = list(system.start(text=STATEMENT))
    assert any(event["type"] == "failed" for event in events)
    assert not any(event["type"] == "report" for event in events)


@pytest.mark.parametrize("bad", ["duplicate", "timeline"])
def test_fact_ids_are_unambiguous(bad):
    def malformed(context, task):
        record = record_answer(context, task)
        if bad == "duplicate":
            record["facts"][1]["id"] = "F1"
        else:
            record["timeline"][0]["fact_ids"] = ["F404"]
        return record

    with pytest.raises(ValueError, match="fact"):
        build_case_record(recorder(ScriptedModels(case=malformed)), read_inputs(text=STATEMENT))


def test_source_and_reference_integrity(tmp_path):
    path = tmp_path / "note.txt"
    path.write_text("First source", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate source"):
        read_inputs([path, path])
    document = memo({"kind": "fact", "fact_ids": ["F1"]}, {"kind": "fact"})
    facts = {"facts": [{**RECORD["facts"][0], "source_verified": False}]}
    assert all(check_citations(document, EVIDENCE, facts).values())


def test_assessments_remain_issue_specific_and_sources_are_consistent(pipeline):
    import copy
    from legal_ai.issues import Issue
    result = pipeline.run_issue(STATEMENT, Issue("Test claim", "Test question"))
    evidence = {"issues": [], "authorities": {}}
    package = result["final"]["package"]
    active = next(group for group in ("supporting", "neutral", "adverse") if package[group])
    item = package[active].pop()
    package["excluded"].append(item)
    key = item["authority_id"]
    add_evidence(evidence, result, "first")
    assert evidence["issues"][0]["assessment"] == result["final"]
    assert key not in evidence["issues"][0]["authorities"]
    assert f"id: {key}\n" not in agents.render_evidence(evidence)
    document = memo({"kind": "law", "citations": [{"authority_id": key, "quote": item["passage"]}]})
    assert "excluded" in check_citations(document, evidence, RECORD)["P1"][0]["note"]
    other = copy.deepcopy(result)
    groups = other["final"]["package"]
    groups[active].append(groups["excluded"].pop())
    assert add_evidence(evidence, other, "second")
    assert not check_citations(document, evidence, RECORD)["P1"]
    assert evidence["issues"][0]["assessment"]["package"]["excluded"]
    conflict = copy.deepcopy(other)
    conflict["final"]["package"][active][-1]["passage"] = "Changed text"
    before = copy.deepcopy(evidence)
    with pytest.raises(ValueError, match="Conflicting source"):
        add_evidence(evidence, conflict, "third")
    assert evidence == before


# ---------------------------------------------------------------- the whole system
def test_a_case_runs_from_statement_to_report(pipeline, tmp_path):
    system, llm = system_with(pipeline)
    result = system.run(text=STATEMENT, objective="Recover the house")
    assert llm.calls[:2] == ["case", "plan"] and llm.calls[7:] == ["manager", "drafting", "verification"]
    assert sorted(llm.calls[2:7]) == sorted(agents.ROLES)               # the five specialists run side by side
    (issue,) = result["evidence"]["issues"]
    assert issue["origin"] == "manager's research plan" and len(issue["authorities"]) == 6
    assert result["memo"]["status"] == "released" and not result["memo"]["withheld"]
    assert "When did you learn of the sale deed?" in result["client_questions"]
    assert "Date the client learned of the sale deed." in result["client_questions"]
    text = review.markdown(result)
    cited = result["memo"]["sections"][0]["paragraphs"][0]["citations"][0]
    assert result["evidence"]["authorities"][cited["authority_id"]]["citation"] in text
    assert "(retrieved, not cited)" in text and "quotation not found in the inputs" in text
    json.dumps(result)        # the saved result must be plain JSON

    saved = tmp_path / "feedback.jsonl"
    entry = review.record_feedback(result, "citation_error", "The section does not say this.", "P1", "A. Khan", saved)
    assert entry["refers_to"]["text"] == "The provision governs the claim." and entry["review_status"] == "unreviewed"
    review.record_feedback(result, "missed_issue", "Limitation was not considered.", path=saved)
    assert [e["kind"] for e in review.read_feedback(saved)] == ["citation_error", "missed_issue"]
    with pytest.raises(ValueError, match="not a paragraph or authority"):
        review.record_feedback(result, "citation_error", "x", "P99", path=saved)


def test_issue_discovery_and_the_sufficiency_gate_feed_the_agents(library, model1_bundle, model2_bundle, model3_bundle):
    cpu = torch.device("cpu")
    full = Pipeline(library, Reranker(model2_bundle, run_on=cpu), SufficiencyGate(model3_bundle, run_on=cpu),
                    IssueFinder(model1_bundle, run_on=cpu), issue_limit=2)
    system, _ = system_with(full, plan=lambda context, task: {"issues": []})
    result = system.run(text=STATEMENT, jurisdiction="Punjab")
    issues = result["evidence"]["issues"]
    assert 1 <= len(issues) <= 2 and {i["origin"] for i in issues} == {"issue-discovery model"}
    assert {i["status"] for i in issues} == {"unchecked"}            # this gate has not passed its deployed check
    assert set(result["issue_discovery"]) >= {"implicit_issues", "missing_facts"}
    assert "evidence-sufficiency model is advisory" in review.markdown(result)
    assert not any(q.startswith("Which facts establish") for q in result["client_questions"])


def test_a_misquoted_citation_sends_the_draft_back(pipeline):
    system, llm = system_with(pipeline, drafting=draft_answer(misquote_first=True))
    result = system.run(text=STATEMENT)
    assert llm.calls.count("drafting") == 2 and llm.calls.count("verification") == 2
    assert [a["failed"] for a in result["verification"]["attempts"]] == [1, 0]
    assert result["memo"]["status"] == "released"


def test_an_evidence_gap_sends_the_system_back_to_the_library(pipeline):
    gap = {"P1": {"verdict": "unsupported", "problem": "evidence_gap", "note": "no authority on limitation",
                  "search_hypothesis": "The suit is within the period of limitation."}}
    system, llm = system_with(pipeline, verification=verdicts_answer(**gap))
    result = system.run(text=STATEMENT)
    origins = [i["origin"] for i in result["evidence"]["issues"]]
    assert origins == ["manager's research plan", "verification"]       # searched once, not once per retry
    assert llm.calls.count("verification") == 3                          # the first check and two retries
    assert result["memo"]["status"].startswith("withheld")
    assert result["memo"]["withheld"][0]["reasons"] == ["no authority on limitation"]
    assert "Withheld by verification" in review.markdown(result)


def test_the_manager_can_ask_for_targeted_research_once(pipeline, monkeypatch):
    # Make the second query supply fresh authorities independently of model scores.
    search = pipeline.library.search
    def distinct_results(text, **options):
        results = search(text, **options)
        return results[:6] if "cancelled" in text else results[6:12]

    monkeypatch.setattr(pipeline.library, "search", distinct_results)
    system, llm = system_with(pipeline, manager=positions_answer(requests=["The power of attorney is forged."]))
    result = system.run(text=STATEMENT)
    assert [i["origin"] for i in result["evidence"]["issues"]] == ["manager's research plan", "manager's targeted research"]
    assert llm.calls.count("manager") == 2 and llm.calls.count("research") == 2     # the specialists ran again on the new evidence


def test_a_point_of_law_without_authority_is_withheld(pipeline):
    system, _ = system_with(pipeline, drafting=draft_answer(uncited=True))
    result = system.run(text=STATEMENT)
    assert result["memo"]["status"].startswith("withheld")
    assert "without citing an authority" in result["memo"]["withheld"][0]["reasons"][0]


def test_a_case_with_no_research_question_stops_with_a_reason(pipeline):
    system, _ = system_with(pipeline, plan=lambda context, task: {"issues": []})
    with pytest.raises(ValueError, match="No research question"):
        system.run(text=STATEMENT)


def test_the_graph_has_every_stage_and_return_path(pipeline):
    system, _ = system_with(pipeline)
    drawing = system.graph.get_graph().draw_mermaid()
    for edge in ("plan_research --> opposing_specialist", "opposing_specialist --> reconcile",
                 "reconcile -.-> targeted_research", "targeted_research -.-> research_specialist",
                 "verify -.-> return_to_evidence", "return_to_evidence --> draft", "verify -.-> draft", "verify -.-> report",
                 "__start__ -.-> follow_up", "follow_up -.-> case_record", "follow_up -.-> draft",
                 "reconcile -.-> ask_client", "ask_client -.-> case_record", "ask_client -.-> draft"):
        assert edge in drawing


# ---------------------------------------------------------------- a case as a conversation
def follow(kind, **fields):
    blank = {"kind": kind, "fact": "", "question": "", "hypothesis": "", "document": "", "instruction": "",
             "feedback_kind": "other", "target": "", "note": "", "reply": f"Understood as {kind}."}
    return lambda context, task: {**blank, **fields}


def types(stream):
    return [(e["type"], e.get("stage")) for e in stream]


def thread_of(stream):
    listed = list(stream)
    return listed[0]["thread_id"], listed


def test_a_case_emits_events_an_interface_can_render(pipeline):
    system, _ = system_with(pipeline)
    thread, listed = thread_of(system.start(text=STATEMENT))
    kinds = [e["type"] for e in listed]
    assert kinds[0] == "run_started" and kinds[-2:] == ["report", "run_finished"] and listed[-1]["status"] == "done"
    assert all(e["thread_id"] == thread for e in listed)
    started = [e["stage"] for e in listed if e["type"] == "stage_started"]
    finished = {e["stage"]: e for e in listed if e["type"] == "stage_finished"}
    assert started[:4] == ["read_inputs", "case_record", "find_evidence", "plan_research"] and set(started) == set(finished)
    assert finished["case_record"]["summary"] == {"facts": 3, "documented": 0, "alleged": 1, "disputed": 1, "missing": 1,
                                                  "unverified_quotations": 1}
    assert finished["opposing_specialist"]["label"] == "Opposing counsel at work"
    assert finished["opposing_specialist"]["summary"] == {"findings": 1, "gaps": 1}
    assert finished["verify"]["summary"] == {"attempt": 1, "passed": 2, "qualified": 0, "failed": 0}
    assert finished["report"]["summary"] == {"status": "released", "withheld": 0}
    json.dumps(listed)                                        # events are plain JSON
    assert system.snapshot(thread)["status"] == "done" and system.snapshot("no-such-case")["status"] == "new"


def test_a_case_pauses_for_the_client_and_reruns_with_the_answer(pipeline):
    seen = []

    def record(context, task):
        seen.append(context)
        return record_answer(context, task)

    system, llm = system_with(pipeline, case=record)
    thread, listed = thread_of(system.start(text=STATEMENT, ask=True))
    assert listed[-1]["status"] == "waiting" and "drafting" not in llm.calls
    (question,) = [e for e in listed if e["type"] == "question"]
    assert question["questions"] == ["When did you learn of the sale deed?", "Date the client learned of the sale deed."]
    assert system.snapshot(thread)["questions"] == question["questions"]
    with pytest.raises(ValueError, match="no finished report"):
        system.message(thread, "anything")

    after = list(system.answer(thread, ["Last month.", "On 4 May 2024, from the patwari."]))
    assert after[-1]["status"] == "done" and not [e for e in after if e["type"] == "question"]     # asked only once
    assert "=== client's answers, page 1 ===" in seen[1] and "On 4 May 2024, from the patwari." in seen[1]
    assert llm.calls.count("case") == 2 and llm.calls.count("drafting") == 1
    with pytest.raises(ValueError, match="not waiting"):
        system.answer(thread, "again")


def test_an_empty_answer_continues_without_the_facts(pipeline):
    system, llm = system_with(pipeline)
    thread, _ = thread_of(system.start(text=STATEMENT, ask=True))
    after = list(system.answer(thread, "  "))
    assert after[-1]["status"] == "done" and llm.calls.count("case") == 1
    assert system.snapshot(thread)["result"]["memo"]["status"] == "released"


def test_question_and_report_events_follow_checkpoint_flush(pipeline, monkeypatch):
    system, _ = system_with(pipeline)
    stream = system.graph.stream
    flushed = []

    def tracked_stream(*args, **kwargs):
        yield from stream(*args, **kwargs)
        flushed.append(True)

    monkeypatch.setattr(system.graph, "stream", tracked_stream)
    for event in system.start(text=STATEMENT, ask=True):
        if event["type"] == "question":
            assert len(flushed) == 1
            assert system.snapshot(event["thread_id"])["status"] == "waiting"
            for resumed in system.answer(event["thread_id"], "In May"):
                if resumed["type"] == "report":
                    assert len(flushed) == 2
                    assert system.snapshot(event["thread_id"])["status"] == "done"
    assert len(flushed) == 2


def test_run_answers_the_questions_through_a_callback(pipeline):
    system, llm = system_with(pipeline)
    asked = []
    result = system.run(text=STATEMENT, clarify=lambda questions: asked.append(questions) or "In May 2024.")
    assert len(asked) == 1 and result["memo"]["status"] == "released" and llm.calls.count("case") == 2


@pytest.mark.parametrize("answer, reran, again", [
    (follow("new_fact", fact="The neighbour knew of the dispute before buying."), ["case", "plan", "manager", "drafting", "verification"], "case"),
    (follow("new_question", question="Is the suit in time?", hypothesis="The suit is within limitation."), ["manager", "drafting", "verification"], "analysis"),
    (follow("redraft", document="legal notice", instruction="Address it to the buyer."), ["drafting", "verification"], "drafting"),
])
def test_a_follow_up_reruns_only_what_it_needs(pipeline, answer, reran, again):
    system, llm = system_with(pipeline, **{"follow-up": answer})
    thread, _ = thread_of(system.start(text=STATEMENT))
    before = len(llm.calls)
    after = list(system.message(thread, "A follow-up from the lawyer."))
    calls = llm.calls[before:]
    assert calls[0] == "follow-up" and [c for c in calls if c in reran] == reran and again in calls
    assert ("case" in calls) == ("case" in reran) and ("analysis" in calls) == (again != "drafting")
    assert [e["type"] for e in after if e["type"] in ("reply", "report")] == ["reply", "report"]
    assert after[-1]["status"] == "done"
    result = system.snapshot(thread)["result"]
    assert result["verification"]["attempts"] == [{"attempt": 1, "passed": 2, "qualified": 0, "failed": 0}]   # counted afresh


def test_follow_ups_carry_their_content_into_the_case(pipeline):
    tasks = []
    drafting = lambda context, task: tasks.append(task) or draft_answer()(context, task)
    system, _ = system_with(pipeline, drafting=drafting,
                            **{"follow-up": follow("redraft", document="legal notice", instruction="Address it to the buyer.")})
    thread, _ = thread_of(system.start(text=STATEMENT))
    list(system.message(thread, "Make it a legal notice to the buyer."))
    assert "Write a legal notice" in tasks[1] and "Address it to the buyer." in tasks[1] and "Last draft:" in tasks[1]
    assert system.snapshot(thread)["result"]["document"] == "legal notice"

    system, _ = system_with(pipeline, **{"follow-up": follow("new_question", question="Is the suit in time?",
                                                             hypothesis="The suit is within limitation.")})
    thread, _ = thread_of(system.start(text=STATEMENT))
    list(system.message(thread, "Also look at limitation."))
    assert [i["origin"] for i in system.snapshot(thread)["result"]["evidence"]["issues"]] == ["manager's research plan", "lawyer's follow-up"]
    after = list(system.message(thread, "Also look at limitation."))                 # the same question again
    assert [e["text"] for e in after if e["type"] == "reply"] == ["That question is already part of this case's research."]
    assert not [e for e in after if e["type"] == "report"]


def test_a_correction_in_chat_is_recorded_as_feedback(pipeline, tmp_path):
    system, llm = system_with(pipeline, **{"follow-up": follow("feedback", feedback_kind="citation_error", target="P1",
                                                               note="The section does not say this.")})
    system.feedback_path = tmp_path / "feedback.jsonl"
    thread, _ = thread_of(system.start(text=STATEMENT))
    before = len(llm.calls)
    after = list(system.message(thread, "P1 misstates the section."))
    assert llm.calls[before:] == ["follow-up"] and [e["type"] for e in after] == [
        "run_started", "stage_started", "stage_finished", "reply", "run_finished"]
    (entry,) = review.read_feedback(system.feedback_path)
    assert entry["kind"] == "citation_error" and entry["target"] == "P1" and entry["report_id"] == system.snapshot(thread)["result"]["id"]


def test_a_failed_step_can_be_retried_from_where_it_stopped(pipeline):
    failures = [LLMError("The drafting agent step failed: rate limited")]

    def drafting(context, task):
        if failures:
            raise failures.pop()
        return draft_answer()(context, task)

    system, llm = system_with(pipeline, drafting=drafting)
    thread, listed = thread_of(system.start(text=STATEMENT))
    assert listed[-2]["type"] == "failed" and "rate limited" in listed[-2]["message"] and listed[-1]["status"] == "failed"
    assert system.snapshot(thread)["status"] == "stopped" and system.snapshot(thread)["next"] == ["draft"]
    before = len(llm.calls)
    after = list(system.retry(thread))
    assert after[-1]["status"] == "done" and llm.calls[before:] == ["drafting", "verification"]      # nothing earlier reran


def test_saved_cases_survive_a_restart(pipeline, tmp_path):
    from importlib.metadata import PackageNotFoundError, version
    try:
        if int(version("langgraph-checkpoint-sqlite").split(".")[0]) < 3:
            pytest.skip("this Python has an old SQLite checkpointer; use the project's .venv")
    except PackageNotFoundError:
        pytest.skip("langgraph-checkpoint-sqlite is not installed")
    from legal_ai.system import saver
    script = {"case": record_answer, "plan": plan_answer, "manager": positions_answer(), "drafting": draft_answer(),
              "verification": verdicts_answer(), **{role: findings_answer for role in agents.ROLES}}
    first = LegalSystem(pipeline, ScriptedModels(**script), checkpointer=saver(tmp_path / "runs.sqlite"))
    thread, _ = thread_of(first.start(text=STATEMENT, ask=True))
    first.checkpointer.conn.close()

    second = LegalSystem(pipeline, ScriptedModels(**script), checkpointer=saver(tmp_path / "runs.sqlite"))
    (case,) = second.cases()
    assert case["thread_id"] == thread and case["status"] == "waiting" and case["summary"].startswith("The client alleges")
    assert list(second.answer(thread, ""))[-1]["status"] == "done"
    assert second.snapshot(thread)["result"]["memo"]["status"] == "released"
    second.checkpointer.conn.close()


# ---------------------------------------------------------------- the models named in .env
ENV = {"LEGAL_AI_LLM": "anthropic:claude-opus-5-5", "ANTHROPIC_API_KEY": "not-a-real-key",
       "LEGAL_AI_LLM_VERIFIER": "ollama:llama3", "LEGAL_AI_LLM_EFFORT": "high"}


def test_each_agent_takes_its_model_from_the_environment():
    models = Models(ENV)
    assert models.names["verifier"] == "ollama:llama3" and models.names["drafter"] == "anthropic:claude-opus-5-5"
    assert models.effort == "high" and models.max_tokens == 32000 and models.method == "json_schema"


@pytest.mark.parametrize("env, message", [
    ({}, "No model is named"),
    ({"LEGAL_AI_LLM": "claude-opus-5-5", "ANTHROPIC_API_KEY": "x"}, "provider:model"),
    ({"LEGAL_AI_LLM": "anthropic:claude-opus-5-5", "ANTHROPIC_API_KEY": " "}, "needs ANTHROPIC_API_KEY"),
    ({"LEGAL_AI_LLM": "anthropic:claude-opus-5-5", "ANTHROPIC_API_KEY": "x", "LEGAL_AI_LLM_DRAFTER": "openai:gpt-5.1"},
     "needs OPENAI_API_KEY"),
])
def test_a_missing_model_or_key_is_reported_before_anything_runs(env, message):
    with pytest.raises(LLMError, match=message):
        Models(env)


class FakeChat:
    """A chat model as LangChain's structured output returns it: the raw message, and the parsed JSON."""

    def __init__(self, kind="anthropic-chat", stop="end_turn", parsed=None):
        self._llm_type, self.stop, self.parsed, self.seen = kind, stop, {"ok": True} if parsed is None else parsed, {}

    def with_structured_output(self, schema, method, include_raw):
        self.seen.update(schema=schema, method=method)

        def reply(messages):
            self.seen["messages"] = messages
            raw = AIMessage(content="", response_metadata={"stop_reason": self.stop},
                            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
                                            "input_token_details": {"cache_read": 7}})
            return {"raw": raw, "parsed": self.parsed or None, "parsing_error": None}
        return RunnableLambda(reply)


def chain_on(chat):
    from legal_ai.llm import agent
    models = Models(ENV)
    models._chat = {name: chat for name in set(models.names.values())}
    return agent(models, "manager", "plan of research", "the rules", {"type": "object"}), models


def test_an_agent_chain_asks_for_json_and_marks_the_case_for_caching():
    chat = FakeChat()
    chain, models = chain_on(chat)
    assert chain.invoke({"context": "the {case} file", "task": "do {this}"}) == {"ok": True}
    system, human = chat.seen["messages"]
    assert system.content == [{"type": "text", "text": "the rules\n\nthe {case} file", "cache_control": {"type": "ephemeral"}}]
    assert human.content == "do {this}"
    assert chat.seen["method"] == "json_schema" and chat.seen["schema"] == {"title": "plan_of_research", "type": "object"}
    assert models.usage == {"calls": 1, "input_tokens": 10, "cached_input_tokens": 7, "output_tokens": 5}


def test_other_providers_get_plain_text_prompts():
    chat = FakeChat(kind="openai-chat")
    chain_on(chat)[0].invoke({"context": "the case", "task": "do it"})
    assert chat.seen["messages"][0].content == "the rules\n\nthe case"


@pytest.mark.parametrize("chat, message", [(FakeChat(stop="refusal"), "declined"),
                                           (FakeChat(stop="max_tokens"), "ran out of output room"),
                                           (FakeChat(parsed={}), "did not return the JSON")])
def test_a_declined_truncated_or_unparsed_answer_stops_the_run(chat, message):
    with pytest.raises(LLMError, match=message):
        chain_on(chat)[0].invoke({"context": "the case", "task": "do it"})


def test_provider_payload_is_validated_locally():
    from legal_ai.llm import agent
    models = Models(ENV)
    models._chat = {name: FakeChat(parsed={"unexpected": True}) for name in set(models.names.values())}
    chain = agent(models, "manager", "research plan", "rules", agents.PLAN)
    with pytest.raises(LLMError, match="Invalid research plan response"):
        chain.invoke({"context": "case", "task": "plan"})
