"""The stages around the evidence pipeline: intake, agents, verification and review, with a scripted model."""
import json
import re
from types import SimpleNamespace

import jsonschema
import pytest
import torch

from legal_ai import agents, review
from legal_ai.intake import build_case_record, quoted_in, read_inputs
from legal_ai.llm import ClaudeLLM, LLMError
from legal_ai.models.model1 import IssueFinder
from legal_ai.models.model2 import Reranker
from legal_ai.models.model3 import StandInGate, SufficiencyGate
from legal_ai.pipeline import Pipeline
from legal_ai.system import LegalSystem
from legal_ai.verify import check_citations, gate, release

STATEMENT = ("My brother Aslam sold our late father's house in Lahore to a neighbour in March 2021 using a power "
             "of attorney that I never signed. I learned of the sale deed last month. He says I agreed orally.")


class ScriptedLLM:
    """Answers each step from a handler named after it, and checks the answer against the step's schema."""
    model = "scripted"

    def __init__(self, **handlers):
        self.handlers, self.calls, self.usage = handlers, [], {}

    def complete(self, name, system, context, task, schema, effort=None):
        key = name.split()[0]
        self.calls.append(key)
        answer = self.handlers[key](context, task)
        jsonschema.validate(answer, schema)
        return json.loads(json.dumps(answer))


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
              "drafting": draft_answer(), "verification": verdicts_answer(), **handlers}
    script.setdefault("specialists", findings_answer)
    llm = ScriptedLLM(**{**{role: script["specialists"] for role in agents.ROLES}, **script})
    return LegalSystem(pipeline, llm), llm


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
    record = build_case_record(ScriptedLLM(case=record_answer), read_inputs(text=STATEMENT), objective="Recover the house")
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


# ---------------------------------------------------------------- the whole system
def test_a_case_runs_from_statement_to_report(pipeline, tmp_path):
    system, llm = system_with(pipeline)
    result = system.run(text=STATEMENT, objective="Recover the house")
    assert llm.calls == ["case", "plan", *agents.ROLES, "manager", "drafting", "verification"]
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


def test_the_manager_can_ask_for_targeted_research_once(pipeline):
    system, llm = system_with(pipeline, manager=positions_answer(requests=["The power of attorney is forged."]))
    result = system.run(text=STATEMENT)
    assert [i["origin"] for i in result["evidence"]["issues"]] == ["manager's research plan", "manager's targeted research"]
    assert llm.calls.count("manager") == 2 and llm.calls.count("research") == 2     # the specialists ran again on the new evidence


def test_a_point_of_law_without_authority_is_withheld(pipeline):
    system, _ = system_with(pipeline, drafting=draft_answer(uncited=True))
    result = system.run(text=STATEMENT)
    assert result["memo"]["status"].startswith("withheld")
    assert "without citing an authority" in result["memo"]["withheld"][0]["reasons"][0]


# ---------------------------------------------------------------- the Claude client
class FakeStream:
    def __init__(self, message):
        self.message = message

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False

    def get_final_message(self):
        return self.message


def fake_client(stop_reason="end_turn", reply='{"ok": true}'):
    sent = {}

    def stream(**request):
        sent.update(request)
        return FakeStream(SimpleNamespace(
            stop_reason=stop_reason, content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=reply)],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=7)))

    messages = SimpleNamespace(stream=stream)
    return SimpleNamespace(messages=messages, beta=SimpleNamespace(messages=messages)), sent


def test_requests_ask_for_json_and_a_fallback_and_cache_the_case():
    pytest.importorskip("anthropic")
    client, sent = fake_client()
    llm = ClaudeLLM(client=client)
    assert llm.complete("manager", "rules", "the case", "do it", {"type": "object"}) == {"ok": True}
    assert sent["model"] == "claude-opus-5-5" and sent["fallbacks"] == "default"
    assert sent["betas"] == ["server-side-fallback-2026-07-01"]
    assert sent["output_config"] == {"effort": "high", "format": {"type": "json_schema", "schema": {"type": "object"}}}
    assert sent["system"][1] == {"type": "text", "text": "the case", "cache_control": {"type": "ephemeral"}}
    assert "thinking" not in sent and "temperature" not in sent
    assert llm.usage == {"calls": 1, "input_tokens": 10, "cached_input_tokens": 7, "output_tokens": 5}


@pytest.mark.parametrize("stop_reason, message", [("refusal", "declined"), ("max_tokens", "ran out of output room")])
def test_a_declined_or_truncated_step_stops_the_run(stop_reason, message):
    pytest.importorskip("anthropic")
    client, _ = fake_client(stop_reason)
    with pytest.raises(LLMError, match=message):
        ClaudeLLM(client=client, fallbacks=False).complete("manager", "rules", "the case", "do it", {"type": "object"})
