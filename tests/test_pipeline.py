"""End-to-end runs with tiny random models, and the retry loop driven by scripted gate decisions."""
import pytest
import torch

from legal_ai.issues import Issue, load_catalogue
from legal_ai.models.model1 import IssueFinder
from legal_ai.models.model2 import Reranker
from legal_ai.models.model3 import StandInGate, SufficiencyGate
from legal_ai.pipeline import Case, Pipeline
from legal_ai.report import markdown

CPU = torch.device("cpu")
FACTS = ("The complainant says the accused took Rs. 1,139,000 as a loan and handed over a cheque that the bank "
         "returned unpaid. An FIR was registered and the accused was arrested. The accused says the cheque was "
         "only security and no debt was owed.")
ISSUE = Issue(hypothesis="The accused should be released on bail.", question="Is there a basis for bail?",
              acts=["crpc"], beyond_library=[])


@pytest.fixture(scope="module")
def reranker(model2_bundle):
    return Reranker(model2_bundle, run_on=CPU)


class ScriptedGate:
    """Returns the given action kinds in turn and records what it was shown."""
    name = "scripted"

    def __init__(self, *script):
        self.script, self.calls = list(script), []

    def assess(self, facts, issue, evidence, ranked=None, retries_used=0, max_retries=2):
        self.calls.append({"facts": facts, "evidence": [a.id for a in evidence], "retries": retries_used,
                           "acts": {a.act for a in evidence}})
        kind = self.script.pop(0)
        action = {"kind": kind, "text": kind}
        if kind == "search_narrower":
            action["acts"] = ["ni"]
        if kind == "clarify":
            action["questions"] = ["When was the cheque presented?"]
        kept = [{"authority_id": evidence[0].id}]
        return {"gate": self.name, "decision": kind, "probabilities": {}, "actions": [action], "search_in": [],
                "package": {"supporting": kept, "adverse": [], "neutral": [], "excluded": []},
                "facts_unsupported": [], "open_questions": action.get("questions", []), "retries_used": retries_used}


def test_narrower_search_filters_to_predicted_acts(library, reranker):
    gate = ScriptedGate("search_narrower", "proceed")
    result = Pipeline(library, reranker, gate).run_issue(FACTS, ISSUE)
    first, second = gate.calls
    assert second["retries"] == 1
    # Round two searches only the predicted Act; the authority the gate kept is carried over.
    assert second["acts"] <= {"ni", library.by_id[first["evidence"][0]].act}
    assert result["rounds"][1]["acts"] == ["Negotiable Instruments Act"]
    assert result["status"] == "covered"


def test_broader_search_goes_deeper_without_filter(library, reranker):
    gate = ScriptedGate("search_broader", "proceed")
    result = Pipeline(library, reranker, gate, candidates=20).run_issue(FACTS, ISSUE)
    assert [r["depth"] for r in result["rounds"]] == [20, 40]
    assert result["rounds"][1]["acts"] == "all"


def test_clarification_adds_the_answer_to_the_facts(library, reranker):
    gate = ScriptedGate("clarify", "proceed")
    answers = []
    pipeline = Pipeline(library, reranker, gate, clarify=lambda issue, qs: answers.append(qs) or "It was presented on 14 September 2023.")
    result = pipeline.run_issue(FACTS, ISSUE)
    assert answers == [["When was the cheque presented?"]]
    assert "14 September 2023" in gate.calls[1]["facts"]
    assert result["status"] == "covered"


def test_unanswered_clarification_stops_for_the_client(library, reranker):
    result = Pipeline(library, reranker, ScriptedGate("clarify")).run_issue(FACTS, ISSUE)
    assert result["status"] == "needs client facts" and len(result["rounds"]) == 1


def test_a_gate_that_never_settles_is_cut_off(library, reranker):
    gate = ScriptedGate(*["search_broader"] * 10)
    result = Pipeline(library, reranker, gate, candidates=10, max_retries=2).run_issue(FACTS, ISSUE)
    assert len(result["rounds"]) == 5 and result["status"] == "qualified"


def test_case_with_tiny_models_end_to_end(library, reranker, model1_bundle, model3_bundle):
    finder = IssueFinder(model1_bundle, run_on=CPU)
    gate = SufficiencyGate(model3_bundle, run_on=CPU)
    pipeline = Pipeline(library, reranker, gate, finder, issue_limit=2, max_retries=1)
    report = pipeline.run(Case(facts=FACTS, objective="Release on bail", jurisdiction="Punjab"))
    assert 1 <= len(report["issues"]) <= 2
    for issue in report["issues"]:
        assert issue["status"] in {"covered", "needs client facts", "qualified"}
        assert len(issue["rounds"]) <= 2
        assert all(len(r["package"]) <= 6 for r in issue["rounds"])
    text = markdown(report)
    assert "# Evidence report" in text and "Next step" in text


def test_stand_in_gate_marks_the_case_unchecked(library, reranker):
    report = Pipeline(library, reranker, StandInGate()).run(
        Case(facts=FACTS, issues=["The accused should be released on bail."]))
    (issue,) = report["issues"]
    assert issue["status"] == "unchecked" and report["next_step"].startswith("proceed with caution")
    package = issue["final"]["package"]
    assert sum(len(package[p]) for p in ("supporting", "adverse", "neutral")) == 6


def test_catalogue_covers_every_model1_issue(model1_catalog, library):
    catalogue = load_catalogue()
    assert set(catalogue) == set(model1_catalog["implicit_issues"])
    assert {a for e in catalogue.values() for a in e["acts"]} <= set(library.act_names())
