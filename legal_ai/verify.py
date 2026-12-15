"""Verify the draft before a lawyer sees it.

Two checks run on every paragraph.

1. **Citations**, by rule and not by a model: the cited authority must be in the evidence package,
   the quoted words must be in that authority's text, the fact ids must be in the case record, and
   a paragraph that states or applies law must cite something.
2. **The argument**, by the verifier model: does the quoted passage support the specific claim, does
   the law apply, and does the record supply the facts the conclusion needs.

`gate` then decides what happens to each paragraph: it passes, it goes out qualified, or it fails.
The system retries failures (a new search for an evidence gap, a redraft for a reasoning or drafting
error) and, when retries run out, withholds what still fails.
"""
from .agents import RULES, context, render_draft
from .contracts import Verification, index_ids, paragraphs
from .intake import quoted_in
from .validity import inspect_authority
from .llm import agent, array, ask, choice, obj, text

NEEDS_CITATION = {"law", "application", "strategy", "procedure"}

REVIEW = obj(
    paragraphs=array(obj(
        id=text(),
        verdict=choice("supported", "partly_supported", "unsupported"),
        problem=choice("none", "evidence_gap", "fact_gap", "reasoning_error", "drafting_error"),
        note=text("What is wrong, in one or two sentences. Empty when supported."),
        search_hypothesis=text("For an evidence gap: one sentence stating the legal claim to research. Otherwise empty."))),
    conflicts=array(text("A conflict or uncertainty across the draft as a whole, such as two paragraphs that "
                         "cannot both be right.")),
)

TASK = """You are the verification agent. Check the draft below, paragraph by paragraph. You did not write it, \
and your job is to find what a careful opposing lawyer would find.

For each paragraph decide:
- supported: the quoted passages say what the paragraph claims, the rule applies to these facts, and the record \
holds the facts the paragraph relies on with the status it gives them.
- partly_supported: the core is right but the paragraph goes further than the passage or the record allows. \
Typical cases: a passage sets out the ingredients of an offence or remedy while the record leaves one of them \
alleged or unknown, and the paragraph does not say so; or a conclusion stated without the condition it depends on.
- unsupported: the passage does not support the claim, the rule does not apply, or the paragraph relies on a \
fact the record does not hold.

Name the problem:
- evidence_gap: the claim may be right, but no authority in the package supports it. Give a search hypothesis.
- fact_gap: the record lacks a fact the paragraph needs.
- reasoning_error: the conclusion does not follow from the passage and the facts.
- drafting_error: the claim misstates the passage or the record, or cites the wrong passage.

Check each material assertion separately. Reject a rule disguised as a fact or caveat, a conclusion that treats \
allegations as proved, or a claim that ignores contrary authority. Never infer current legal force from a date alone.
Read each quotation in the supplied context. Flag incomplete excerpts. A proviso or exception elsewhere in the same \
provision can undo a claim the quoted words seem to support. Judge every paragraph on the package and the \
record alone, and return a verdict for every paragraph id.

DRAFT
"""


def check_citations(document, evidence, record):
    """Rule-based problems for each paragraph id: a list of {problem, note}."""
    index_ids(paragraphs(document), "paragraph")
    facts = index_ids(record["facts"], "fact")
    found = {}
    for section in document["sections"]:
        for p in section["paragraphs"]:
            problems = []
            for c in p["citations"]:
                authority = evidence["authorities"].get(c["authority_id"])
                if authority is None:
                    problems.append({"problem": "drafting_error",
                                     "note": f"cites {c['authority_id']!r}, which is not in the evidence package"})
                elif authority.get("excluded_only"):
                    problems.append({"problem": "evidence_gap", "note": "cites an excluded authority"})
                elif not quoted_in(c["quote"], authority["text"]):
                    problems.append({"problem": "drafting_error",
                                     "note": f"the words quoted from {authority['citation']} are not in its text"})
            if p["kind"] in NEEDS_CITATION and not p["citations"]:
                problems.append({"problem": "evidence_gap", "note": "states or applies law without citing an authority"})
            if p["kind"] in {"fact", "application"} and not p["fact_ids"]:
                problems.append({"problem": "fact_gap", "note": "has no factual reference"})
            for fact_id in p["fact_ids"]:
                if fact_id not in facts:
                    problems.append({"problem": "drafting_error", "note": f"relies on fact {fact_id}, which is not in the case record"})
                elif p["kind"] != "caveat" and (facts[fact_id].get("source_verified") is False
                                                or facts[fact_id]["status"] == "missing"):
                    problems.append({"problem": "fact_gap", "note": f"fact {fact_id} lacks verified source text"})
            found[p["id"]] = problems
    return found


def verifier(models):
    """The agent that checks the argument. It can run on a different model from the drafter's."""
    return agent(models, "verifier", "verification agent", RULES, REVIEW)


def review_argument(verifier, record, evidence, document):
    """The verifier's verdict for each paragraph, keyed by id, and the draft-wide conflicts."""
    reply = ask(verifier, context(record, evidence), TASK + render_draft(document))
    result = Verification.model_validate(reply).model_dump()
    return index_ids(result["paragraphs"], "verdict"), result["conflicts"]


def gate(document, rule_problems, verdicts):
    """One outcome per paragraph: pass, qualify or fail, with the reasons and any search to run."""
    expected = index_ids(paragraphs(document), "paragraph")
    if verdicts.keys() - expected.keys() or rule_problems.keys() - expected.keys():
        raise ValueError("Verification references an unknown paragraph.")
    outcomes = {}
    for section in document["sections"]:
        for p in section["paragraphs"]:
            rules = rule_problems.get(p["id"], [])
            verdict = verdicts.get(p["id"])
            reasons = [r["note"] for r in rules]
            problems = [r["problem"] for r in rules]
            search = ""
            if p["id"] not in rule_problems:
                reasons.append("missing citation check")
                problems.append("drafting_error")
            if verdict is None:
                reasons.append("the verification agent returned no verdict for this paragraph")
                problems.append("reasoning_error")
            elif verdict["verdict"] not in {"supported", "partly_supported", "unsupported"}:
                raise ValueError("Unknown verification verdict.")
            elif verdict["verdict"] == "supported" and verdict["problem"] != "none":
                raise ValueError("Supported verdict reports an unresolved problem.")
            elif verdict["verdict"] != "supported":
                reasons.append(verdict["note"] or verdict["verdict"].replace("_", " "))
                problems.append(verdict["problem"] if verdict["problem"] != "none" else "reasoning_error")
                search = verdict["search_hypothesis"]
            failed = p["id"] not in rule_problems or bool(rules) or verdict is None or verdict["verdict"] == "unsupported"
            outcomes[p["id"]] = {
                "outcome": "fail" if failed else "qualify" if reasons else "pass",
                "problems": list(dict.fromkeys(problems)), "reasons": reasons, "search_hypothesis": search,
            }
    return outcomes


def verify(verifier, record, evidence, document):
    """Run both checks and the gate. Returns {outcomes, conflicts}."""
    rules = check_citations(document, evidence, record)
    checks = {}
    for p in paragraphs(document):
        for citation in p["citations"]:
            key = citation["authority_id"]
            if key in evidence["authorities"]:
                if key not in checks:
                    checks[key] = inspect_authority(evidence["authorities"][key], record.get("jurisdiction"))
                if checks[key]["matched"] is False:
                    rules[p["id"]].append(dict(problem="evidence_gap", note=checks[key]["warnings"][0]))
    verdicts, conflicts = review_argument(verifier, record, evidence, document)
    outcomes = gate(document, rules, verdicts)
    for p in paragraphs(document):
        result = outcomes[p["id"]]
        for cite in p["citations"]:
            check = checks.get(cite["authority_id"])
            if check and check["matched"] and result["outcome"] != "fail":
                result["outcome"] = "qualify"
                result["reasons"] = list(dict.fromkeys(result["reasons"] + check["warnings"]))
    return dict(outcomes=outcomes, conflicts=conflicts, authorities=checks, verdicts=verdicts)


def release(document, outcomes):
    """The draft as it may go to the lawyer: failed paragraphs removed and listed, qualified ones marked."""
    expected = index_ids(paragraphs(document), "paragraph")
    if outcomes.keys() != expected.keys() or any(
        result.get("outcome") not in {"pass", "qualify", "fail"} for result in outcomes.values()
    ):
        raise ValueError("Every paragraph needs exactly one valid verification outcome.")
    released, withheld = [], []
    for section in document["sections"]:
        kept = []
        for p in section["paragraphs"]:
            result = outcomes[p["id"]]
            if result["outcome"] == "fail":
                withheld.append({"id": p["id"], "section": section["heading"], "text": p["text"], "reasons": result["reasons"]})
            else:
                kept.append({**p, "qualification": "; ".join(result["reasons"]) if result["outcome"] == "qualify" else None})
        if kept:
            released.append({"heading": section["heading"], "paragraphs": kept})
    cited = [p for s in released for p in s["paragraphs"] if p["kind"] in NEEDS_CITATION]
    if not cited:
        status = "withheld: no legal conclusion passed verification"
    elif withheld or any(p["qualification"] for s in released for p in s["paragraphs"]):
        status = "released with qualifications"
    else:
        status = "released"
    return {"title": document["title"], "question_presented": document["question_presented"],
            "status": status, "sections": released, "withheld": withheld}
