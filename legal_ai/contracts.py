"""Validated handoffs between retrieval, drafting, verification and reporting.

Keep checkpoint and report payloads JSON-compatible. An authority's source is
shared across issues. Its predicted stance and inclusion belong to each issue.
"""
from copy import deepcopy
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Identifier = Annotated[str, StringConstraints(pattern=r"^\S+$")]
Probability = Annotated[float, Field(ge=0, le=1)]


class Contract(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)


class Fact(Contract):
    id: Identifier
    statement: str = Field(pattern=r"\S")
    status: Literal["documented", "alleged", "disputed", "missing"]
    source: str
    page: int
    quote: str


class TimelineEntry(Contract):
    date: str
    event: str
    fact_ids: list[Identifier]


class CaseRecord(Contract):
    summary: str = Field(pattern=r"\S")
    jurisdiction: str
    objective: str
    procedural_stage: str
    goals: list[str]
    facts: list[Fact]
    timeline: list[TimelineEntry]


class Verdict(Contract):
    id: Identifier
    verdict: Literal["supported", "partly_supported", "unsupported"]
    problem: Literal["none", "evidence_gap", "fact_gap", "reasoning_error", "drafting_error"]
    note: str
    search_hypothesis: str


class Verification(Contract):
    paragraphs: list[Verdict]
    conflicts: list[str]


class Citation(Contract):
    authority_id: Identifier
    quote: str


class Paragraph(Contract):
    id: str
    kind: Literal["law", "application", "strategy", "procedure", "fact", "caveat"]
    text: str = Field(pattern=r"\S")
    citations: list[Citation]
    fact_ids: list[Identifier]


class Section(Contract):
    heading: str
    paragraphs: list[Paragraph]


class Draft(Contract):
    title: str
    question_presented: str
    sections: list[Section]

    def numbered(self):
        """Assign IDs across all sections before the verifier sees the draft."""
        document = self.model_dump()
        for number, paragraph in enumerate(paragraphs(document), 1):
            paragraph["id"] = f"P{number}"
        return document


def paragraphs(document):
    for section in document["sections"]:
        yield from section["paragraphs"]


def index_ids(rows, label):
    """Reject ambiguous keys before building any lookup from generated data."""
    result = {}
    for row in rows:
        key = row.get("id")
        if not isinstance(key, str) or not key or any(c.isspace() for c in key) or key in result:
            raise ValueError(f"Invalid or duplicate {label} ID.")
        result[key] = row
    return result


class Passage(Contract):
    authority_id: Identifier
    citation: str
    passage: str = Field(pattern=r"\S")
    act: str
    heading: str
    page: int | None = Field(default=None, ge=1)
    url: str | None = None
    document_id: str | None = None
    page_char_start: int | None = Field(default=None, ge=0)
    truncated: bool | None = None
    provenance: dict | None = None
    model_window: list[int] | None = None
    retrieval: dict | None = None
    complete_text: str | None = None
    include: Probability | None
    facts_unsupported: Probability | None
    facts_support: Literal["established", "not established", "unassessed"]
    stance: Literal["supporting", "adverse", "neutral"]
    stance_probability: Probability | None


class Package(Contract):
    supporting: list[Passage]
    adverse: list[Passage]
    neutral: list[Passage]
    excluded: list[Passage]


def add_evidence(evidence, result, origin):
    """Validate a whole issue before changing either collection."""
    final = deepcopy(result["final"])
    package = Package.model_validate(final["package"])
    sources = evidence["authorities"]
    updates = {}
    eligible = []
    for group, items in package:
        for item in items:
            key = item.authority_id
            if key in updates:
                raise ValueError("Duplicate authority in evidence package.")
            if group != "excluded":
                if group != item.stance:
                    raise ValueError("Inconsistent authority stance.")
                eligible.append(key)
            previous = sources.get(key)
            source = dict(citation=item.citation, text=item.passage, url=item.url, page=item.page,
                          document_id=item.document_id, page_char_start=item.page_char_start,
                          truncated=item.truncated)
            if item.provenance:
                source["provenance"] = item.provenance
            if item.complete_text is not None:
                if not item.model_window or len(item.model_window) != 2:
                    raise ValueError("Missing excerpt offsets.")
                start, stop = item.model_window
                if not 0 <= start < stop <= len(item.complete_text) or item.complete_text[start:stop] != item.passage:
                    raise ValueError("Excerpt does not match the source.")
            if previous and any(previous[k] != v for k, v in source.items() if k in previous):
                raise ValueError("Conflicting source for an existing authority ID.")
            source["excluded_only"] = group == "excluded" and (previous is None or previous.get("excluded_only", False))
            updates[key] = source

    issue = {**result["issue"], "origin": origin, "status": result["status"],
             "library_gap": result["library_gap"], "authorities": eligible,
             "assessment": final, "rounds": result["rounds"], "model2_top": result["model2_top"],
             "facts_used": result["facts_used"], "facts_omitted": result["facts_omitted"]}
    added = any(key not in sources or sources[key].get("excluded_only") for key in eligible)
    sources.update(updates)
    evidence["issues"].append(issue)
    return added


def describe_assessment(issue):
    """Older saved reports only contain the flat list of retrieved IDs."""
    assessment = issue.get("assessment")
    if assessment is None:
        return
    yield f"Gate prediction: {assessment['decision']} (issue status: {issue['status']})"
    for gap, probability in assessment["probabilities"].items():
        yield f"Predicted {gap.replace('_', ' ')}: {probability:.1%}"
    for group, items in assessment["package"].items():
        for item in items:
            confidence = item["stance_probability"]
            inclusion = item["include"]
            stance = item["stance"] if confidence is None else f"{item['stance']} ({confidence:.1%})"
            selection = "unscored" if inclusion is None else f"{inclusion:.1%}"
            yield (f"{group} · {item['authority_id']} · predicted stance {stance} · inclusion {selection} · "
                   f"predicted factual support {item['facts_support']}")
    for question in assessment["open_questions"]:
        yield f"Open question from the gate: {question}"
