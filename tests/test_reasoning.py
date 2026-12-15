"""Invented facts and adversarial examples. No opinions from real clients or lawyers."""
import pytest

from legal_ai import agents, verify
from legal_ai.intake import read_inputs


def test_paired_controls_require_reasoning_beyond_quote_matching():
    from legal_ai.evaluate_arguments import controls
    record, evidence, document, expected = controls()
    assert len(expected) == 8 and sum(expected.values()) == 4
    assert not any(verify.check_citations(document, evidence, record).values())


def test_docx_retains_table_order_and_short_pdf(tmp_path):
    import docx
    import fitz

    doc = docx.Document()
    doc.add_paragraph("Service record")
    cells = doc.add_table(1, 2).rows[0].cells
    cells[0].text, cells[1].text = "Served", "4 May"
    doc.add_paragraph("Signature disputed")
    doc.save(tmp_path / "notice.docx")
    with fitz.open() as pdf:
        pdf.new_page().insert_text((30, 40), "Exhibit A")
        pdf.save(tmp_path / "receipt.pdf")
    pages = read_inputs([tmp_path / "notice.docx", tmp_path / "receipt.pdf"])
    assert pages[0].text.splitlines() == ["Service record", "Served | 4 May", "Signature disputed"]
    assert pages[1].text == "Exhibit A" and not pages[1].ocr


@pytest.mark.parametrize("role", agents.ROLES)
def test_specialists_only_pass_traceable_findings(role):
    record = dict(facts=[dict(id="F1", status="alleged", source_verified=True)])
    evidence = dict(authorities={"A": dict(text="Unless notice was served.")})
    valid = dict(point=role, fact_ids=["F1"], citations=[dict(authority_id="A", quote="notice was served")])
    invalid = [dict(valid, fact_ids=["invented"]), dict(valid, citations=[], fact_ids=[]),
               dict(valid, citations=[dict(authority_id="A", quote="notice was waived")])]
    checked = agents.screen_findings(dict(findings=[valid, *invalid], gaps=[]), record, evidence)
    assert checked["findings"] == [valid] and len(checked["rejected"]) == 3
    record["facts"][0]["status"] = "missing"
    held = agents.screen_findings(dict(findings=[valid], gaps=[]), record, evidence)
    assert not held["findings"] and not held["rejected"]
    assert held["conditional"][0]["missing"] == ["F1"]


@pytest.mark.parametrize("match,expected", [(False, "fail"), (True, "qualify")])
def test_model_approval_cannot_override_authority_check(monkeypatch, match, expected):
    evidence = dict(authorities={"A": dict(text="Notice is required.")})
    document = dict(sections=[dict(paragraphs=[dict(id="P1", kind="law", fact_ids=[],
                    citations=[dict(authority_id="A", quote="Notice is required.")])])])
    monkeypatch.setattr(verify, "inspect_authority", lambda *_: dict(matched=match, warnings=["Check status."]))
    monkeypatch.setattr(verify, "review_argument", lambda *_: ({"P1": dict(verdict="supported", problem="none")}, []))
    check = verify.verify(None, dict(facts=[]), evidence, document)
    assert check["outcomes"]["P1"]["outcome"] == expected
