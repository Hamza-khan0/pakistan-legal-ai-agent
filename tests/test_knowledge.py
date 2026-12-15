"""Fully offline knowledge and model integration checks on invented source records."""
import json

import pytest

from legal_ai.contracts import add_evidence
from legal_ai.issues import Issue
from legal_ai.knowledge.build import JUDGMENTS, LAWS, LEDGER, build
from legal_ai.knowledge.retrieval import KnowledgeLibrary
from legal_ai.knowledge.store import Knowledge
from legal_ai.models.model2 import Reranker
from legal_ai.models.model3 import StandInGate
from legal_ai.pipeline import Pipeline


@pytest.fixture
def kb(tmp_path):
    def write(file, rows):
        path = tmp_path / file
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")

    titles = ["Pakistan Penal Code XLV of 1860",
              "Constitution of Pakistan (as modified through 31 July 2004)",
              "Constitution of Pakistan (amended through 21 November 2025, KP Assembly copy)",
              "Pakistan Penal Code (Amendment) Act"]
    write(LAWS / "documents.jsonl", [dict(document_id=str(i), title=t, jurisdiction="Federal")
                                    for i, t in enumerate(titles)])
    write(LAWS / "pages.jsonl", [
        dict(document_id="0", page=1, text="489-F. Cheque example. " + "test " * 520),
        dict(document_id="0", page=2, text="Provided that the exception survives.\nCHAPTER XIX\n490. Next section " + "word " * 15),
        dict(document_id="1", page=1, text="Older edition"),
        dict(document_id="2", page=1, text="Later edition"),
        dict(document_id="3", page=1, text="Amendment of section 490. " + "text " * 150 + "end.")])
    write(LEDGER, [dict(judgment_id="j", source="fixture", locator="line 1")])
    write(JUDGMENTS, [dict(judgment_id="j", family_id="jf", court="Sindh High Court",
                           citations=["Sample"], titles=[], source_dates=["21-11-2025"],
                           text="Brief facts concern a cheque. Whether section 489-F PPC applies. "
                                "We find a problem. The appeal is dismissed.")])
    path = tmp_path / "kb.sqlite"
    build(tmp_path, path)
    return Knowledge(path, tmp_path)


def test_fallback_page_restores_whole_instrument(kb):
    ref = "0:page:2"
    item = dict(authority_id="hit", truncated=True, passage="Provided")
    info = dict(ref=ref, window=[0, 8], retrieval={})
    KnowledgeLibrary(None, kb).enrich({"neutral": [item]}, {"hit": info})
    assert item["provenance"]["complete_ref"] == "0:instrument:"
    assert item["complete_text"] == kb.show("0:instrument:")["text"]
    assert item["complete_text"][slice(*item["model_window"])] == item["passage"]
    assert item["model_window"][0] > 0


def test_source_graph(kb):
    assert kb.stats(True)["verified_records"] == 6
    ref = kb.search("489-F", kinds=["section"])[0]["ref"]
    section = kb.show(ref)
    assert "exception survives." in section["text"] and "490." not in section["text"]
    assert "CHAPTER" not in section["text"]
    assert section["last"] == 2
    parent = kb.show("0:instrument:")["text"]
    edge = next(e for e in kb.links(ref) if e["relation"] == "contains")
    assert parent[edge["evidence_start"]:edge["evidence_stop"]] == section["text"]
    judgment = kb.show("j:judgment:")
    assert all(judgment["candidate_spans"].values())
    assert judgment["metadata"]["locators"] == [["fixture", "line 1"]]
    link, = kb.links("j:judgment:")
    assert link["ref"] == ref
    assert judgment["text"][link["evidence_start"]:link["evidence_stop"]] == "section 489-F PPC"
    assert kb.search("cheque", jurisdictions=["Sindh"])[0]["tier"] == "high"
    assert kb.search("cheque", require=["dismissed"])[0]["ref"] == "j:judgment:"
    assert not kb.search("cheque", require=["bail granted"])
    assert not kb.search("cheque", as_of="2010-01-01")
    assert kb.versions("constitution", "2010-01-01")[0]["date"] == "2004-07-31"
    assert any(edge["relation"] == "later_edition_of" and edge["ref"] == "1:instrument:"
               for edge in kb.links("2:instrument:"))
    assert kb.show("3:amendment:0")["text"].endswith("end.")
    assert any(link["relation"] == "amendment_target_candidate" and link["ref"] == "0:section:490"
               for link in kb.links("3:amendment:0"))


def test_stale_release_fails_closed(kb):
    (kb.root / JUDGMENTS).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Source changed"):
        kb.show("j:judgment:")
    with pytest.raises(json.JSONDecodeError):
        build(kb.root, kb.path)
    assert kb.show("0:section:489F")["text"].startswith("489-F")


def test_model_window_and_full_evidence(kb, model2_bundle):
    ranker = Reranker(model2_bundle)
    pipeline = Pipeline(KnowledgeLibrary(ranker.tokenizer, kb), ranker, StandInGate())
    result = pipeline.run_issue("A cheque was returned.", Issue("Cheque", "Cheque?"), "Sindh")
    evidence = {"authorities": {}, "issues": []}
    add_evidence(evidence, result, "test")
    section = evidence["authorities"]["0:section:489F"]
    assert section["text"] == kb.show("0:section:489F")["text"]
    assert not section["truncated"]
    assert any(a["provenance"]["kind"] == "judgment" for a in evidence["authorities"].values())
    assert set(result["rounds"][0]["retrieval"]["hits"]) == {
        "lexical", "dense", "graph", "cross_domain", "adverse"}
    items = [item for group in result["final"]["package"].values() for item in group]
    judgment = next(item for item in items if item["provenance"]["kind"] == "judgment")
    assert judgment["complete_text"] == kb.show("j:judgment:")["text"]
    judgment["complete_text"] = "wrong source"
    with pytest.raises(ValueError, match="Excerpt"):
        add_evidence(evidence, result, "test")

def test_validity_distinguishes_integrity_from_legal_force(kb):
    from legal_ai.validity import inspect_authority

    row = kb.show("0:section:490")
    source = dict(text=row["text"], provenance=row)
    audit = inspect_authority(source, "Sindh", kb)
    assert audit["matched"] and any("amending" in w for w in audit["warnings"])
    assert not inspect_authority(dict(source, text="Changed"), "Sindh", kb)["matched"]
    row = kb.show("1:page:1")
    audit = inspect_authority(dict(text=row["text"], provenance=row), "Sindh", kb)
    assert "A later edition is indexed." in audit["warnings"]
    assert not inspect_authority(dict(text=row["text"], provenance=row), "Sindh", kb, "1999-01-01")["matched"]
