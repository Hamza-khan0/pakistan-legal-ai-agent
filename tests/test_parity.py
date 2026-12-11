"""The ported models must match the notebooks that trained them: same weights layout, same outputs."""
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import BertModel

from conftest import notebook_constant, notebook_definitions, tiny_config
from legal_ai.models import model1, model2, model3
from legal_ai.models.common import ACT_NAMES, ACTS, require

FACTS = ("The petitioner was arrested in an FIR for cheating. The complainant says a cheque for Rs. 500,000 "
         "was dishonoured. The petitioner says the cheque was given as security.")
ISSUE = "The accused should be released on bail."
AUTHORITIES = [("a", "Whoever dishonestly issues a cheque towards repayment of a loan which is dishonoured shall be punished."),
               ("b", "When any person accused of a non-bailable offence is arrested, he may be released on bail."),
               ("c", "A cheque is a bill of exchange drawn on a specified banker and payable on demand.")]


def same_state(port, original):
    a, b = port.state_dict(), original.state_dict()
    assert list(a) == list(b)
    assert all(a[k].shape == b[k].shape for k in a)


def test_constants_match_notebooks():
    assert notebook_constant(1, "HEADS") == model1.HEADS
    assert notebook_constant(1, "FIELDS") == model1.FIELDS
    assert notebook_constant(1, "LIMITS") == (model1.FACTS_LIMIT, model1.CONTEXT_LIMIT)
    assert notebook_constant(2, "HEAD_LABELS") == model2.HEAD_LABELS
    assert notebook_constant(2, "QUERY_LIMIT") == model2.QUERY_LIMIT
    assert notebook_constant(2, "AUTHORITY_LIMIT") == model2.AUTHORITY_LIMIT
    assert notebook_constant(2, "FUSION_BLOCKS") == model2.FUSION_BLOCKS
    assert notebook_constant(2, "ALIGNMENT_DIM") == model2.ALIGNMENT_DIM
    assert notebook_constant(3, "ACTS") == ACTS
    assert notebook_constant(3, "ACT_NAMES") == ACT_NAMES
    assert notebook_constant(3, "STANCES") == model3.STANCES
    assert notebook_constant(3, "DECISIONS") == model3.DECISIONS
    assert notebook_constant(3, "SET_LAYERS") == model3.SET_LAYERS
    assert notebook_constant(3, "MAX_RETRIES") == model3.MAX_RETRIES


def test_model1_matches_notebook(model1_catalog, tokenizer_dir):
    ns = notebook_definitions(1, {"Direction", "PLIN"}, {"nn": nn, "torch": torch, "F": F,
                                                         "catalog": model1_catalog, "HEADS": model1.HEADS})
    config = tiny_config()
    torch.manual_seed(0)
    port = model1.build(config, model1_catalog, with_pooler=True).eval()
    original = ns["PLIN"](lambda: BertModel(config), 8).eval()
    same_state(port, original)
    original.load_state_dict(port.state_dict(), strict=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    f = tok([FACTS], return_token_type_ids=False, return_tensors="pt")
    c = tok(["objective: bail | jurisdiction: Punjab | procedural_stage: unknown"], return_token_type_ids=False, return_tensors="pt")
    with torch.no_grad():
        a, b = port(f, c), original(f, c)
    assert all(torch.allclose(a[h], b[h], atol=1e-6) for h in model1.HEADS)


def test_model2_rerank_matches_notebook(model2_bundle):
    reranker = model2.Reranker(model2_bundle, run_on=torch.device("cpu"), batch=2)
    ns = {"nn": nn, "torch": torch, "math": math, "require": require, "HEAD_LABELS": model2.HEAD_LABELS,
          "QUERY_LIMIT": model2.QUERY_LIMIT, "AUTHORITY_LIMIT": model2.AUTHORITY_LIMIT, "DEVICE": torch.device("cpu")}
    notebook_definitions(2, {"CrossAttention", "ApplicabilityModel", "encode_pair", "around", "rerank"}, ns)
    original = ns["ApplicabilityModel"](reranker.model.fact_encoder, reranker.model.legal_encoder, 2, 8, 64)
    same_state(reranker.model, original)
    original.load_state_dict(reranker.model.state_dict(), strict=True)
    expected = ns["rerank"](original.eval(), reranker.tokenizer, FACTS, ISSUE, AUTHORITIES)
    got = reranker.rerank(FACTS, ISSUE, AUTHORITIES)      # batched in pairs, padded
    assert [r["authority_id"] for r in got] == [r["authority_id"] for r in expected]
    for g, e in zip(got, expected):
        assert math.isclose(g["applicability_score"], e["applicability_score"], abs_tol=1e-4)
        for head in model2.HEAD_LABELS:
            assert all(math.isclose(g["heads"][head][k], e["heads"][head][k], abs_tol=1e-4) for k in e["heads"][head])
        assert g["evidence"] == e["evidence"]


def test_model3_assess_matches_notebook(model3_bundle, library):
    gate = model3.SufficiencyGate(model3_bundle, run_on=torch.device("cpu"))
    ns = {"nn": nn, "torch": torch, "re": __import__("re"), "require": require, "ACTS": ACTS, "ACT_NAMES": ACT_NAMES,
          "STANCES": model3.STANCES, "DECISIONS": model3.DECISIONS, "UNASSESSED": -100, "MAX_RETRIES": model3.MAX_RETRIES,
          "QUERY_LIMIT": model3.QUERY_LIMIT, "AUTHORITY_LIMIT": model3.AUTHORITY_LIMIT, "DEVICE": torch.device("cpu"),
          "F": F}
    notebook_definitions(3, {"CrossAttention", "SufficiencyModel", "encode_query", "encode_authority", "collate",
                             "predict", "heading", "citation_for", "evidence_record", "assess"}, ns)
    original = ns["SufficiencyModel"](gate.model.fact_encoder, gate.model.legal_encoder, 2, 8, 2)
    same_state(gate.model, original)
    original.load_state_dict(gate.model.state_dict(), strict=True)
    evidence = [library.by_id[i] for i in ("statute:crpc:497", "statute:crpc:498", "statute:ppc:489F")]
    records = [{"id": a.id, "text": a.text, "citation": a.citation, "url": a.url, "page": a.page} for a in evidence]
    expected = ns["assess"](original.eval(), gate.tokenizer, FACTS, ISSUE, records, gate.thresholds)
    got = gate.assess(FACTS, ISSUE, evidence)
    assert got["decision"] == expected["decision"]
    for key in ("authority_gap", "fact_gap"):
        assert math.isclose(got["probabilities"][key], expected["probabilities"][key], abs_tol=1e-5)
    assert [a["text"] for a in got["actions"]] == expected["actions"]
    for part in ("supporting", "adverse", "neutral", "excluded"):
        assert [i["authority_id"] for i in got["package"][part]] == [i["authority_id"] for i in expected["package"][part]]
    assert got["open_questions"] == expected["open_questions"]
