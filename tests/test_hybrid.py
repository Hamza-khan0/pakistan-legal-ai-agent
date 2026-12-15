"""No external model or client record is needed for these retrieval tests."""
from types import SimpleNamespace

import numpy as np

from legal_ai.knowledge.dense import Dense
from legal_ai.knowledge.hybrid import contrary, fuse, graph, plan


def test_cosine_scope_and_act_filter():
    dense = Dense.__new__(Dense)
    dense.matrix = np.array([[1, 0], [.8, .6], [.6, .8], [-1, 0]])
    dense.encoder = SimpleNamespace(encode=lambda text: np.array([1, 0]))
    dense.rows = [dict(ref=i, family=f, jurisdiction=j, kind="section") for i, (f, j) in enumerate(
        [("a", "Punjab"), ("b", "Sindh"), ("a", "Federal"), ("a", "Sindh")])]
    assert dense.search("example", ("Sindh", "Federal"), (), 3) == [1, 2]
    assert dense.search("example", ("Sindh", "Federal"), ("a",), 3) == [2]
    dense.add_contexts([("linked", "Federal", "a", "example"), ("other", "Punjab", "a", "example")])
    assert dense.search("example", ("Sindh", "Federal"), ("a",), 3) == ["linked", 2]


def test_allocations_respond_to_probabilities_and_hypotheses():
    a = plan("a house", "forged deed", {"property": .95}, 50)
    b = plan("a house", "forged deed", {"criminal_evidence": .99}, 50)
    assert sum(a.values()) == sum(b.values()) == 50
    assert a["property"] > b["property"]
    assert "documentary_evidence" in b
    assert contrary("grant bail") != contrary("refuse bail")


def test_two_hops_and_no_cycles_or_out_of_scope_bridges():
    edges = {"a": ["b", "x"], "b": ["a", "c"], "c": ["d"], "x": ["y"]}
    def links(ref, limit):
        return [dict(ref=r, relation="citation_candidate", outgoing=1, evidence_start=1, evidence_stop=9,
                     jurisdiction="Punjab" if r == "x" else "Sindh", family="case") for r in edges[ref]]

    store = SimpleNamespace(links=links)
    refs, paths = graph(store, ["a"], ("Sindh",), None, (), 10)
    assert refs == ["b", "c"] and len(paths["c"]) == 2
    assert graph(store, ["a"], ("Sindh",), None, {"b"}, 10)[0] == []


def test_fusion_protects_adverse_and_cross_domain_candidates():
    refs = list("abcdefghij")
    channels = {"lexical": refs, "dense": refs, "graph": ["a"],
                "adverse": ["minority"], "cross_domain": ["alternate"]}
    found = dict(fuse(channels, 5))
    assert len(found) == 5 and {"minority", "alternate"} <= found.keys()
    assert found["a"]["ranks"] == {"lexical": 1, "dense": 1, "graph": 1}
