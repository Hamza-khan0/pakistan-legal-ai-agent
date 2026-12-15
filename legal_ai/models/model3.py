"""Model 3 · Evidence Sufficiency Gate: is the ranked evidence enough for an issue?

Ported from models/model_3/Model 3 - Evidence Sufficiency Gate.ipynb (`SufficiencyModel`, `assess`).
`StandInGate` takes Model 3's place until its trained bundle exists: it packages Model 2's top
authorities with the same result shape but never claims the evidence is sufficient.
"""
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from transformers import AutoTokenizer, BertConfig, BertModel

from .. import config as paths
from .common import ACT_NAMES, ACTS, CrossAttention, attention_pool, device, read_bundle, require

STANCES = ("adverse", "neutral", "supporting")
DECISIONS = ("sufficient", "missing_authority", "missing_fact", "missing_authority_and_fact")
QUERY_LIMIT, AUTHORITY_LIMIT = 256, 384
FUSION_BLOCKS, FUSION_HEADS, SET_LAYERS = 2, 8, 2
MAX_PACKAGE = 6          # Model 3 was trained on packages of 2-6 authorities
MAX_RETRIES = 2


class SufficiencyModel(nn.Module):
    def __init__(self, fact_encoder, legal_encoder, blocks, heads, set_layers):
        super().__init__()
        self.fact_encoder, self.legal_encoder = fact_encoder, legal_encoder
        width = fact_encoder.config.hidden_size
        require(width == legal_encoder.config.hidden_size, "Encoder widths differ.")
        self.blocks = nn.ModuleList(
            nn.ModuleList((CrossAttention(width, heads), CrossAttention(width, heads))) for _ in range(blocks)
        )
        self.query_pool, self.authority_pool = nn.Linear(width, 1), nn.Linear(width, 1)
        self.item_projection = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.LayerNorm(width))
        self.issue_projection = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.LayerNorm(width))
        self.package_token = nn.Parameter(torch.zeros(1, 1, width))
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.1, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.set_encoder = nn.TransformerEncoder(layer, set_layers, enable_nested_tensor=False)
        self.set_norm = nn.LayerNorm(width)
        self.authority_gap = nn.Linear(width, 1)
        self.fact_gap = nn.Linear(width, 1)
        self.missing_acts = nn.Linear(width, len(ACTS))
        self.include = nn.Linear(width, 1)
        self.unsupported = nn.Linear(width, 1)
        self.stance = nn.Linear(width, len(STANCES))

    def forward(self, query, legal):
        facts = self.fact_encoder(**query).last_hidden_state
        authority = self.legal_encoder(**legal).last_hidden_state
        qmask, amask = query["attention_mask"], legal["attention_mask"]
        n = authority.shape[0]
        issue = attention_pool(facts, qmask, self.query_pool)
        facts, qmask_n = facts.expand(n, -1, -1), qmask.expand(n, -1)
        for fact_cross, legal_cross in self.blocks:
            facts, authority = fact_cross(facts, authority, amask), legal_cross(authority, facts, qmask_n)
        items = self.item_projection(torch.cat((attention_pool(facts, qmask_n, self.query_pool),
                                                attention_pool(authority, amask, self.authority_pool)), dim=-1))
        token = self.package_token + self.issue_projection(issue)[:, None, :]
        encoded = self.set_norm(self.set_encoder(torch.cat((token, items[None]), dim=1)))[0]
        package, items = encoded[:1], encoded[1:]
        return {
            "authority_gap": self.authority_gap(package).squeeze(-1), "fact_gap": self.fact_gap(package).squeeze(-1),
            "missing_acts": self.missing_acts(package), "include": self.include(items).squeeze(-1),
            "unsupported": self.unsupported(items).squeeze(-1), "stance": self.stance(items),
        }


def build(encoder_config):
    return SufficiencyModel(BertModel(encoder_config, add_pooling_layer=False),
                            BertModel(encoder_config, add_pooling_layer=False),
                            FUSION_BLOCKS, FUSION_HEADS, SET_LAYERS)


def heading(text, words=12):
    clipped = " ".join(text.split()[:words])
    return clipped + ("…" if len(text.split()) > words else "")


def _reference(authority):
    return {"citation": authority.citation, "act": authority.act, "url": authority.url, "page": authority.page,
            "document_id": authority.document_id, "page_char_start": authority.page_char_start,
            "truncated": authority.truncated}


def _decide(authority_gap, fact_gap, kept, acts, issue, questions, retries_used, max_retries):
    """The diagram's branches: search again, ask the client, or qualify once retries run out."""
    exhausted = retries_used >= max_retries
    actions = []
    if authority_gap:
        if exhausted:
            actions.append({"kind": "qualify", "text": "qualify or withhold the conclusion: an essential authority is still missing"})
        elif kept:
            actions.append({"kind": "search_narrower", "acts": acts,
                            "text": "search again, narrower: " + ", ".join(ACT_NAMES[a] for a in acts)})
        else:
            actions.append({"kind": "search_broader", "text": "search again, broader: no retrieved authority fits the issue"})
    if fact_gap:
        actions.append({"kind": "qualify", "text": "qualify or withhold the conclusion: facts are still missing"} if exhausted
                       else {"kind": "clarify", "text": "ask for clarification", "questions": questions})
    if not actions:
        actions.append({"kind": "proceed", "text": "proceed to analysis"})
    return actions


class SufficiencyGate:
    """Loaded Model 3 bundle."""

    name = "Model 3"

    def __init__(self, folder=paths.MODEL3_BUNDLE, run_on=None):
        folder = Path(folder)
        meta = read_bundle(folder)
        signature = meta["signature"]
        require(signature["acts"] == list(ACTS) and signature["stances"] == list(STANCES), "Model 3 bundle label order differs.")
        require(signature["fusion"] == [FUSION_BLOCKS, FUSION_HEADS, SET_LAYERS], "Model 3 bundle architecture differs.")
        self.thresholds = meta["thresholds"]
        # Whether the gate's decisions held up on packages the pipeline itself built
        # (python -m legal_ai.evaluate_gate check --write). An unmeasured bundle is not relied on.
        self.deployed_check = meta.get("deployed_check")
        self.reliable = bool(self.deployed_check and self.deployed_check.get("reliable"))
        self.device = run_on or device()
        self.model = build(BertConfig.from_dict(signature["encoder"]))
        self.model.load_state_dict(load_file(str(folder / "model.safetensors"), device="cpu"), strict=True)
        self.model.to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(folder / "Tokenizer", local_files_only=True, use_fast=True)

    @torch.inference_mode()
    def assess(self, facts, issue, evidence, ranked=None, retries_used=0, max_retries=MAX_RETRIES):
        """evidence: the library Authority records Model 2 ranked highest for this issue (at most six)."""
        require(bool(facts.strip()) and bool(issue.strip()), "Supply the facts and the issue.")
        require(1 <= len(evidence) <= MAX_PACKAGE, f"Supply 1-{MAX_PACKAGE} authorities.")
        require(len({a.id for a in evidence}) == len(evidence), "Authority IDs must be unique.")
        query = self.tokenizer(facts, issue, truncation=False, return_tensors="pt")
        require(query["input_ids"].shape[1] <= QUERY_LIMIT, f"Facts and issue exceed {QUERY_LIMIT} tokens.")
        legal = self.tokenizer([a.text for a in evidence], padding=True, truncation=False, return_tensors="pt")
        require(legal["input_ids"].shape[1] <= AUTHORITY_LIMIT, f"An authority exceeds {AUTHORITY_LIMIT} tokens.")
        out = self.model(query.to(self.device), legal.to(self.device))
        t = self.thresholds
        p_authority = float(out["authority_gap"].float().sigmoid())
        p_fact = float(out["fact_gap"].float().sigmoid())
        missing = out["missing_acts"].float().sigmoid()[0].tolist()
        stance = out["stance"].float().softmax(-1)
        items = []
        for authority, include, unsupported, probabilities in zip(
                evidence, out["include"].float().sigmoid().tolist(), out["unsupported"].float().sigmoid().tolist(), stance):
            k = int(probabilities.argmax())
            items.append({"authority_id": authority.id, **_reference(authority), "heading": heading(authority.text),
                          "passage": authority.text, "include": include, "facts_unsupported": unsupported,
                          "facts_support": "not established" if unsupported >= t["unsupported"] else "established",
                          "stance": STANCES[k], "stance_probability": float(probabilities[k])})
        authority_gap, fact_gap = p_authority >= t["authority_gap"], p_fact >= t["fact_gap"]
        acts = [ACTS[k] for k in sorted(range(len(ACTS)), key=lambda k: -missing[k])[:3]]
        kept = sorted((i for i in items if i["include"] >= t["include"]), key=lambda i: -i["include"])
        unsupported = [i for i in kept if i["facts_unsupported"] >= t["unsupported"]]
        questions = [f"Which facts establish what {i['citation']} requires: {i['heading']}" for i in unsupported]
        if fact_gap and not questions:
            questions.append(f"Which further facts bear on the issue: {issue}")
        return {
            "gate": self.name,
            "decision": DECISIONS[int(authority_gap) + 2 * int(fact_gap)],
            "probabilities": {"authority_gap": p_authority, "fact_gap": p_fact},
            "actions": _decide(authority_gap, fact_gap, kept, acts, issue, questions, retries_used, max_retries),
            "search_in": [{"act": a, "name": ACT_NAMES[a], "probability": missing[ACTS.index(a)]} for a in acts] if authority_gap else [],
            "package": {"supporting": [i for i in kept if i["stance"] == "supporting"],
                        "adverse": [i for i in kept if i["stance"] == "adverse"],
                        "neutral": [i for i in kept if i["stance"] == "neutral"],
                        "excluded": [i for i in items if i["include"] < t["include"]]},
            "facts_unsupported": unsupported,
            "open_questions": questions,
            "retries_used": retries_used,
        }


class StandInGate:
    """Used while Model 3's bundle is absent. It packages Model 2's top authorities with Model 2's
    stance and ingredient heads, and reports the decision as `unassessed`: sufficiency is not checked,
    so no search-again or clarification loop runs."""

    name = "stand-in (Model 3 not available)"

    def assess(self, facts, issue, evidence, ranked=None, retries_used=0, max_retries=MAX_RETRIES):
        require(bool(evidence), "Supply at least one authority.")
        by_id = {r["authority_id"]: r for r in ranked or []}
        items = []
        for authority in evidence:
            heads = by_id.get(authority.id, {}).get("heads", {})
            stance = heads.get("authority_stance", {})
            ingredients = heads.get("legal_ingredient_matching", {})
            label = max(stance, key=stance.get) if stance else "neutral"
            met = ingredients.get("met")
            items.append({"authority_id": authority.id, **_reference(authority), "heading": heading(authority.text),
                          "passage": authority.text, "include": None, "facts_unsupported": None if met is None else 1 - met,
                          "facts_support": "unassessed", "stance": label, "stance_probability": stance.get(label)})
        return {
            "gate": self.name,
            "decision": "unassessed",
            "probabilities": {},
            "actions": [{"kind": "proceed_unchecked",
                         "text": "proceed with caution: evidence sufficiency was not checked (Model 3 not loaded)"}],
            "search_in": [],
            "package": {"supporting": [i for i in items if i["stance"] == "supporting"],
                        "adverse": [i for i in items if i["stance"] == "adverse"],
                        "neutral": [i for i in items if i["stance"] == "neutral"],
                        "excluded": []},
            "facts_unsupported": [],
            "open_questions": [],
            "retries_used": retries_used,
        }
