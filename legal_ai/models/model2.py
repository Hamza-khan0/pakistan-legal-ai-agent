"""Model 2 · Legal Applicability Reranker: how well each retrieved authority fits the facts and issue.

Ported from models/model_2/Model 2 - Legal Applicability Reranker.ipynb. The query (facts with the
issue) is encoded once and fused with the candidates in batches; scores match the notebook's
one-at-a-time `rerank` up to floating-point rounding.
"""
import math
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from transformers import AutoTokenizer, BertConfig, BertModel

from .. import config as paths
from .common import CrossAttention, attention_pool, device, read_bundle, require

HEAD_LABELS = {
    "factual_applicability": ("distinguishable", "background", "direct"),
    "legal_ingredient_matching": ("not_met", "partly_met", "met", "unknown"),
    "exception_or_conflict": ("not_triggered", "triggered", "unknown"),
    "authority_stance": ("adverse", "neutral", "supporting"),
}
QUERY_LIMIT, AUTHORITY_LIMIT = 256, 384
FUSION_BLOCKS, FUSION_HEADS, ALIGNMENT_DIM = 2, 8, 64


class ApplicabilityModel(nn.Module):
    def __init__(self, fact_encoder, legal_encoder, blocks, heads, alignment_dim):
        super().__init__()
        self.fact_encoder, self.legal_encoder = fact_encoder, legal_encoder
        width = fact_encoder.config.hidden_size
        require(width == legal_encoder.config.hidden_size, "Encoder widths differ.")
        self.blocks = nn.ModuleList(
            nn.ModuleList((CrossAttention(width, heads), CrossAttention(width, heads))) for _ in range(blocks)
        )
        self.query_pool, self.authority_pool = nn.Linear(width, 1), nn.Linear(width, 1)
        self.heads = nn.ModuleDict({h: nn.Linear(2 * width, len(labels)) for h, labels in HEAD_LABELS.items()})
        self.applicability = nn.Linear(2 * width + sum(map(len, HEAD_LABELS.values())), 1)
        self.fact_alignment, self.legal_alignment = nn.Linear(width, alignment_dim), nn.Linear(width, alignment_dim)
        self.alignment_scale = math.sqrt(alignment_dim)

    def encode_query(self, query):
        return self.fact_encoder(**query).last_hidden_state

    def encode_authority(self, legal):
        return self.legal_encoder(**legal).last_hidden_state

    def forward(self, query, legal):
        return self.fuse(self.encode_query(query), query["attention_mask"],
                         self.encode_authority(legal), legal["attention_mask"])

    def fuse(self, facts, qmask, authority, amask):
        for fact_cross, legal_cross in self.blocks:
            facts, authority = fact_cross(facts, authority, amask), legal_cross(authority, facts, qmask)
        pooled = torch.cat((attention_pool(facts, qmask, self.query_pool),
                            attention_pool(authority, amask, self.authority_pool)), dim=-1)
        heads = {name: head(pooled) for name, head in self.heads.items()}
        features = torch.cat((pooled, *heads.values()), dim=-1)
        score = self.applicability(features).squeeze(-1)
        logits = self.fact_alignment(facts) @ self.legal_alignment(authority).transpose(1, 2)
        return score, heads, logits / self.alignment_scale


def build(encoder_config):
    return ApplicabilityModel(BertModel(encoder_config, add_pooling_layer=False),
                              BertModel(encoder_config, add_pooling_layer=False),
                              FUSION_BLOCKS, FUSION_HEADS, ALIGNMENT_DIM)


def _around(text, offsets, index):
    start, end = offsets[index]
    return {"token_span": [start, end], "context": text[max(0, start - 45):min(len(text), end + 45)]}


class Reranker:
    """Loaded Model 2 bundle."""

    def __init__(self, folder=paths.MODEL2_BUNDLE, run_on=None, batch=16):
        folder = Path(folder)
        meta = read_bundle(folder)
        signature = meta["signature"]
        require(signature["labels"] == {h: list(v) for h, v in HEAD_LABELS.items()}, "Model 2 bundle label order differs.")
        require(signature["fusion"] == [FUSION_BLOCKS, FUSION_HEADS, ALIGNMENT_DIM], "Model 2 bundle architecture differs.")
        self.device = run_on or device()
        self.model = build(BertConfig.from_dict(signature["encoder"]))
        self.model.load_state_dict(load_file(str(folder / "model.safetensors"), device="cpu"), strict=True)
        self.model.to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(folder / "Tokenizer", local_files_only=True, use_fast=True)
        self.batch = batch

    @torch.inference_mode()
    def rerank(self, facts, hypothesis, candidates):
        """Score (authority_id, text) candidates against the facts and hypothesis, best first.

        Each result has the applicability score, the four heads' probabilities and the fact and
        authority tokens the alignment head ties together most strongly."""
        require(bool(facts.strip()) and bool(hypothesis.strip()), "Supply facts and a legal hypothesis.")
        require(len({c for c, _ in candidates}) == len(candidates), "Candidate IDs must be unique.")
        if not candidates:
            return []
        query = self.tokenizer(facts, hypothesis, return_offsets_mapping=True, truncation=False)
        require(len(query["input_ids"]) <= QUERY_LIMIT, f"Facts and hypothesis exceed {QUERY_LIMIT} tokens.")
        q_offsets = query.pop("offset_mapping")
        q_valid = torch.tensor([s == 0 for s in query.sequence_ids()], device=self.device)
        q = {k: torch.tensor([v], device=self.device) for k, v in query.items()}
        facts_states = self.model.encode_query(q)
        results = []
        for begin in range(0, len(candidates), self.batch):
            chunk = candidates[begin:begin + self.batch]
            legal = self.tokenizer([text for _, text in chunk], padding=True, truncation=False,
                                   return_offsets_mapping=True, return_tensors="pt")
            require(legal["input_ids"].shape[1] <= AUTHORITY_LIMIT, f"An authority exceeds {AUTHORITY_LIMIT} tokens.")
            a_offsets = legal.pop("offset_mapping").tolist()
            a_valid = torch.tensor([[s == 0 for s in legal.sequence_ids(i)] for i in range(len(chunk))], device=self.device)
            legal = {k: v.to(self.device) for k, v in legal.items()}
            n = len(chunk)
            score, heads, alignment = self.model.fuse(facts_states.expand(n, -1, -1), q["attention_mask"].expand(n, -1),
                                                      self.model.encode_authority(legal), legal["attention_mask"])
            for i, (authority_id, text) in enumerate(chunk):
                mask = q_valid[:, None] & a_valid[i][None, :]
                selected = int(alignment[i].masked_fill(~mask, float("-inf")).argmax())
                fi, ai = divmod(selected, alignment.shape[2])
                results.append({
                    "authority_id": authority_id, "applicability_score": float(score[i]),
                    "heads": {h: {label: float(p) for label, p in zip(HEAD_LABELS[h], logits[i].float().softmax(-1))}
                              for h, logits in heads.items()},
                    "evidence": {"fact": _around(facts, q_offsets, fi), "authority": _around(text, a_offsets[i], ai)},
                })
        return sorted(results, key=lambda r: -r["applicability_score"])
