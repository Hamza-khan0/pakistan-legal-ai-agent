"""Pieces shared by the three model ports.

The architectures are copied from the training notebooks so the exported weights load with
strict=True. tests/test_parity.py checks them against the notebooks' own class definitions.
"""
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

# Model 3's label vocabulary; Model 2's statute catalogue uses the same Act codes.
ACTS = ("constitution", "ppc", "crpc", "cpc", "qso", "ito2001", "customs", "salestax",
        "excise", "landacq", "ni", "tpa", "case_law")
ACT_NAMES = {"constitution": "Constitution of Pakistan", "ppc": "Pakistan Penal Code", "crpc": "Code of Criminal Procedure",
             "cpc": "Code of Civil Procedure", "qso": "Qanun-e-Shahadat Order", "ito2001": "Income Tax Ordinance 2001",
             "customs": "Customs Act", "salestax": "Sales Tax Act", "excise": "Federal Excise Act",
             "landacq": "Land Acquisition Act", "ni": "Negotiable Instruments Act", "tpa": "Transfer of Property Act",
             "case_law": "case law"}
ACT_BY_NAME = {name: code for code, name in ACT_NAMES.items()}


class BundleError(RuntimeError):
    """A model bundle is missing, damaged or was built for a different architecture."""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_bundle(folder, weights_key="weight_sha256"):
    """Read and verify an Inference bundle: model.json, model.safetensors and a Tokenizer folder."""
    folder = Path(folder)
    if not (folder / "model.json").is_file() or not (folder / "model.safetensors").is_file():
        raise BundleError(f"No model bundle at {folder}")
    config = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    if digest_file(folder / "model.safetensors") != config[weights_key]:
        raise BundleError(f"Weights failed verification: {folder / 'model.safetensors'}")
    if not (folder / "Tokenizer").is_dir():
        raise BundleError(f"Tokenizer folder missing: {folder / 'Tokenizer'}")
    return config


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CrossAttention(nn.Module):
    """One direction of Model 2's and Model 3's bidirectional cross-attention block."""

    def __init__(self, width, heads):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, dropout=0.1, batch_first=True)
        self.feed_forward = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                          nn.Dropout(0.1), nn.Linear(4 * width, width))
        self.attention_norm = nn.LayerNorm(width)
        self.output_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(0.1)

    def forward(self, query, memory, mask):
        update, _ = self.attention(query, memory, memory, key_padding_mask=~mask.bool(), need_weights=False)
        query = self.attention_norm(query + self.dropout(update))
        return self.output_norm(query + self.dropout(self.feed_forward(query)))


def attention_pool(tokens, mask, gate):
    weights = gate(tokens).squeeze(-1).masked_fill(~mask.bool(), float("-inf")).softmax(-1)
    return (weights.unsqueeze(-1) * tokens).sum(dim=1)
