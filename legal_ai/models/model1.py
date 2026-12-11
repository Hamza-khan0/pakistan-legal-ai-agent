"""Model 1 · Pragmatic Legal Inference: which issues, remedies and missing facts a case raises.

Ported from models/model_1/Model 1 - Pragmatic Legal Inference.ipynb. The notebook saves training
checkpoints only; `export_checkpoint` turns the newest verified one into an Inference bundle.

    python -m legal_ai.models.model1      # writes <checkpoint folder>/Inference
"""
import argparse
import json
import shutil
import uuid
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoTokenizer, BertConfig, BertModel

from .. import config as paths
from ..text import windows
from .common import BundleError, attention_pool, device, digest_file, read_bundle, require

HEADS = ("domains", "implicit_issues", "possible_remedies", "missing_facts")
FIELDS = ("objective", "jurisdiction", "procedural_stage")
FACTS_LIMIT, CONTEXT_LIMIT = 256, 96
ATTENTION_HEADS = 8


class Direction(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.attention = nn.MultiheadAttention(d, heads, dropout=0.1, batch_first=True)
        self.feedforward = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(.1), nn.Linear(4 * d, d))
        self.dropout = nn.Dropout(.1)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, query, memory, memory_mask):
        update = self.attention(query, memory, memory, key_padding_mask=~memory_mask.bool(), need_weights=False)[0]
        x = self.norm1(query + self.dropout(update))
        return self.norm2(x + self.dropout(self.feedforward(x)))


class PLIN(nn.Module):
    def __init__(self, make_encoder, attention_heads, catalog):
        super().__init__()
        self.facts, self.context = make_encoder(), make_encoder()
        d = self.facts.config.hidden_size
        self.blocks = nn.ModuleList([nn.ModuleList([Direction(d, attention_heads), Direction(d, attention_heads)])
                                     for _ in range(2)])
        self.pool = nn.ModuleList([nn.Linear(d, 1), nn.Linear(d, 1)])
        self.outputs = nn.ModuleDict({h: nn.Linear(2 * d, len(catalog[h])) for h in HEADS})

    def pooled(self, fact_tokens, context_tokens):
        """The fused facts-and-context vector the four heads read."""
        f = self.facts(**fact_tokens).last_hidden_state
        c = self.context(**context_tokens).last_hidden_state
        fm, cm = fact_tokens["attention_mask"], context_tokens["attention_mask"]
        for fc, cf in self.blocks:
            f, c = fc(f, c, cm), cf(c, f, fm)
        return torch.cat([attention_pool(x, mask, scorer) for x, mask, scorer in zip((f, c), (fm, cm), self.pool)], dim=-1)

    def forward(self, fact_tokens, context_tokens):
        both = self.pooled(fact_tokens, context_tokens)
        return {h: layer(both) for h, layer in self.outputs.items()}


def encoder_config_from(weights, prefix="facts."):
    """Rebuild the BERT configuration from the saved tensor shapes (the notebook loads bert-base-uncased)."""
    embedding = weights[prefix + "embeddings.word_embeddings.weight"]
    hidden = embedding.shape[1]
    layers = 1 + max(int(k[len(prefix + "encoder.layer."):].split(".")[0])
                     for k in weights if k.startswith(prefix + "encoder.layer."))
    return BertConfig(vocab_size=embedding.shape[0], hidden_size=hidden, num_hidden_layers=layers,
                      num_attention_heads=max(1, hidden // 64),
                      intermediate_size=weights[prefix + "encoder.layer.0.intermediate.dense.weight"].shape[0],
                      max_position_embeddings=weights[prefix + "embeddings.position_embeddings.weight"].shape[0],
                      type_vocab_size=weights[prefix + "embeddings.token_type_embeddings.weight"].shape[0])


def build(encoder_config, catalog, with_pooler):
    return PLIN(lambda: BertModel(encoder_config, add_pooling_layer=with_pooler), ATTENTION_HEADS, catalog)


def export_checkpoint(checkpoints=paths.MODEL1_CHECKPOINTS, output=None):
    """Write an Inference bundle from the newest training checkpoint whose SHA-256 marker matches."""
    checkpoints = Path(checkpoints)
    output = Path(output) if output else checkpoints / "Inference"
    for marker in sorted(checkpoints.glob("step-*.sha256"), reverse=True):
        payload = marker.with_suffix(".pt")
        if payload.is_file() and digest_file(payload) == marker.read_text(encoding="ascii").strip():
            break
    else:
        raise BundleError(f"No verified Model 1 checkpoint in {checkpoints}")
    try:
        state = torch.load(payload, map_location="cpu", weights_only=True, mmap=True)
    except Exception:
        # Older checkpoints pickle the Python RNG state; they were written by the user's own notebook run.
        state = torch.load(payload, map_location="cpu", weights_only=False, mmap=True)
    weights, run = state["model"], state["config"]
    require(set(run["catalog"]) == set(HEADS), "Checkpoint label catalogue has unexpected heads.")
    encoder_config = encoder_config_from(weights)
    with_pooler = "facts.pooler.dense.weight" in weights
    model = build(encoder_config, run["catalog"], with_pooler)
    model.load_state_dict(weights, strict=True)
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / f".weights-{uuid.uuid4().hex}.partial"
    try:
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(temporary))
        (output / "model.safetensors").unlink(missing_ok=True)
        temporary.replace(output / "model.safetensors")
    finally:
        temporary.unlink(missing_ok=True)
    shutil.copytree(checkpoints / "Tokenizer", output / "Tokenizer", dirs_exist_ok=True)
    metadata = {
        "model": "Model 1 · Pragmatic Legal Inference", "source_checkpoint": payload.name,
        "source_sha256": marker.read_text(encoding="ascii").strip(), "step": state["step"],
        "backbone": run["backbone"], "encoder": json.loads(encoder_config.to_json_string()), "with_pooler": with_pooler,
        "catalog": run["catalog"], "limits": [FACTS_LIMIT, CONTEXT_LIMIT], "attention_heads": ATTENTION_HEADS,
        "thresholds_note": "Thresholds were not calibrated in training; 0.5 is the notebook default.",
        "weight_sha256": digest_file(output / "model.safetensors"),
    }
    (output / "model.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return output


class IssueFinder:
    """Loaded Model 1 bundle."""

    def __init__(self, folder=paths.MODEL1_BUNDLE, run_on=None):
        folder = Path(folder)
        meta = read_bundle(folder)
        require(meta["limits"] == [FACTS_LIMIT, CONTEXT_LIMIT], "Model 1 bundle has different input limits.")
        self.catalog = meta["catalog"]
        # Per-head decision thresholds, present once the heads have been calibrated on validation data.
        self.thresholds = {h: float(meta.get("thresholds", {}).get(h, 0.5)) for h in HEADS}
        self.calibrated = "thresholds" in meta
        self.device = run_on or device()
        self.model = build(BertConfig.from_dict(meta["encoder"]), self.catalog, meta["with_pooler"])
        self.model.load_state_dict(load_file(str(folder / "model.safetensors"), device="cpu"), strict=True)
        self.model.to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(folder / "Tokenizer", local_files_only=True, use_fast=True)

    @torch.inference_mode()
    def scores(self, facts, objective=None, jurisdiction=None, procedural_stage=None):
        """Every label's probability. Facts longer than the model's limit are read in consecutive
        windows of whole sentences and each label keeps its highest score."""
        require(isinstance(facts, str) and facts.strip(), "Provide the case facts.")
        context = " | ".join(k + ": " + (v or "unknown") for k, v in zip(FIELDS, (objective, jurisdiction, procedural_stage)))
        context_tokens = self.tokenizer([context], padding=True, truncation=False, return_token_type_ids=False,
                                        return_tensors="pt")
        require(context_tokens.input_ids.shape[1] <= CONTEXT_LIMIT, f"Objective, jurisdiction and stage exceed {CONTEXT_LIMIT} tokens.")
        best = {h: [0.0] * len(self.catalog[h]) for h in HEADS}
        parts = windows(self.tokenizer, facts, FACTS_LIMIT)
        for part in parts:
            fact_tokens = self.tokenizer([part], padding=True, truncation=False, return_token_type_ids=False,
                                         return_tensors="pt")
            outputs = self.model(fact_tokens.to(self.device), context_tokens.to(self.device))
            for h, logits in outputs.items():
                best[h] = [max(a, b) for a, b in zip(best[h], logits[0].float().sigmoid().tolist())]
        return {h: dict(zip(self.catalog[h], best[h])) for h in HEADS}, len(parts)


def main():
    parser = argparse.ArgumentParser(description="Export Model 1's newest verified training checkpoint as an Inference bundle.")
    parser.add_argument("--checkpoints", type=Path, default=paths.MODEL1_CHECKPOINTS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print("Wrote", export_checkpoint(args.checkpoints, args.output))


if __name__ == "__main__":
    main()
