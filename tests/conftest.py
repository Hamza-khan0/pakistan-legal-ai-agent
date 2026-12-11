"""Shared fixtures: tiny randomly initialised model bundles that use the real BERT uncased tokenizer."""
import ast
import json
import shutil
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from transformers import BertConfig

from legal_ai import config as paths
from legal_ai.models.common import ACTS, digest_file

REPO = paths.REPO
TOKENIZER = paths.MODEL1_CHECKPOINTS / "Tokenizer"
NOTEBOOKS = {
    1: REPO / "models" / "model_1" / "Model 1 - Pragmatic Legal Inference.ipynb",
    2: REPO / "models" / "model_2" / "Model 2 - Legal Applicability Reranker.ipynb",
    3: REPO / "models" / "model_3" / "Model 3 - Evidence Sufficiency Gate.ipynb",
}
MODEL1_DATA = REPO / "data" / "Model 1 Training Data" / "Release 1" / "training.json"


def tiny_config():
    return BertConfig(vocab_size=30522, hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
                      intermediate_size=64, max_position_embeddings=512)


def notebook_source(number):
    nb = json.loads(NOTEBOOKS[number].read_text(encoding="utf-8"))
    return "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def notebook_definitions(number, names, namespace):
    """Execute only the named top-level classes and functions of a notebook in `namespace`."""
    tree = ast.parse(notebook_source(number))
    chosen = [node for node in tree.body
              if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    missing = set(names) - {node.name for node in chosen}
    assert not missing, f"Notebook {number} no longer defines {missing}"
    exec(compile(ast.Module(body=chosen, type_ignores=[]), f"notebook-{number}", "exec"), namespace)
    return namespace


def notebook_constant(number, name):
    for node in ast.parse(notebook_source(number)).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
                if isinstance(target, ast.Tuple) and name in [t.id for t in target.elts if isinstance(t, ast.Name)]:
                    values = ast.literal_eval(node.value)
                    return values[[t.id for t in target.elts].index(name)]
    raise KeyError(name)


@pytest.fixture(scope="session")
def tokenizer_dir():
    if not TOKENIZER.is_dir():
        pytest.skip("Model 1 tokenizer folder not present")
    return TOKENIZER


def _write_bundle(folder, model, meta, tokenizer_dir):
    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(folder / "model.safetensors"))
    shutil.copytree(tokenizer_dir, folder / "Tokenizer")
    meta["weight_sha256"] = digest_file(folder / "model.safetensors")
    (folder / "model.json").write_text(json.dumps(meta), encoding="utf-8")
    return folder


@pytest.fixture(scope="session")
def model2_bundle(tmp_path_factory, tokenizer_dir):
    from legal_ai.models import model2
    torch.manual_seed(2)
    config = tiny_config()
    model = model2.build(config)
    signature = {"labels": {h: list(v) for h, v in model2.HEAD_LABELS.items()},
                 "fusion": [model2.FUSION_BLOCKS, model2.FUSION_HEADS, model2.ALIGNMENT_DIM],
                 "encoder": json.loads(config.to_json_string())}
    return _write_bundle(tmp_path_factory.mktemp("m2") / "Inference", model, {"signature": signature}, tokenizer_dir)


@pytest.fixture(scope="session")
def model3_bundle(tmp_path_factory, tokenizer_dir):
    from legal_ai.models import model3
    torch.manual_seed(3)
    config = tiny_config()
    model = model3.build(config)
    signature = {"acts": list(ACTS), "stances": list(model3.STANCES),
                 "fusion": [model3.FUSION_BLOCKS, model3.FUSION_HEADS, model3.SET_LAYERS],
                 "encoder": json.loads(config.to_json_string())}
    thresholds = {"authority_gap": 0.5, "fact_gap": 0.5, "include": 0.5, "unsupported": 0.5}
    return _write_bundle(tmp_path_factory.mktemp("m3") / "Inference", model,
                         {"signature": signature, "thresholds": thresholds}, tokenizer_dir)


@pytest.fixture(scope="session")
def model1_catalog():
    if not MODEL1_DATA.is_file():
        pytest.skip("Model 1 training data not present")
    return json.loads(MODEL1_DATA.read_text(encoding="utf-8"))["label_catalog"]


@pytest.fixture(scope="session")
def model1_bundle(tmp_path_factory, tokenizer_dir, model1_catalog):
    from legal_ai.models import model1
    torch.manual_seed(1)
    config = tiny_config()
    model = model1.build(config, model1_catalog, with_pooler=True)
    meta = {"encoder": json.loads(config.to_json_string()), "with_pooler": True, "catalog": model1_catalog,
            "limits": [model1.FACTS_LIMIT, model1.CONTEXT_LIMIT]}
    return _write_bundle(tmp_path_factory.mktemp("m1") / "Inference", model, meta, tokenizer_dir)


@pytest.fixture(scope="session")
def library():
    if not (paths.MODEL2_RELEASE / "authorities.jsonl").is_file():
        pytest.skip("Model 2 Release 2 not present")
    from legal_ai.library import LegalLibrary
    return LegalLibrary(embedding_model="none")
