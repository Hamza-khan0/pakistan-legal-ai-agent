"""Where the system finds its data and model bundles. Each path can be overridden by an environment variable or a line in .env."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
MAX_DOCUMENT_BYTES = 500 * 1024**2

# .env at the top of the repository holds the API key and names the models. It is not committed.
# A variable already set in the environment wins over the file.
ENV_FILE = REPO / ".env"
try:
    from dotenv import load_dotenv
    load_dotenv(ENV_FILE)
except ImportError:
    pass


def _path(variable, default):
    value = (os.environ.get(variable) or "").strip()
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else REPO / path      # a relative path in .env starts at the repository


# The statute catalogue Model 2 and Model 3 were trained on, and the training queries behind the
# citing-context ranker.
KNOWLEDGE = _path("LEGAL_AI_KNOWLEDGE", DATA / "Legal Library Index" / "knowledge.sqlite")
MODEL2_RELEASE = _path("LEGAL_AI_MODEL2_RELEASE", DATA / "Model 2 Training Data" / "Release 2")

MODEL1_CHECKPOINTS = _path("LEGAL_AI_MODEL1_CHECKPOINTS", REPO / "models" / "model_1" / "Trained Checkpoints" / "bert" / "first-run")
MODEL1_BUNDLE = _path("LEGAL_AI_MODEL1", MODEL1_CHECKPOINTS / "Inference")
MODEL2_BUNDLE = _path("LEGAL_AI_MODEL2", REPO / "models" / "model_2" / "Training Checkpoints" / "bert-release3" / "Inference")
MODEL3_BUNDLE = _path("LEGAL_AI_MODEL3", REPO / "models" / "model_3" / "Training Checkpoints" / "bert-release1" / "Inference")

# Cached search indexes (embeddings). Rebuilt automatically when the catalogue or model changes.
INDEX = _path("LEGAL_AI_INDEX", DATA / "Legal Library Index")

# Sentence-embedding model for meaning-based search. "none" turns vector search off.
EMBEDDING_MODEL = os.environ.get("LEGAL_AI_EMBEDDING", "Qwen/Qwen3-Embedding-0.6B")

# Lawyers' corrections to the system's reports (python -m legal_ai.review). Holds case details, so it stays out of Git.
FEEDBACK = _path("LEGAL_AI_FEEDBACK", DATA / "Lawyer Feedback" / "feedback.jsonl")

# Saved case runs (python -m legal_ai.system and the interface): the graph's state after every step, so a
# case survives a restart and can pause for the lawyer. Holds case details, so it stays out of Git.
RUNS = _path("LEGAL_AI_RUNS", DATA / "Case Runs" / "runs.sqlite")
