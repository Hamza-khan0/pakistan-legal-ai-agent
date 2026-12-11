"""Research issues: from Model 1's labels (through issue_catalogue.json) or supplied directly."""
import json
from dataclasses import dataclass, field
from pathlib import Path

CATALOGUE = Path(__file__).with_name("issue_catalogue.json")


@dataclass
class Issue:
    hypothesis: str                      # the claim Models 2 and 3 test
    question: str                        # the research question in plain words
    acts: list = field(default_factory=list)            # library Acts to favour
    beyond_library: list = field(default_factory=list)  # enactments the library lacks
    label: str | None = None             # Model 1 label, when it came from Model 1
    score: float | None = None           # Model 1 probability
    note: str | None = None


def load_catalogue(path=CATALOGUE):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported issue catalogue")
    return data["issues"]


def check_coverage(catalogue, model1_labels, library_acts):
    """Every Model 1 issue label must have an entry, and every favoured Act must be in the library."""
    missing = sorted(set(model1_labels) - set(catalogue))
    if missing:
        raise ValueError(f"issue_catalogue.json has no entry for Model 1 labels: {', '.join(missing)}")
    unknown = sorted({a for entry in catalogue.values() for a in entry["acts"]} - set(library_acts))
    if unknown:
        raise ValueError(f"issue_catalogue.json names Acts the library does not hold: {', '.join(unknown)}")


UNSURE_ISSUES = 2        # issues kept when Model 1 is not confident of any


def from_model1(scores, catalogue, threshold=0.5, limit=4):
    """The implicit issues Model 1 scores at or above `threshold`, most likely first, at most `limit`.
    When none reaches the threshold, the two most likely issues are kept and marked as such: on
    Model 1's test cases the right issue is among its top two 98% of the time, against 91% for its top one."""
    ranked = sorted(scores.items(), key=lambda pair: -pair[1])
    chosen = [(label, p) for label, p in ranked if p >= threshold][:limit]
    note = None
    if not chosen and ranked:
        chosen = ranked[:min(UNSURE_ISSUES, limit)]
        note = f"below Model 1's {threshold:.2f} threshold; kept as one of its {len(chosen)} most likely issues"
    return [Issue(hypothesis=catalogue[label]["hypothesis"], question=catalogue[label]["question"],
                  acts=list(catalogue[label]["acts"]), beyond_library=list(catalogue[label]["beyond_library"]),
                  label=label, score=p, note=note) for label, p in chosen]


def supplied(entry):
    """An issue given by the user: a hypothesis string or a dict with hypothesis, question and acts."""
    if isinstance(entry, str):
        entry = {"hypothesis": entry}
    hypothesis = entry["hypothesis"].strip()
    if not hypothesis:
        raise ValueError("A supplied issue needs a hypothesis.")
    return Issue(hypothesis=hypothesis, question=entry.get("question") or hypothesis,
                 acts=list(entry.get("acts", [])), beyond_library=list(entry.get("beyond_library", [])),
                 note="supplied by the user")


def fact_request(label):
    """Model 1's missing-fact label as a request to the client."""
    return "Ask the client for: " + label.replace("_", " ")
