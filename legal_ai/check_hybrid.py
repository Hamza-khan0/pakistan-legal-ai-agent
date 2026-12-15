"""Offline acceptance check using the local corpus and trained checkpoints."""
import json

from .contracts import add_evidence
from .pipeline import Case, Pipeline


def check():
    pipeline = Pipeline.load()
    result = pipeline.run(Case(
        "The bank dishonoured a cheque issued to repay a loan. The accused seeks bail in Karachi.",
        jurisdiction="Sindh",
        issues=["Is bail available under section 497 CrPC for a dishonoured cheque under section 489-F PPC?"],
    ))
    issue = result["issues"][0]
    trace = issue["rounds"][0]["retrieval"]
    for channel in ("dense", "lexical", "graph", "cross_domain", "adverse"):
        if not trace.get("hits", {}).get(channel):
            raise RuntimeError(f"No hits from {channel}")
    add_evidence({"authorities": {}, "issues": []}, issue, "acceptance check")
    verified = []
    for group in issue["final"]["package"].values():
        for item in group:
            source = item["provenance"]
            ref = source.get("complete_ref", source["ref"])
            if pipeline.library.store.show(ref)["text"] != item.get("complete_text", item["passage"]):
                raise ValueError(f"Source mismatch for {ref}")
            verified.append(item["citation"])
    if not verified:
        raise RuntimeError("Empty evidence package")
    return dict(components=result["components"], retrieval=trace, verified=verified)


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
