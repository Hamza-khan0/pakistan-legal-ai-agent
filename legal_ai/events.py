"""The events a running case sends to an interface. This file is the whole contract between the
graph and anything that displays it: an interface renders these events and reads nothing else.

Every event is a plain dict with a `type` and the case's `thread_id`:

    run_started      a case, an answer or a follow-up message began running
    stage_started    {stage, label}             a graph node began
    stage_finished   {stage, label, summary}    a graph node ended; summary is a short dict of counts and names
    question         {questions}                the graph paused for the lawyer; answer with LegalSystem.answer
    report           {result}                   the verified report is ready (review.markdown renders it)
    reply            {text}                     a short answer to a follow-up message
    failed           {stage, message}           a step failed; LegalSystem.retry runs it again from the saved state
    run_finished     {status}                   "done", "waiting" (for an answer) or "failed"

To show something new on screen, add an event type or a summary field here, never a call into the graph.
"""
SPECIALIST = "_specialist"

LABELS = {
    "follow_up": "Reading your message",
    "read_inputs": "Reading the documents",
    "case_record": "Building the case record",
    "find_evidence": "Finding the issues and searching the library",
    "plan_research": "Planning further research",
    "reconcile": "Manager reconciling the specialists",
    "targeted_research": "Running the manager's targeted research",
    "ask_client": "Checking what to ask you",
    "draft": "Drafting",
    "verify": "Verifying citations and argument",
    "return_to_evidence": "Searching the library for a gap verification found",
    "report": "Preparing the report",
}


def label(stage):
    if stage.endswith(SPECIALIST):
        name = stage[: -len(SPECIALIST)]
        return "Opposing counsel at work" if name == "opposing" else f"{name.capitalize()} specialist at work"
    return LABELS.get(stage, stage)


def summary(stage, update):
    """What a finished stage produced, in a few counts and names an interface can show under its label."""
    update = update or {}
    if stage == "read_inputs":
        pages = update.get("pages", [])
        return {"pages": len(pages), "sources": sorted({p["source"] for p in pages}), "ocr_pages": sum(p["ocr"] for p in pages)}
    if stage == "case_record":
        facts = update["record"]["facts"]
        return {"facts": len(facts), **{s: sum(f["status"] == s for f in facts) for s in ("documented", "alleged", "disputed", "missing")},
                "unverified_quotations": sum(f["source_verified"] is False for f in facts)}
    if stage in ("find_evidence", "plan_research", "targeted_research", "return_to_evidence"):
        evidence = update.get("evidence") or {"issues": [], "authorities": {}}
        return {"issues": [i["question"] for i in evidence["issues"]], "authorities": len(evidence["authorities"])}
    if stage.endswith(SPECIALIST):
        (report,) = update["work"].values()
        return {"findings": len(report["findings"]), "gaps": len(report["gaps"])}
    if stage == "reconcile":
        reconciled = update["reconciled"]
        return {"positions": [{"issue": p["issue"], "strength": p["strength"]} for p in reconciled["positions"]],
                "research_requests": len(reconciled["research_requests"])}
    if stage == "draft":
        return {"paragraphs": sum(len(s["paragraphs"]) for s in update["drafted"]["sections"])}
    if stage == "verify":
        return dict(update["attempts"][-1])
    if stage == "report":
        memo = update["result"]["memo"]
        return {"status": memo["status"], "withheld": len(memo["withheld"])}
    if stage == "follow_up":
        return {"understood_as": update.get("route")}
    return {}
