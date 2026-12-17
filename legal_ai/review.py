"""Deliver the report for lawyer review, and capture the lawyer's feedback.

`markdown(result)` renders a system result: the verified memo with every citation's passage and
source page, what was qualified or withheld and why, the questions for the client, the case record
and the evidence package.

A reviewing lawyer records what the system got wrong against the saved result:

    python -m legal_ai.review report.json --kind citation_error --target P4 --note "Section 42 does not say this" --reviewer "A. Khan"
    python -m legal_ai.review report.json --kind missed_issue --note "Limitation under Article 120 was not considered"
    python -m legal_ai.review --list

Feedback is appended to data/Lawyer Feedback/feedback.jsonl (set LEGAL_AI_FEEDBACK to move it). Each
entry carries the text it refers to, so reviewed entries can later be used for evaluation or training.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from . import config as paths
from .contracts import describe_assessment

KINDS = ("missed_issue", "irrelevant_authority", "citation_error", "wrong_analysis", "wrong_fact", "other")


def _source(authority):
    where = [f"PDF p. {authority['page']}"] if authority.get("page") else []
    if source := authority.get("provenance"):
        where.append(f"Unverified source `{source['ref']}` ({source['jurisdiction']}, {source['date'] or 'undated'})")
    return " · ".join(where + ([authority["url"]] if authority.get("url") else []))


def markdown(result):
    memo, record, evidence = result["memo"], result["record"], result["evidence"]
    facts = {f["id"]: f for f in record["facts"]}
    out = [f"# {memo['title']}", "",
           f"*Report {result['id']} · {result['created']} · {result['document']} · verification: **{memo['status']}***", "",
           f"**Question presented.** {memo['question_presented']}", ""]
    for notice in result["notices"]:
        out.append(f"> {notice}")
    if result["components"]["gate"].endswith("advisory"):
        out.append("> The evidence-sufficiency model is advisory, so no issue below has been confirmed as fully researched.")
    out.append("")

    for section in memo["sections"]:
        out += [f"## {section['heading']}", ""]
        for p in section["paragraphs"]:
            out.append(f"**{p['id']}.** {p['text']}")
            if p["qualification"]:
                out.append(f"> **Qualified by verification:** {p['qualification']}")
            for c in p["citations"]:
                authority = evidence["authorities"][c["authority_id"]]
                out.append(f"> {authority['citation']} · `{c['authority_id']}` · “{c['quote']}”" +
                           (f" ({_source(authority)})" if _source(authority) else ""))
            relied = [f"{i} ({facts[i]['status']})" for i in p["fact_ids"] if i in facts]
            if relied:
                out.append(f"> Facts relied on: {', '.join(relied)}")
            for key in p["fact_ids"]:
                fact = facts.get(key, {})
                if fact.get("source_verified") and fact.get("quote"):
                    out.append(f"> {key} · {fact['source']} p. {fact['page']} · “{fact['quote']}”")
            out.append("")

    if memo["withheld"]:
        out += ["## Withheld by verification", "",
                "These points did not pass verification after the allowed retries and are not part of the advice.", ""]
        for w in memo["withheld"]:
            out += [f"- **{w['id']}** ({w['section']}): {w['text']}", f"  Reason: {'; '.join(w['reasons'])}"]
        out.append("")
    if result["verification"]["conflicts"]:
        out += ["## Conflicts and uncertainties", ""] + [f"- {c}" for c in result["verification"]["conflicts"]] + [""]
    if result["client_questions"]:
        out += ["## Questions for the client", ""] + [f"- {q}" for q in result["client_questions"]] + [""]

    out += ["## Case record", "", record["summary"], "",
            f"**Objective.** {record['objective'] or 'not stated'}  ",
            f"**Jurisdiction.** {record['jurisdiction'] or 'not stated'}  ",
            f"**Stage.** {record['procedural_stage'] or 'not stated'}", "",
            "| Fact | Status | Statement | Source |", "|---|---|---|---|"]
    for f in record["facts"]:
        source = "–" if f["status"] == "missing" else f"{f['source']} p. {f['page']}" + (
            "" if f["source_verified"] else " (quotation not found in the inputs)")
        out.append(f"| {f['id']} | {f['status']} | {f['statement'].replace('|', '/')} | {source} |")
    if record["timeline"]:
        out += ["", "**Timeline**", ""] + [f"- {t['date']}: {t['event']}" for t in record["timeline"]]

    out += ["", "## Evidence package", ""]
    for issue in evidence["issues"]:
        out += [f"**{issue['question']}** — tested as “{issue['hypothesis']}”; raised by the {issue['origin']}; "
                f"sufficiency check: {issue['status']}.  ",
                "Authorities: " + ("; ".join(evidence["authorities"][a]["citation"] for a in issue["authorities"]) or "none found"), ""]
        out.extend(f"- {line}" for line in describe_assessment(issue))
        if issue["library_gap"]:
            out += [f"> {issue['library_gap']}", ""]
    if result.get("analysis", {}).get("specialists"):
        out += ["### Specialist source checks", "",
                "Counts measure reference checks only. Assess the reasoning independently.", ""]
        for role, work in result["analysis"]["specialists"].items():
            out.append(f"- {role} · {len(work['findings'])} retained · {len(work.get('conditional', []))} "
                       f"conditional · {len(work.get('rejected', []))} rejected")
        out.append("")
    out += ["### Passages", ""]
    cited = {c["authority_id"] for s in memo["sections"] for p in s["paragraphs"] for c in p["citations"]}
    for authority_id, authority in evidence["authorities"].items():
        mark = "cited" if authority_id in cited else "retrieved, not cited"
        if authority.get("excluded_only"):
            mark = "excluded from citation"
        if authority.get("truncated"):
            mark += ", excerpt only"
        out += [f"**{authority['citation']}** ({mark}) · `{authority_id}`" + (f" — {_source(authority)}" if _source(authority) else ""), "",
                f"> {authority['text']}", ""]
        audit = result["verification"].get("authorities", {}).get(authority_id)
        if audit:
            label = {True: "Text matched", False: "Text check failed", None: "No canonical reference"}[audit["matched"]]
            out += [label + ". " + " ".join(audit["warnings"]), ""]

    tally = result["verification"]["attempts"][-1]
    out += ["---",
            f"*Verification ran {len(result['verification']['attempts'])} time(s); in the last run {tally['passed']} "
            f"paragraph(s) passed, {tally['qualified']} were qualified and {tally['failed']} failed. Language model(s): "
            f"{', '.join(sorted(set(result['llm']['models'].values())))}. This is a machine-generated research aid: no lawyer has reviewed the models, "
            "the labels they were trained on or this report. Check every authority against its source before relying on it.*",
            f"*To record a correction: `python -m legal_ai.review <saved result>.json --kind citation_error --target P1 --note \"...\"`*"]
    return "\n".join(out) + "\n"


def _target(result, target):
    """The text a piece of feedback refers to: a paragraph, a withheld point or an authority."""
    for section in result["memo"]["sections"]:
        for p in section["paragraphs"]:
            if p["id"] == target:
                return {"type": "paragraph", "text": p["text"], "citations": p["citations"]}
    for w in result["memo"]["withheld"]:
        if w["id"] == target:
            return {"type": "withheld paragraph", "text": w["text"]}
    authority = result["evidence"]["authorities"].get(target)
    if authority:
        return {"type": "authority", "citation": authority["citation"]}
    return None


def record_feedback(result, kind, note, target=None, reviewer=None, path=None, seal=None):
    """Append one piece of lawyer feedback on a system result. Returns the stored entry.

    `seal` turns each stored line into ciphertext, for the encrypted trial workspace."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of: {', '.join(KINDS)}")
    if not note or not note.strip():
        raise ValueError("Feedback needs a note saying what is wrong.")
    refers_to = _target(result, target) if target else None
    if target and refers_to is None:
        raise ValueError(f"{target!r} is not a paragraph or authority in report {result['id']}.")
    entry = {
        "report_id": result["id"], "recorded": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kind": kind, "target": target, "refers_to": refers_to, "note": note.strip(), "reviewer": reviewer,
        "question_presented": result["memo"]["question_presented"], "case_summary": result["record"]["summary"],
        "review_status": "unreviewed",      # a second lawyer confirms an entry before it is used for evaluation or training
    }
    path = Path(path or paths.FEEDBACK)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, ensure_ascii=False)
    with path.open("a", encoding="utf-8") as file:
        file.write((seal(line) if seal else line) + "\n")
    return entry


def read_feedback(path=None):
    path = Path(path or paths.FEEDBACK)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.is_file() else []


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result", nargs="?", type=Path, help="the JSON saved by python -m legal_ai.system --json")
    parser.add_argument("--kind", choices=KINDS)
    parser.add_argument("--target", help="a paragraph id (P4) or an authority id (statute:ppc:420)")
    parser.add_argument("--note")
    parser.add_argument("--reviewer")
    parser.add_argument("--list", action="store_true", help="show the feedback recorded so far")
    args = parser.parse_args()
    if args.list:
        for entry in read_feedback():
            print(f"{entry['recorded']}  {entry['report_id']}  {entry['kind']:20s} {entry['target'] or '-':10s} {entry['note']}")
        return
    if not (args.result and args.kind and args.note):
        parser.error("give the saved result, --kind and --note (or --list)")
    entry = record_feedback(json.loads(args.result.read_text(encoding="utf-8")), args.kind, args.note, args.target, args.reviewer)
    print(f"Recorded {entry['kind']} on report {entry['report_id']} in {paths.FEEDBACK}")


if __name__ == "__main__":
    main()
