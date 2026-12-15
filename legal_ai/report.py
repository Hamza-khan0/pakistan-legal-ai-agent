"""Render a pipeline report as Markdown for a lawyer to read."""


def _pct(p):
    return "–" if p is None else f"{100 * p:.0f}%"


def _authority(item):
    where = []
    if source := item.get("provenance"):
        where.append(f"`{source['ref']}` ({source['jurisdiction']}, {source['date'] or 'undated'})")
        if item.get("truncated"):
            where.append("excerpt only")
    if signals := item.get("retrieval"):
        where.append("matched via " + ", ".join(signals["ranks"]))
    if item.get("page"):
        where.append(f"PDF p. {item['page']}")
    if item.get("url"):
        where.append(item["url"])
    line = f"- **{item['citation']}**"
    if item.get("include") is not None:
        line += f" — relevant {_pct(item['include'])}"
    if item["facts_support"] != "unassessed":
        line += f"; facts {item['facts_support']}"
    if item.get("stance_probability") is not None:
        line += f"; stance {item['stance']} ({_pct(item['stance_probability'])})"
    line += f"\n  {item['heading']}"
    if where:
        line += f"\n  Source: {' · '.join(where)}"
    return line


def markdown(report):
    out = ["# Evidence report", ""]
    case = report["case"]
    out += [f"**Facts.** {case['facts']}", ""]
    for label, key in (("Objective", "objective"), ("Jurisdiction", "jurisdiction"), ("Stage", "procedural_stage")):
        if case.get(key):
            out.append(f"**{label}.** {case[key]}  ")
    out += ["", f"**Next step: {report['next_step']}.**", ""]
    for notice in report["notices"]:
        out.append(f"> {notice}")
    if report["notices"]:
        out.append("")
    if "model1" in report:
        m1 = report["model1"]
        out += ["## What Model 1 found", ""]
        for head, title in (("domains", "Areas of law"), ("implicit_issues", "Issues"),
                            ("possible_remedies", "Possible remedies"), ("missing_facts", "Missing facts")):
            items = ", ".join(f"{label.replace('_', ' ')} ({_pct(p)})" for label, p in m1[head]) or "none above threshold"
            out.append(f"- **{title}:** {items}")
        out.append("")
    for number, result in enumerate(report["issues"], 1):
        issue, final = result["issue"], result["final"]
        out += [f"## Issue {number}: {issue['question']}", "",
                f"*Tested as:* {issue['hypothesis']}  ",
                f"*Status:* **{result['status']}** · gate: {final['gate']}" +
                (f" · authority gap {_pct(final['probabilities']['authority_gap'])}, fact gap {_pct(final['probabilities']['fact_gap'])}"
                 if final["probabilities"] else ""), ""]
        if final.get("advisory"):
            out += [f"> {final['advisory']}", ""]
        if issue.get("note"):
            out += [f"*Note:* {issue['note']}", ""]
        if result["library_gap"]:
            out += [f"> {result['library_gap']}", ""]
        for part, title in (("supporting", "Supporting"), ("adverse", "Adverse"), ("neutral", "Neutral")):
            if final["package"][part]:
                out += [f"**{title}**", ""] + [_authority(i) for i in final["package"][part]] + [""]
        if final["package"]["excluded"]:
            out += ["**Retrieved but not relied on:** " + "; ".join(i["citation"] for i in final["package"]["excluded"]), ""]
        if final["open_questions"]:
            out += ["**Open questions**", ""] + [f"- {q}" for q in final["open_questions"]] + [""]
        out += ["**Search rounds**", ""]
        for r in result["rounds"]:
            out.append(f"{r['round']}. Acts: {r['acts'] if isinstance(r['acts'], str) else ', '.join(r['acts'])}; "
                       f"{r['candidates']} candidates; decision {r['decision']}; → {'; '.join(r['actions'])}")
        if result["facts_omitted"]:
            out += ["", f"*{len(result['facts_omitted'])} sentence(s) of the facts did not fit the models' input "
                        "limit for this issue and were left out.*"]
        out.append("")
    if report["client_requests"]:
        out += ["## Questions for the client", ""] + [f"- {q}" for q in report["client_requests"]] + [""]
    out += ["---", "*Machine-generated research aid. Labels and models have not been reviewed by a lawyer; "
                   "verify every authority against its source before relying on it.*"]
    return "\n".join(out) + "\n"
