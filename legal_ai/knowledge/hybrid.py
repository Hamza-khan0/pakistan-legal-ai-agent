"""Hypothesis-conditioned candidate generation. Retrieval signals never decide stance."""
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest

from .dense import KINDS

# Trigger words, research vocabulary and alternative Act families. Model 1 supplies
# independent probabilities, so normalize only when assigning a finite search budget.
DOMAINS = {
    "criminal_procedure": ("bail arrest custody fir detention", "release accused non-bailable surety", ("crpc",)),
    "criminal_evidence": ("criminal fraud forged forgery cheating dishonest", "deception false document dishonest", ("ppc", "qso")),
    "documentary_evidence": ("proof evidence document signature forged deed", "admissibility burden proof execution", ("qso",)),
    "commercial_obligations": ("cheque debt loan repayment", "dishonour negotiable instrument obligation", ("ni", "ppc")),
    "contract": ("contract sale agreement breach loan", "specific performance recovery damages", ("cpc", "tpa")),
    "property": ("land house title possession transfer deed", "immovable property restoration possession", ("tpa", "cpc")),
    "tenancy": ("tenant landlord rent eviction", "rented premises ejectment lease", ("tpa",)),
    "land_acquisition": ("acquisition compensation award", "collector market value compensation", ("landacq",)),
    "procedural_fairness": ("hearing notice jurisdiction petition", "fundamental rights natural justice", ("constitution",)),
    "tax": ("tax customs excise assessment", "taxable income exemption levy", ("ito2001", "customs", "salestax", "excise")),
    "family": ("wife marriage divorce maintenance", "dower dissolution maintenance spouse", ()),
    "succession": ("inheritance succession heir estate", "probate administration inheritance", ()),
    "employment": ("employment service dismissal salary", "appointment reinstatement civil servant", ()),
}
WEIGHTS = {"lexical": 1., "dense": .85, "graph": .7, "cross_domain": .35, "adverse": .25}


def plan(text, hypothesis, predictions, k):
    words = set(re.findall("[a-z]+", text.lower()))
    focus = set(re.findall("[a-z]+", hypothesis.lower()))
    scores = {}
    for domain, (triggers, _, _) in DOMAINS.items():
        cues = set(triggers.split())
        score = predictions.get(domain, 0) + .3 * len(words & cues) + .5 * len(focus & cues)
        if score >= .15:
            scores[domain] = score
    if not scores:
        scores = {"documentary_evidence": 1., "procedural_fairness": 1.}
    elif len(scores) == 1:
        alternate = "documentary_evidence" if "documentary_evidence" not in scores else "procedural_fairness"
        scores[alternate] = .2
    top = sorted(scores, key=scores.get, reverse=True)[:min(4, k)]
    budget = {d: 1 for d in top}
    for _ in range(k - len(top)):
        d = max(top, key=lambda d: scores[d] / (budget[d] + 1))
        budget[d] += 1
    return budget


def contrary(hypothesis):
    words = hypothesis.lower()
    if "bail" in words:
        if re.search(r"refus|deni|cancel|reject|not be", words):
            return ("bail granted", "admitted to bail", "further inquiry")
        return ("bail refused", "bail dismissed", "bail is declined", "bail is dismissed",
                "prohibitory clause", "bail application is dismissed")
    if re.search(r"dismiss|reject|refus|deny", words):
        return ("petition is allowed", "appeal is allowed", "application is allowed", "set aside")
    return ("distinguished", "not applicable", "dismissed", "barred by limitation",
            "not maintainable", "exception", "unless")


def interleave(*lists):
    return list(dict.fromkeys(x for row in zip_longest(*lists) for x in row if x))


def fuse(channels, k, weights=WEIGHTS):
    """Weighted reciprocal ranks, with protected adverse and alternative search slots."""
    ranks, scores = {}, Counter()
    for name, refs in channels.items():
        for rank, ref in enumerate(dict.fromkeys(refs), 1):
            ranks.setdefault(ref, {})[name] = rank
            scores[ref] += weights[name] / (20 + rank)
    order = sorted(scores, key=scores.get, reverse=True)
    selected = order[:k]
    if k >= 5:
        protected = set()
        for name in ("adverse", "cross_domain"):
            for ref in channels.get(name, [])[:max(1, k // 10)]:
                protected.add(ref)
                if ref not in selected:
                    position = next(i for i in reversed(range(len(selected))) if selected[i] not in protected)
                    selected[position] = ref
    return [(ref, {"ranks": ranks[ref], "score": scores[ref]}) for ref in
            sorted(selected, key=scores.get, reverse=True)]


def graph(store, seeds, scope, acts, blocked, k):
    """Two bounded hops through actual citation or amendment edges in either direction."""
    paths = {}
    frontier = list(dict.fromkeys(seeds))[:8]
    visited = set(frontier)
    for _ in range(2):
        following = []
        for source in frontier[:10]:
            for edge in store.links(source, limit=60):
                ref = edge["ref"]
                if ref in visited or ref in blocked or edge["relation"] not in {
                    "citation_candidate", "amendment_target_candidate"}:
                    continue
                if scope and edge["jurisdiction"] not in scope:
                    continue
                if acts and edge["family"] not in acts:
                    continue
                visited.add(ref)
                paths[ref] = [*paths.get(source, []), {
                    "from": source, "to": ref, "relation": edge["relation"],
                    "outgoing": bool(edge["outgoing"]), "start": edge["evidence_start"], "stop": edge["evidence_stop"]}]
                following.append(ref)
        frontier = following
    # Diversify across seed nodes so a popular statute cannot monopolize the pool.
    groups = {}
    for ref, path in paths.items():
        groups.setdefault(path[-1]["from"], []).append(ref)
    return interleave(*groups.values())[:k], paths


def retrieve(library, text, k, acts=None, jurisdiction=None, hypothesis="", predictions=None, blocked=()):
    store = library.store
    scope = (jurisdiction.title(), "Federal") if jurisdiction and jurisdiction.lower() in {
        "sindh", "punjab", "federal", "balochistan", "khyber pakhtunkhwa"} else ()
    budget = plan(text, hypothesis, predictions or {}, k)
    focus = hypothesis or text
    expanded = " ".join([focus, text, DOMAINS[next(iter(budget))][1]])
    limits = contrary(focus)

    def search(query, kinds, families, depth, require=()):
        rows = store.search(query, kinds, scope, families, limit=depth + len(blocked), require=require)
        return [r for r in rows if r["ref"] not in blocked][:depth]

    def lexical():
        laws = search(text, KINDS[:-1], acts, k)
        covered = {(r["ref"].split(":")[0], p) for r in laws if r["kind"] != "page"
                   for p in range(r["first"], r["last"] + 1)}
        ranked = [r["ref"] for r in laws if r["kind"] != "page" or
                  (r["ref"].split(":")[0], r["first"]) not in covered]
        cases = [] if acts else [r["ref"] for r in search(text, ("judgment",), (), k)]
        context = []
        if library.legacy:
            for authority, _ in library.legacy.search(text, k=k, acts=acts):
                ref, region = library.mapping.get((authority.document_id, authority.number), (None, None))
                if ref and (not scope or region in scope):
                    context.append(ref)
        return interleave(context, ranked, cases)[:k]

    def alternatives():
        branches = {}
        for domain, count in budget.items():
            _, terms, families = DOMAINS[domain]
            if acts and families:
                families = tuple(f for f in families if f in acts)
                if not families:
                    continue
            rows = search(f"{focus} {terms} {text}", KINDS, families or acts, count)
            branches[domain] = [r["ref"] for r in rows]
        return branches

    with ThreadPoolExecutor(max_workers=4) as pool:
        lex = pool.submit(lexical)
        alt = pool.submit(alternatives)
        adverse = pool.submit(search, f"{focus} {text}", KINDS, acts, k, limits)
        dense = library.dense.search(expanded, scope, acts, k + len(blocked)) if library.dense else []
        dense = [ref for ref in dense if ref not in blocked][:k]
        primary = lex.result()
        related, paths = graph(store, interleave(primary, dense), scope, acts, blocked, k)
        branches = alt.result()
        channels = {"lexical": primary, "dense": dense, "graph": related,
                    "cross_domain": interleave(*branches.values()),
                    "adverse": [r["ref"] for r in adverse.result()]}
    trace = {"budget": budget, "counter_terms": list(limits), "expansion": DOMAINS[next(iter(budget))][1],
             "hits": {name: len(refs) for name, refs in channels.items()}}
    details = {ref: {"domains": [d for d, refs in branches.items() if ref in refs],
                     "path": paths.get(ref, [])} for ref in set().union(*channels.values())}
    return channels, trace, details
