"""PH-RAG: Model 1 → search → Model 2 → Model 3, with the diagram's retry loop.

For each issue the pipeline searches the library, has Model 2 score the candidates, orders them by the
search rank and Model 2's rank together, and asks the gate whether the top authorities are enough:

- missing authority → search again, narrower (the Acts Model 3 predicts) or broader (deeper, no filter);
- missing fact → ask the client, through the `clarify` callback when one is given;
- still unresolved after `max_retries` → qualify or withhold the conclusion.

Every round is recorded in the issue's trace.
"""
from dataclasses import asdict, dataclass, field

from . import config as paths
from .issues import Issue, check_coverage, fact_request, from_model1, load_catalogue, supplied
from .models.common import ACT_NAMES, BundleError
from .text import fit_facts

QUERY_LIMIT = 256
# How the evidence package is ordered: reciprocal-rank fusion of the search order and Model 2's order,
# with Model 2 at RERANK_WEIGHT. Measured on Model 2's held-out court-citation queries
# (python -m legal_ai.evaluate_rerank): Model 2's order alone puts fewer court-cited provisions in the
# top six than the search order does, and the fusion puts more than either. docs/pipeline.md has the figures.
RERANK_WEIGHT, RERANK_K = 0.5, 20


def fuse_ranks(search_order, model_order, weight=RERANK_WEIGHT, k=RERANK_K):
    """Order ids by 1/(k + search rank) + weight/(k + Model 2 rank), best first."""
    search_rank = {a: r for r, a in enumerate(search_order)}
    model_rank = {a: r for r, a in enumerate(model_order)}
    return sorted(search_order, key=lambda a: -(1 / (k + search_rank[a]) + weight / (k + model_rank[a])))


@dataclass
class Case:
    facts: str
    objective: str | None = None
    jurisdiction: str | None = None
    procedural_stage: str | None = None
    issues: list = field(default_factory=list)   # supplied issues; when empty Model 1 finds them


ADVISORY = ("Model 3's decision is advisory: it has not yet told complete packages from incomplete ones "
            "on packages this pipeline built, so it is reported but not acted on.")
STATUS = {
    "proceed": "covered",
    "proceed_unchecked": "unchecked",
    "clarify": "needs client facts",
    "qualify": "qualified",
}


class Pipeline:
    # Model 1's labels are kept when they reach the per-head thresholds calibrated into its bundle
    # (tools/model1_calibration), at most `issue_limit` issues and `fact_limit` missing facts. A bundle
    # without calibrated thresholds falls back to 0.5; pass issue_threshold or fact_threshold to override.
    def __init__(self, library, reranker, gate, issue_finder=None, catalogue=None, candidates=50, package_size=6,
                 max_retries=2, issue_threshold=None, issue_limit=3, fact_threshold=None, fact_limit=3, clarify=None,
                 rerank_weight=RERANK_WEIGHT, follow_gate=None):
        self.library, self.reranker, self.gate, self.issue_finder = library, reranker, gate, issue_finder
        self.catalogue = catalogue if catalogue is not None else load_catalogue()
        self.candidates, self.package_size, self.max_retries = candidates, package_size, max_retries
        calibrated = issue_finder.thresholds if issue_finder is not None else {}
        self.thresholds = {head: calibrated.get(head, 0.5) for head in ("domains", "implicit_issues", "possible_remedies", "missing_facts")}
        if issue_threshold is not None:
            self.thresholds["implicit_issues"] = issue_threshold
        if fact_threshold is not None:
            self.thresholds["missing_facts"] = fact_threshold
        self.issue_limit, self.fact_limit = issue_limit, fact_limit
        self.clarify, self.rerank_weight = clarify, rerank_weight
        # A gate whose decisions have not held up on the pipeline's own packages is advisory: its
        # opinion is reported, but no search-again or clarification loop runs on it and no issue is
        # reported as covered. `follow_gate` overrides what the gate's bundle records.
        self.follow_gate = getattr(gate, "reliable", True) if follow_gate is None else follow_gate
        if issue_finder is not None:
            check_coverage(self.catalogue, issue_finder.catalog["implicit_issues"], self.library.act_names())

    @classmethod
    def load(cls, model1=paths.MODEL1_BUNDLE, model2=paths.MODEL2_BUNDLE, model3=paths.MODEL3_BUNDLE,
             embedding_model=paths.EMBEDDING_MODEL, **options):
        """Load every component from its bundle. Model 3 falls back to the stand-in gate and Model 1
        is optional (issues can be supplied); Model 2 is required."""
        from .library import LegalLibrary
        from .models.model1 import IssueFinder
        from .models.model2 import Reranker
        from .models.model3 import StandInGate, SufficiencyGate
        notices = []
        try:
            reranker = Reranker(model2)
        except BundleError as error:
            raise BundleError(f"{error}. Model 2 is required: copy its Inference folder from Drive "
                              "(Model 2 → Training Checkpoints → bert-release3 → Inference) or set LEGAL_AI_MODEL2.") from None
        try:
            gate = SufficiencyGate(model3)
        except BundleError as error:
            gate = StandInGate()
            notices.append(f"Model 3 not loaded ({error}); evidence sufficiency is not checked.")
        try:
            issue_finder = IssueFinder(model1)
        except BundleError as error:
            issue_finder = None
            notices.append(f"Model 1 not loaded ({error}); supply the issues with the case.")
        if paths.KNOWLEDGE.is_file():
            from .knowledge.dense import Dense
            from .knowledge.retrieval import KnowledgeLibrary
            from .knowledge.store import Knowledge
            store = Knowledge()
            dense = None
            if embedding_model and embedding_model.lower() != "none":
                try:
                    dense = Dense(store)
                except FileNotFoundError:
                    notices.append("Dense index unavailable. Run python -m legal_ai.knowledge.dense --fetch.")
            files = ("verification-report.json", "authorities.jsonl", "queries.jsonl", "candidate-pairs.jsonl")
            legacy = (LegalLibrary(embedding_model="none" if dense else embedding_model)
                      if all((paths.MODEL2_RELEASE / f).is_file() for f in files) else None)
            library = KnowledgeLibrary(reranker.tokenizer, store, legacy, dense)
            notices.append("Source boundaries and dates need review. Judgment scoring is outside the statute benchmark.")
        else:
            library = LegalLibrary(embedding_model=embedding_model)
            notices.append("No knowledge index. Searching only the training catalogue.")
        if library.vector_status != "off" and not library.vector_status.startswith("on"):
            notices.append(f"Vector search {library.vector_status}; searching by keywords and citing context.")
        pipeline = cls(library, reranker, gate, issue_finder, **options)
        pipeline.notices = notices
        return pipeline

    # ------------------------------------------------------------------ case level
    def run(self, case):
        if isinstance(case, dict):
            case = Case(**case)
        if not case.facts or not case.facts.strip():
            raise ValueError("The case needs facts.")
        report = {"case": asdict(case), "components": self.components(), "notices": list(getattr(self, "notices", []))}
        issues = [supplied(entry) for entry in case.issues]
        client_requests = []
        if self.issue_finder is not None:
            scores, parts = self.issue_finder.scores(case.facts, case.objective, case.jurisdiction, case.procedural_stage)
            report["model1"] = {
                "windows_read": parts,
                "thresholds": dict(self.thresholds),
                **{head: self._top(scores[head], self.thresholds[head], self.fact_limit if head == "missing_facts" else 3)
                   for head in scores},
            }
            if not issues:
                issues = from_model1(scores["implicit_issues"], self.catalogue, self.thresholds["implicit_issues"], self.issue_limit)
            client_requests += [fact_request(label) for label, _ in report["model1"]["missing_facts"]]
        elif not issues:
            raise ValueError("Model 1 is not loaded, so the case must list its issues.")
        domains = scores["domains"] if self.issue_finder is not None else {}
        report["issues"] = [self.run_issue(case.facts, issue, case.jurisdiction, domains) for issue in issues]
        for result in report["issues"]:
            client_requests += result["final"]["open_questions"]
        report["client_requests"] = list(dict.fromkeys(client_requests))
        statuses = [r["status"] for r in report["issues"]]
        if all(s == "covered" for s in statuses):
            report["next_step"] = "proceed to analysis: the evidence covers every issue"
        elif "needs client facts" in statuses:
            report["next_step"] = "ask the client: facts are missing for at least one issue"
        elif "unchecked" in statuses:
            report["next_step"] = "proceed with caution: sufficiency was not checked"
        else:
            report["next_step"] = "qualify or withhold the conclusions on the uncovered issues"
        return report

    def components(self):
        return {
            "model1": "not loaded" if self.issue_finder is None else
                      "loaded, calibrated thresholds" if self.issue_finder.calibrated else "loaded, thresholds not calibrated",
            "model2": f"loaded, fused with the search order at weight {self.rerank_weight}",
            "gate": self.gate.name if self.follow_gate else self.gate.name + ", advisory",
            "library": getattr(self.library, "description", None) or f"{len(self.library.authorities)} provisions of {len(self.library.act_names())} Acts",
            "vectors": self.library.vector_status,
        }

    @staticmethod
    def _top(scores, threshold, limit):
        return [(label, round(p, 3)) for label, p in sorted(scores.items(), key=lambda x: -x[1]) if p >= threshold][:limit]

    # ------------------------------------------------------------------ issue level
    def run_issue(self, facts, issue: Issue, jurisdiction=None, domains=None):
        tokenizer = self.reranker.tokenizer
        # The first search covers the whole library; the catalogue's Acts are only a fallback for a
        # narrower search when Model 3 points to Acts the library does not hold.
        retries, depth, acts, carried = 0, self.candidates, None, []
        authorities, references = {}, {}
        rounds = []
        while True:
            fitted, omitted = fit_facts(tokenizer, facts, issue.hypothesis, QUERY_LIMIT, focus=issue.question)
            query = " ".join((fitted, issue.hypothesis, issue.question))
            options = (dict(jurisdiction=jurisdiction, hypothesis=issue.hypothesis, predictions=domains)
                       if hasattr(self.library, "enrich") else {})
            found = self.library.search(query, k=depth, acts=acts, **options)
            for authority, reference in found:
                authorities[authority.id] = authority
                references[authority.id] = reference
            pool = list(dict.fromkeys([*carried, *(a.id for a, _ in found)]))
            if not pool:
                ranked = []
                result = {
                    "gate": "No candidates", "decision": "missing_authority", "probabilities": {},
                    "package": {"supporting": [], "adverse": [], "neutral": [], "excluded": []},
                    "actions": [{"kind": "qualify", "text": "No matching authority in this search."}],
                    "search_in": [], "facts_unsupported": [], "open_questions": [], "retries_used": retries,
                }
                rounds.append({"round": len(rounds) + 1, "acts": acts or "all", "depth": depth,
                               "candidates": 0, "package": [], "decision": result["decision"],
                               "actions": [result["actions"][0]["text"]], "facts_omitted": len(omitted)})
                break
            scored = self.reranker.rerank(fitted, issue.hypothesis, [(i, authorities[i].text) for i in pool])
            by_id = {r["authority_id"]: r for r in scored}
            ranked = [by_id[i] for i in fuse_ranks(pool, [r["authority_id"] for r in scored], self.rerank_weight)]
            package = [authorities[r["authority_id"]] for r in ranked[:self.package_size]]
            result = self.gate.assess(fitted, issue.hypothesis, package, ranked, retries, self.max_retries)
            rounds.append({
                "round": len(rounds) + 1, "acts": [ACT_NAMES.get(a, a) for a in acts] if acts else "all",
                "depth": depth, "candidates": len(pool), "package": [a.citation for a in package],
                "retrieval": found[0][1].get("trace", {}) if found else {},
                "decision": result["decision"], "actions": [a["text"] for a in result["actions"]],
                "facts_omitted": len(omitted),
            })
            kinds = {a["kind"]: a for a in result["actions"]}
            if not self.follow_gate:
                result["advisory"] = ADVISORY
                break
            if len(rounds) > self.max_retries + 2:      # a gate that never stops asking
                break
            if "search_narrower" in kinds or "search_broader" in kinds:
                retries += 1
                kept = [i["authority_id"] for part in ("supporting", "adverse", "neutral") for i in result["package"][part]]
                narrower = [a for a in kinds.get("search_narrower", {}).get("acts", []) if a in self.library.act_names()]
                if "search_narrower" in kinds and not narrower:
                    narrower = list(issue.acts)
                if narrower:
                    acts, carried = narrower, kept
                else:
                    acts, carried, depth = None, kept, depth * 2
                continue
            if "clarify" in kinds and self.clarify is not None:
                answer = self.clarify(issue, kinds["clarify"]["questions"])
                if answer and answer.strip():
                    facts = facts.rstrip() + " " + answer.strip()
                    retries += 1
                    continue
            break
        status = next((STATUS[a["kind"]] for a in result["actions"] if a["kind"] in STATUS), "qualified")
        if not self.follow_gate:
            status = "unchecked"
        if hasattr(self.library, "enrich"):
            self.library.enrich(result["package"], references)
        gap = None
        if issue.beyond_library:
            gap = ("This issue usually turns on " + ", ".join(issue.beyond_library) +
                   ", whose coverage requires manual confirmation.")
        return {
            "issue": asdict(issue), "status": status, "library_gap": gap,
            "facts_used": fitted, "facts_omitted": omitted, "rounds": rounds, "final": result,
            "model2_top": [{"authority_id": r["authority_id"], "citation": authorities[r["authority_id"]].citation,
                            "applicability_score": round(r["applicability_score"], 3),
                            "evidence": r["evidence"]} for r in ranked[:self.package_size]],
        }
