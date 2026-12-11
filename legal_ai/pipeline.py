"""PH-RAG: Model 1 → search → Model 2 → Model 3, with the diagram's retry loop.

For each issue the pipeline searches the library, has Model 2 rank the candidates, and asks the gate
whether the top authorities are enough:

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


@dataclass
class Case:
    facts: str
    objective: str | None = None
    jurisdiction: str | None = None
    procedural_stage: str | None = None
    issues: list = field(default_factory=list)   # supplied issues; when empty Model 1 finds them


STATUS = {
    "proceed": "covered",
    "proceed_unchecked": "unchecked",
    "clarify": "needs client facts",
    "qualify": "qualified",
}


class Pipeline:
    # Model 1 (first-run) is uncalibrated: a median of 23 of its 29 issue labels score >= 0.5 on its
    # validation split, because unassessed labels were masked out of its loss. Its ranking is useful
    # (top-1 issue correct 70%, top-2 contains a correct issue 83%), so issues and missing facts are
    # chosen by rank, with the threshold only as a floor.
    def __init__(self, library, reranker, gate, issue_finder=None, catalogue=None, candidates=50, package_size=6,
                 max_retries=2, issue_threshold=0.5, issue_limit=2, fact_threshold=0.5, fact_limit=3, clarify=None):
        self.library, self.reranker, self.gate, self.issue_finder = library, reranker, gate, issue_finder
        self.catalogue = catalogue if catalogue is not None else load_catalogue()
        self.candidates, self.package_size, self.max_retries = candidates, package_size, max_retries
        self.issue_threshold, self.issue_limit = issue_threshold, issue_limit
        self.fact_threshold, self.fact_limit = fact_threshold, fact_limit
        self.clarify = clarify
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
                              "(Model 2 → Training Checkpoints → bert-release2 → Inference) or set LEGAL_AI_MODEL2.") from None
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
        library = LegalLibrary(embedding_model=embedding_model)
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
                **{head: self._top(scores[head], self.fact_threshold if head == "missing_facts" else self.issue_threshold,
                                   self.fact_limit if head == "missing_facts" else 3)
                   for head in scores},
            }
            if not issues:
                issues = from_model1(scores["implicit_issues"], self.catalogue, self.issue_threshold, self.issue_limit)
            client_requests += [fact_request(label) for label, _ in report["model1"]["missing_facts"]]
        elif not issues:
            raise ValueError("Model 1 is not loaded, so the case must list its issues.")
        report["issues"] = [self.run_issue(case.facts, issue) for issue in issues]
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
            "model1": "loaded" if self.issue_finder is not None else "not loaded",
            "model2": "loaded",
            "gate": self.gate.name,
            "library": f"{len(self.library.authorities)} provisions of {len(self.library.act_names())} Acts",
            "vectors": self.library.vector_status,
        }

    @staticmethod
    def _top(scores, threshold, limit):
        return [(label, round(p, 3)) for label, p in sorted(scores.items(), key=lambda x: -x[1]) if p >= threshold][:limit]

    # ------------------------------------------------------------------ issue level
    def run_issue(self, facts, issue: Issue):
        tokenizer = self.reranker.tokenizer
        # The first search covers the whole library; the catalogue's Acts are only a fallback for a
        # narrower search when Model 3 points to Acts the library does not hold.
        retries, depth, acts, carried = 0, self.candidates, None, []
        rounds = []
        while True:
            fitted, omitted = fit_facts(tokenizer, facts, issue.hypothesis, QUERY_LIMIT, focus=issue.question)
            query = " ".join((fitted, issue.hypothesis, issue.question))
            found = self.library.search(query, k=depth, acts=acts)
            pool = list(dict.fromkeys([*carried, *(a.id for a, _ in found)]))
            ranked = self.reranker.rerank(fitted, issue.hypothesis, [(i, self.library.by_id[i].text) for i in pool])
            package = [self.library.by_id[r["authority_id"]] for r in ranked[:self.package_size]]
            result = self.gate.assess(fitted, issue.hypothesis, package, ranked, retries, self.max_retries)
            rounds.append({
                "round": len(rounds) + 1, "acts": [ACT_NAMES.get(a, a) for a in acts] if acts else "all",
                "depth": depth, "candidates": len(pool), "package": [a.citation for a in package],
                "decision": result["decision"], "actions": [a["text"] for a in result["actions"]],
                "facts_omitted": len(omitted),
            })
            kinds = {a["kind"]: a for a in result["actions"]}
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
        gap = None
        if issue.beyond_library:
            gap = ("This issue usually turns on " + ", ".join(issue.beyond_library) +
                   ", which the library does not hold yet. Authorities found are limited to the library's Acts.")
        return {
            "issue": asdict(issue), "status": status, "library_gap": gap,
            "facts_used": fitted, "facts_omitted": omitted, "rounds": rounds, "final": result,
            "model2_top": [{"citation": self.library.by_id[r["authority_id"]].citation,
                            "applicability_score": round(r["applicability_score"], 3),
                            "evidence": r["evidence"]} for r in ranked[:self.package_size]],
        }
