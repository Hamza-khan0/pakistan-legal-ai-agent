"""Build the shared BERT/DistilBERT multi-label intake corpus from traceable decisions."""
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from tools.judgment_corpus.quality import mask
from tools.judgment_corpus.records import LICENSED
from .briefs import BRIEFS
from .contrasts import CONTRASTS
from .collect import ONLINE, ROOT
from .topics import TOPICS, Topic
from .statutory import SCENARIOS

EXTRA = [
 ("guardian_authority_to_sell","family","guardianship_and_sale_terms","guardian_sale_permission","guardianship_records"),
 ("eligibility_under_recruitment_quota","employment","appointment_rule_and_vacancies","appointment_review","employment_record"),
 ("promotion_and_seniority","employment","seniority_and_committee_record","promotion_review","employment_record"),
 ("proof_of_title_and_possession","property","chain_of_title_and_occupation","title_declaration","title_records"),
]
RULES = TOPICS + [Topic(i,d,r"(?!)",m,r"(?!)",r,"I want to pursue the claim.","I only want to verify the papers before taking action.",k) for i,d,m,r,k in EXTRA]
BY_ID = {t.issue:t for t in RULES}
PATTERNS = [(t,re.compile(("^" if t.cue.startswith("(?=") else "") + t.cue,re.I)) for t in TOPICS]
HEADS = ["domains","implicit_issues","possible_remedies","missing_facts"]
CAT = {h:sorted(values) for h,values in zip(HEADS,[
    {t.domain for t in RULES},
    {t.issue for t in RULES} | {"evidence_needed_before_filing"},
    {t.remedy for t in RULES} | {"document_request_review"},
    {t.missing for t in RULES} | {t.record for t in RULES},
])}
CAT["implicit_issues"] = sorted(set(CAT["implicit_issues"]) | {c[4] for c in CONTRASTS})
CAT["missing_facts"] += ["cheque_face_amount","reason_for_return","reported_delay_length"]
CAT["implicit_issues"].extend(["authenticity_of_document","evidence_of_deception_at_inception"])
CAT["missing_facts"].extend(["original_instrument_and_execution_witnesses","pretransaction_representations"])
LIB = next((ROOT.parent / "Pakistani Court Judgments").glob("Cleaned*"))
BAD = re.compile(r"\b(?:we (?:hold|find|observe)|judgment|dismissed|acquitted|convicted|allowed|held that|court below|learned judge|petition is|application is|accordingly|must|shall|supra|hereby|counsel for|page \d+ of|rape|sexual|sodomy|CNIC)\b|[\ufffd?]",re.I)
ACTOR = re.compile(r"\b(?:appellant|petitioner|respondent|applicant|complainant|plaintiff|defendant|tenant|landlord|employee|prosecution|accused|husband|wife|witness|landowner)s?\b",re.I)
OUTCOME = re.compile(r"\b(?:disposed of|declined|granted|stands rejected|deemed to be|no weight|merits of|no force|we are|the court finds|correctly|rightly|settled principle|well.settled|law is clear|whether|kabinnama|carries no weight|must be|ought to|dismissal of the petition)\b",re.I)
MONEY = re.compile(r"\b(?:Rs\.?\s*|PKR\s*)(\d[\d,]*(?:\.\d+)?(?:\s*(?:million|lac|lakh|crore))?)",re.I)
DELAY = re.compile(r"\b(?:delay of|after(?: a lapse of)?)\s+(?:about |approximately |more than )?(\d+|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty)\s+(days?|hours?|months?|years?)\b",re.I)


def read(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def identify(s):
    return [t for t,p in PATTERNS if p.search(s)]


def intake(text):
    flat = " ".join(text.split())
    for m in re.finditer(r"(?:^|(?<=[.!?])\s+)([A-Z][^!?]{35,550}?[.!?])(?=\s+(?:[A-Z]|\d+[.)])|$)",flat[:8500]):
        s = m[1]
        if not 14 <= len(s.split()) <= 75 or BAD.search(s) or OUTCOME.search(s) or not ACTOR.search(s):
            continue
        if re.search(r"^(?:No\.|It is (?:well|settled)|It (?:would|must)|In law)|\b(?:is entitled in law|court rightly|precedent|as a general rule)\b",s,re.I):
            continue
        if re.search(r"\b(?:Ltd|Mr|No|Nos|Rs|Dr|Mst|Pvt)\.$|\b(?:appeal|petition)\s+no\.\s*\d|^(?:Whether|For the |Present:)|(?:\b[A-Z]\s+){3}",s,re.I):
            continue
        ts = identify(s)
        if ts:
            return mask(s),ts,m.start(1),m.end(1)


def key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def digest_sindh(s, topics):
    """Write a brief only when a narrow factual relationship and its value are both present."""
    ids = {t.issue for t in topics}
    delay = DELAY.search(s)
    if delay and "explanation_for_reporting_interval" in ids:
        return f"The account describes a reporting interval of {delay[1]} {delay[2]} before the FIR was lodged. The circumstances of that interval are at issue."
    amount = re.search(r"(?:cheque|dower)(?: of| for| amounting to| in the sum of| amount of| consideration of| valuing| worth)?\s*(?:Rs\.?|PKR)\s*(\d[\d,]*(?:\.\d+)?(?:\s*(?:million|lac|lakh|crore))?)",s,re.I)
    if amount and "proof_of_underlying_cheque_debt" in ids:
        reason = " The stated reason was insufficient funds." if re.search("insufficient funds",s,re.I) else ""
        return f"A party describes a cheque for Rs {amount[1].strip()} that the bank returned unpaid."+reason
    if amount and "dower_terms_and_payment" in ids:
        return f"The claim concerns payment of dower stated to be Rs {amount[1].strip()}. Whether the amount remains due is in issue."
    return None


def build():
    rng = random.Random(20261205)
    manual = {k:(issues,facts,goal) for k,issues,facts,goal in BRIEFS}
    base, reviewed, fresh = [], set(), set()
    covered = set()
    for doc in read(LIB/"Judgment Library"/"judgments.jsonl"):
        prefix = doc["judgment_id"][:12]
        source = {"judgment_id":doc["judgment_id"],"court":doc["court"],"collections":doc["sources"],
                  "urls":doc["original_case_urls"],"citations":doc["citations"]}
        if prefix in manual:
            issues,facts,goal = manual[prefix]
            ts = [BY_ID[i] for i in issues.split()]
            method = "source-based anonymized summary"
            reviewed.add(prefix)
        elif LICENSED.intersection(doc["sources"]) or doc["court"]=="Sindh High Court":
            hit = intake(doc["text"])
            if not hit:
                continue
            facts,ts,start,end = hit
            source["span_in_whitespace_collapsed_judgment"] = [start,end]
            if not LICENSED.intersection(doc["sources"]):
                if doc["split"]!="train":
                    continue  # Template-rendered summaries do not belong in the evaluation set.
                facts = digest_sindh(facts,ts)
                if not facts:
                    continue
                ts = identify(facts) or ts[:1]
            request = re.search(r"\b(?:seeks|seeking|has sought|prays for|has applied for)\s+(.{8,120})[.]$",facts,re.I)
            goal = request[1].strip() if request else None
            method = "source narrative with rule-based labels"
            if not LICENSED.intersection(doc["sources"]):
                method = "abstraction of reported amount or time interval"
        else:
            continue
        base.append((doc["family_id"],doc["split"],facts,ts,goal,source,method))
    for doc in read(ONLINE/"new decisions.jsonl"):
        prefix = doc["file"][:12]
        if prefix not in manual:
            continue
        issues,facts,goal = manual[prefix]
        source = {"court":"Sindh High Court","urls":[doc["url"]],"file":doc["file"],"source_sha256":doc["sha256"],"citation":doc["citation"]}
        base.append((doc["sha256"],"train",facts,[BY_ID[i] for i in issues.split()],goal,source,"source-based anonymized summary"))
        fresh.add(prefix)
    assert reviewed | fresh == set(manual)
    rows, seen_facts, shingle_index, shingles = [], set(), {}, []
    # Keep held-out source families first if the same narrative appears under two IDs.
    base.sort(key=lambda x:(x[1]=="train",x[6]!="source-based anonymized summary",x[0]))
    for family,split,facts,topics,goal,src,method in base:
        fingerprint = re.sub(r"[\W_]+","",facts.casefold())
        if fingerprint in seen_facts or family in covered:
            continue
        words = re.findall(r"\w+",facts.lower())
        grams = {tuple(words[i:i+4]) for i in range(len(words)-3)}
        candidates = {i for g in grams for i in shingle_index.get(g,())}
        if any(len(grams & shingles[i])/len(grams | shingles[i]) >= .80 for i in candidates):
            continue
        for gram in grams:
            shingle_index.setdefault(gram,[]).append(len(shingles))
        shingles.append(grams)
        seen_facts.add(fingerprint)
        covered.add(family)
        main = topics[0]
        forum = src["court"]
        jur = "Sindh" if forum=="Sindh High Court" else None
        if re.search(r"\bfederal (?:government|board of revenue|civil service)\b",facts,re.I):
            jur = "Federal (explicit federal institution)"
        domains = {t.domain for t in topics}
        issue_ids = {t.issue for t in topics}
        missing = {t.missing for t in topics if not re.search(t.supplied,facts,re.I)}
        # A weak negative means unrelated to this excerpt under the pilot catalogue.
        # Leave sibling issues and omitted targets unknown.
        distractors = [t for t in TOPICS if t.domain not in domains and
                       ((main.domain.startswith("criminal") and t.domain=="tenancy") or
                        (not main.domain.startswith("criminal") and t.domain=="criminal_evidence"))]
        other = rng.choice(distractors) if distractors else None
        def emit(kind,objective,stage,pos,neg,objective_basis):
            rid = key(family+"|"+facts+"|"+kind)
            targets = {h:{"positive":sorted(p),"negative":sorted(n-set(p))}
                       for h,p,n in zip(HEADS,pos,neg)}
            rows.append(dict(id=rid,family_id=family,split=split,facts=facts,
                             context=dict(objective=objective,jurisdiction=jur,procedural_stage=stage),
                             labels=targets,origin="organic" if kind=="organic" else "synthetic",
                             variant=kind,objective_basis=objective_basis,source=src,
                             annotation_method=method,lawyer_reviewed=False))
        neg = [{other.domain} if other else set(),{other.issue} if other else set(),set(),set()]
        actual_remedies = {main.remedy} if goal and method=="source-based anonymized summary" else set()
        for pattern,remedy in [(r"(?:application for|seeks|applied for|prayed for).{0,30}\bbail\b","bail_application_review"),
                                (r"(?:suit|claim|sued).{0,50}specific performance","specific_performance_review"),
                                (r"(?:suit|claim|seeks|seeking).{0,50}(?:recover.{0,15}dower)","dower_recovery"),
                                (r"(?:suit|claim|seeks|seeking).{0,45}maintenance","maintenance_claim")]:
            if re.search(pattern,facts,re.I):
                actual_remedies.add(remedy)
        if "proof_of_underlying_cheque_debt" in issue_ids:
            for label,has in [("cheque_face_amount",MONEY.search(facts)),("reason_for_return",re.search(r"insufficient funds|account closed|stop.payment",facts,re.I))]:
                (neg[3] if has else missing).add(label)
        if "explanation_for_reporting_interval" in issue_ids:
            (neg[3] if DELAY.search(facts) or "reporting interval of" in facts else missing).add("reported_delay_length")
        if actual_remedies and other and other.remedy not in actual_remedies:
            neg[2].add(other.remedy)
        emit("organic",goal,None,[domains,issue_ids,actual_remedies,missing],neg,"documented request" if goal else "unknown")
        if split=="train":
            # Paired counterfactual objectives alter the research targets while holding facts fixed.
            priority = rng.choice([main.goal,main.goal,"I want to pursue a remedy now.","I would like to take action on the dispute."])
            papers = rng.choice([main.document_goal,main.document_goal,"For now I want the underlying documents, before choosing any proceedings.","I want to check the paperwork first and decide later."])
            emit("hypothetical_relief_goal",priority,"Hypothetical consultation",
                 [domains,issue_ids,{main.remedy},missing],neg,"authored hypothetical")
            emit("hypothetical_records_only",papers,"Hypothetical consultation",
                 [domains,issue_ids|{"evidence_needed_before_filing"},{"document_request_review"},{main.record}],
                 [*neg[:2],{main.remedy},set()],"authored hypothetical")
            for prefix,changed,aim,domain,issue,remedy,gap,excluded in CONTRASTS:
                if not (src.get("judgment_id") or src.get("file","")).startswith(prefix):
                    continue
                facts = changed
                emit("changed_facts",aim,"Hypothetical consultation",[{domain},{issue},{remedy},{gap}],
                     [set(),{excluded},set(),set()],"authored hypothetical")
    laws = next((ROOT.parent/"Pakistani Laws").glob("Cleaned*"))
    wanted = {s[0] for s in SCENARIOS}
    passages = {r["passage_id"]:r for r in read(laws/"passages.jsonl") if r["passage_id"] in wanted}
    docs = {r["document_id"]:r for r in read(laws/"documents.jsonl")}
    for pid,facts,aim,stage,domain,issue,remedy,gap in SCENARIOS:
        p = passages[pid]
        assert p["split"]=="train"
        doc = docs[p["document_id"]]
        rows.append(dict(id=key(pid+facts),family_id=p["split_group_id"],split="train",facts=facts,
                         context=dict(objective=aim,jurisdiction="Sindh",procedural_stage=stage),
                         labels={h:{"positive":[v],"negative":[]} for h,v in zip(HEADS,[domain,issue,remedy,gap])},
                         origin="synthetic",variant="statutory_hypothetical",objective_basis="authored hypothetical",
                         source={"document_id":p["document_id"],"passage_id":pid,"pdf_page":p["page"],"urls":[doc["source_url"]]},
                         annotation_method="assistant-authored fact pattern and research targets",lawyer_reviewed=False))
    # Paired examples distinguish an ordinary civil dispute from a factually
    # supported evidentiary lead. Each pair inherits a real training family's split.
    pairs = [
        ("235a9111d43d","property","gift_execution_and_delivery","title_declaration","gift_and_possession_history",
         "A brother relies on a gift deed to a house in Sindh. His sister disputes that possession was ever delivered.",
         "Both accept that the signature on the deed is their mother's.",
         "Their mother denies signing, and the subscribing witness says he was outside Pakistan on the date shown.",
         "authenticity_of_document","original_instrument_and_execution_witnesses"),
        ("0df85d8641d2","employment","legal_basis_for_termination","employment_order_review","disciplinary_charge_and_inquiry",
         "A new employee in Karachi reports that the department withdrew her appointment after she joined.",
         "Both parties accept the letter is genuine. The dispute concerns the selection criteria.",
         "The purported signatory denies issuing the appointment letter and the office copy has a different signature.",
         "authenticity_of_document","original_instrument_and_execution_witnesses"),
        ("05a797cb8cf3","commercial_obligations","proof_of_underlying_cheque_debt","civil_recovery","underlying_transaction_record",
         "A supplier in Hyderabad says a buyer's cheque for goods was returned unpaid.",
         "The buyer traded at the stated address and made part payments before losing a major customer.",
         "Before taking delivery, the buyer supplied a supposed bank guarantee. The named bank denies issuing it.",
         "evidence_of_deception_at_inception","pretransaction_representations"),
        ("0f27f60ce891","tenancy","proof_of_rent_payment","tenancy_proceedings","tenancy_terms_and_rent_history",
         "A Karachi landlord and a tenant disagree about three months of rent. The tenant relies on a receipt.",
         "Both accept the receipt is genuine but disagree about which months it covers.",
         "The landlord denies the signature. The tenant says a former caretaker signed on the landlord's behalf.",
         "authenticity_of_document","original_instrument_and_execution_witnesses"),
    ]
    for prefix,domain,issue,remedy,gap,intro,ordinary,changed,extra,evidence in pairs:
        parent = next(r for r in rows if r["origin"]=="organic" and r["source"].get("judgment_id","").startswith(prefix))
        assert parent["split"]=="train"
        for cross,suffix in [(False,ordinary),(True,changed)]:
            facts = intro+" "+suffix
            labels = {h:{"positive":[x],"negative":[]} for h,x in zip(HEADS,[domain,issue,remedy,gap])}
            labels["implicit_issues"]["positive" if cross else "negative"].append(extra)
            if cross:
                labels["domains"]["positive"].append("criminal_evidence" if extra=="evidence_of_deception_at_inception" else "documentary_evidence")
                labels["missing_facts"]["positive"].append(evidence)
            rows.append({**parent,"id":key(facts),"facts":facts,"context":{"jurisdiction":"Sindh","objective":"I want the dispute investigated.","procedural_stage":"Initial consultation"},
                         "labels":labels,"origin":"synthetic","variant":"cross_domain_fact_pair","objective_basis":"authored hypothetical",
                         "annotation_method":"assistant-authored paired factual contrast"})
    rng.shuffle(rows)
    catalog = {**CAT,"domains":sorted(set(CAT["domains"])|{"documentary_evidence"})}
    return {"schema_version":1,"purpose":"curated_training","label_catalog":catalog,"records":rows}


if __name__ == "__main__":
    result = build()
    out = ROOT/"Release 1"
    out.mkdir(parents=True,exist_ok=True)
    path = out/"training.json"
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(result,ensure_ascii=False,separators=(",",":")),encoding="utf8")
    partial.replace(path)
    rows = result["records"]
    print(len(rows),Counter((r["split"],r["origin"]) for r in rows),Counter(r["source"]["court"] for r in rows if r["origin"]=="organic"))
