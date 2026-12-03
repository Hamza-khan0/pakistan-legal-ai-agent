"""High-precision factual cues for weak supervision. Each target is a research question."""
import re

from .quality import mask

# Match a fact pattern in a sentence attributed to a party or to the case narrative.
RULES = [
    ("identification", "criminal evidence", r"(?:not named|unnamed|unknown (?:persons|assailants|accused)).{0,95}(?:F\.?I\.?R|first information report)|(?:identification parade).{0,40}(?:not (?:held|conducted)|never held)",
     "How was the accused identified, and what evidence supports that identification?"),
    ("notice", "procedural fairness", r"(?:without (?:issuing|serving|giving)(?: (?:him|her|them|any|a))* (?:show[- ]cause )?notice|(?:never|not) (?:served|issued) (?:with )?(?:a |any )?(?:show[- ]cause )?notice)",
     "What notice and opportunity to respond did the applicable procedure require?"),
    ("hearing", "procedural fairness", r"without (?:being (?:heard|afforded)|affording (?:him|her|them|any)|giving (?:him|her|them)) (?:an? |any )?(?:opportunity|hearing)",
     "Was the affected party given a meaningful opportunity to present a defence?"),
    ("minority", "juvenile justice", r"(?:was|being|allegedly) (?:a minor|under (?:the age of )?(?:18|eighteen)).{0,65}(?:offen[cs]e|occurrence|incident)",
     "What proof of age and juvenile procedure apply at the alleged offence date?"),
    ("cheque", "commercial obligations", r"(?:cheque|check).{0,80}(?:dishonou?red|returned unpaid)",
     "What obligation did the cheque secure, why was it returned, and what evidence bears on the issuer's intent?"),
    ("gift", "property", r"(?:oral gift|gift (?:mutation|deed)).{0,90}(?:father|mother|brother|sister|donor|possession)|(?:father|mother|brother|sister).{0,90}(?:oral gift|gift mutation)",
     "What evidence supports the declaration, acceptance and delivery alleged for the gift?"),
    ("dower", "family law", r"(?:dower|haq mehr).{0,75}(?:unpaid|not (?:paid|received)|house|plot|land)|(?:house|plot|land).{0,55}(?:in lieu of|as) dower",
     "What dower obligation was agreed, and what evidence shows payment or transfer?"),
    ("contract service", "public employment", r"(?:appointed|employed|engaged).{0,55}(?:contract basis|fixed[- ]term|one[- ]year contract)",
     "Which employment terms and regularization rules apply to the appointment?"),
    ("police delay", "criminal evidence", r"(?:F\.?I\.?R\.?|first information report).{0,45}(?:registered|lodged).{0,35}(?:delay of|after (?:a lapse of )?\d+ (?:days|hours))",
     "What explains the reporting interval, and how does it bear on the reliability of the account?"),
    ("land compensation", "compulsory acquisition", r"(?:land|property).{0,45}(?:was acquired|was compulsorily acquired).{0,65}(?:construction|scheme|project|road|canal)",
     "Which valuation date and comparable transactions matter for acquisition compensation?"),
    ("maintenance", "family law", r"(?:refused|failed|neglected).{0,45}(?:to maintain|to (?:provide|pay) (?:any )?maintenance)",
     "What evidence establishes the maintenance obligation, the claimant's needs and the respondent's means?"),
    ("arbitration", "arbitration", r"(?:agreement|contract).{0,45}(?:contained|contains|provided for).{0,28}arbitration",
     "Which disputes and parties fall within the arbitration agreement?"),
]
COMPILED = [(name, domain, re.compile(pattern, re.I), issue) for name, domain, pattern, issue in RULES]
FACT = re.compile(r"\b(?:applicant|petitioner|respondent|appellant|complainant|plaintiff|defendant|prosecution|accused|employee|deceased|claimant|husband|wife|alleged|alleges|allegation|asserted|contended|according to)\b", re.I)
EXCLUDE = re.compile(r"\b(?:held|observed|finding|conclude[ds]?|hereby|liable|settled law|precedent|accordingly|therefore|thus|hence|dismiss(?:ed)?|allow(?:ed)?|acquit(?:ted|tal)?|convict(?:ed|ion)?|guilty|set aside|we find|in our (?:view|opinion)|this court|learned judge|honourable|cannot|must|ought|entitled|supra)\b", re.I)
FACT_START = re.compile(r"\b(?:brief(?:ly)?(?: stated)?[, ]+(?:the )?(?:facts|background)|facts of (?:the|this) (?:case|matter)|(?:case|story) of the prosecution)\b[^.!?;]{0,90}?\b(?:are|is|was|were)\s+(?:that\s+)?", re.I)
QUESTION = re.compile(r"\b(?:leave (?:to appeal )?was granted|question (?:of law )?(?:for|that|which)|issue (?:for|before|involved)).{0,240}?\b(whether\s+.{25,430}?)(?:[?]\s|[.]\s+(?=[A-Z0-9]))", re.I)


def narrative(flat):
    marker = FACT_START.search(flat[:7000])
    if not marker:
        return None
    start = marker.end()
    # Sentence ends require an upper-case next sentence. Exclude common legal abbreviations.
    for boundary in re.finditer(r"[.!?]\s+(?=[A-Z0-9])", flat[start:start + 1200]):
        end = start + boundary.start() + 1
        passage = flat[start:end]
        if re.search(r"\b(?:No|Nos|Mr|Mrs|Mst|Rs|Ltd|Pvt|v|etc)\.$", passage, re.I):
            continue
        if EXCLUDE.search(passage) or re.search(r"\b(?:judg(?:e)?ment|we are|court below|decided|appeal is|section \d+ of the judgment)\b", passage, re.I):
            return None
        if 18 <= len(passage.split()) <= 115 and FACT.search(passage):
            return start, end, passage
        if len(passage.split()) > 115:
            break
    return None


def framed_example(flat):
    question = QUESTION.search(flat[:7500])
    if not question:
        return None
    facts = narrative(flat)
    if not facts:
        return None
    start, end, passage = facts
    target = question[1].strip()
    if not (end <= question.start() or question.end() <= start):
        return None
    if not 9 <= len(target.split()) <= 68 or re.search(r"\b(?:brief facts|we hold|is hereby|supra|learned counsel submitted)\b", target, re.I):
        return None
    return {"input": {"reported_facts": mask(passage)},
            "targets": {"issues_to_research": [target[0].upper() + target[1:] + "?"]},
            "label_method": "extracted question and separate fact narrative", "rule": "judicial question",
            "lawyer_reviewed": False, "evidence": {"start": start, "end": end,
            "question_start": question.start(1), "question_end": question.end(1), "view": "whitespace-collapsed judgment"}}


def weak_example(text):
    flat = " ".join(text.split())
    framed = framed_example(flat)
    if framed:
        return framed
    # Restrict search to the opening narrative and capture exactly one sentence.
    for match in re.finditer(r"(?:^|(?<=[.!?])\s+)([A-Z][^!?]{20,900}?[.!?])(?=\s+[A-Z0-9]|$)", flat[:9000]):
        sentence = match[1]
        if re.search(r"\b(?:No|Nos|Mr|Mrs|Mst|Rs|i\.e)\.$", sentence, re.I):
            continue
        if not 13 <= len(sentence.split()) <= 85 or not FACT.search(sentence) or EXCLUDE.search(sentence):
            continue
        if any(c in sentence for c in ('"', "\ufffd", "“", "”")) or len(re.findall(r"[.;:]", sentence)) > 3:
            continue
        for name, domain, pattern, issue in COMPILED:
            if pattern.search(sentence):
                return {"input": {"reported_facts": mask(sentence)},
                        "targets": {"domains": [domain], "issues_to_research": [issue]},
                        "label_method": "fact-pattern rule", "rule": name, "lawyer_reviewed": False,
                        "evidence": {"start": match.start(1), "end": match.end(1), "view": "whitespace-collapsed judgment"}}
    return None
