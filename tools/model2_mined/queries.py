"""Turn the opening of a decided case into a fact-and-hypothesis query with citations masked."""
import re

from tools.judgment_corpus.issues import FACT_START, QUESTION
from tools.judgment_corpus.quality import mask
from .citations import CITE

# The author line ("QAZI FAEZ ISA, J.") or the JUDGMENT/ORDER caption starts the opinion.
OPENING = re.compile(
    r"(?:\b[A-Z][A-Za-z.\s]{2,60},\s*(?:C\.?\s?)?J\.?\s*[:.\-]+|\bJ\s*U\s*D\s*G\s*M\s*E\s*N\s*T\b\s*[:.\-]*|\bO\s*R\s*D\s*E\s*R\b\s*[:.\-]*)"
)
HEARING = re.compile(r"Date of (?:hearing|decision)\s*:?\s*[\d./-]+", re.I)
# Case captions, order-sheet headings and appearance lists that can precede the facts.
PARTY = r"(?:Petitioner|Appellant|Respondent|Plaintiff|Defendant|Applicant|Complainant|State|Accused|Convict)s?"
CAPTION = re.compile(
    r"\bSHEET\b|JUDICIAL DEPARTMENT|\bVersus\b|\bvs?\.\s|\bPRESENT\s*:|"
    r"\b" + PARTY + r"(?:\s*\(s\))?(?:\s*\([^)]{0,40}\))?(?:\s+Nos?\.?\s*[\d&,\sto]+)?\s+by\b|"
    r"\bFor\s+(?:the\s+)?" + PARTY + r"\b|"
    r"Date of (?:hearing|decision)|where necessary|signature of (?:the )?Judge|"
    r",\s*(?:Sr\.\s*)?Advocates?\b|Advocates?\s+(?:Supreme|High)\s+Court|"
    r"Advocates?(?:[- ]General)?\s*(?:,\s*)?(?:for|on behalf of)\s+(?:the\s+)?" + PARTY + r"|"
    r"Prosecutor[- ]General|Advocate[- ]General|Attorney[- ]General|\bin person\b|Amic(?:us|i)\s+Curiae|"
    r"\b(?:ASC|AOR|AAG|DAG|DPG|DDPP|ADPP|APG|D\.?P\.?G|A\.?A\.?G|A\.?G\.?P|Addl?\.?\s*P\.?G)\b", re.I)
# The author line: "QAZI FAEZ ISA, J." or "Raheel Kamran J:-" or "Amin-ud-Din Khan, J."
AUTHOR = re.compile(
    r"\b(?:[A-Z][A-Z.'\s-]{2,60},\s*(?:C\.?\s?)?J\b|"
    r"[A-Z][A-Z'\s-]{2,60}?[.:\-]?\s*(?:C\.?\s?)?J(?=\s*[.:\-\u2013\u2014])|"
    r"[A-Z][a-z]+(?:[\s-]+(?:[A-Z][a-z.']*|ud|ul|ur|un|e|i)){1,5}\s*[,.:]?\s*(?:C\.?\s?)?J(?=\s*[.:\-\u2013\u2014]))"
    r"\s*[.:\-\u2013\u2014]*")
SENTENCE_END = re.compile(r"[.:;]\s+")
# Sentences from this point on report argument, reasoning or the outcome rather than facts.
STOP = re.compile(
    r"\b(?:we have heard|heard (?:the )?learned|learned (?:counsel|advocate|law officer|A\.?A\.?G|D\.?P\.?G|Additional)|"
    r"contended|contends|argued|submitted that|submits that|arguments?|in our (?:view|opinion)|we (?:are|find|hold|have|would|may|note)|"
    r"for the (?:foregoing |above |aforesaid )?reasons|is hereby|are hereby|accordingly|in view of|in the circumstances|"
    r"this (?:petition|appeal|application|revision|reference) is|is (?:dismissed|allowed|accepted|disposed|converted)|"
    r"are (?:dismissed|allowed|accepted|disposed)|stands? (?:dismissed|allowed)|leave (?:to appeal )?(?:is|was) (?:refused|declined)|"
    r"we (?:allow|dismiss)|pursuant to the last order|on the last date|comments|report (?:has been|was) (?:filed|submitted)|"
    r"held that|it is settled|settled law|precedent|supra)\b", re.I)
RUNNING_HEADER = re.compile(
    r"\b(?:(?:Civil|Crl|Criminal|Jail|Const|Constitutional|C|Cr|W|Writ|Tax|Income Tax|Customs|Sales Tax|S\.T)\.?\s*"
    r"(?:Misc\.?\s*)?(?:Appeals?|Petitions?|P|A|Revision|Reference|R|Applications?|M\.?A|Original|Review)\.?\s*"
    r"(?:Nos?\.?|Numbers?)\s*[\d\s,&/\-L()A-Z]{1,40}?\s*(?:of|/)\s*(?:19|20)\d\d)\s+\d{1,3}(?=\s)")
BARE_PROVISION = re.compile(
    r"\b(?:u/s\.?|[Ss]ections?|[Ss]s?\.|[Aa]rticles?|[Aa]rts?\.|[Oo]rder\s+[XVIL]+|[Rr]ules?)\s*"
    r"\d{1,3}(?:\s*-?\s*[A-Z]{1,2}\b)?(?:\s*\(\s*[0-9a-z]{1,4}\s*\))*"
    r"(?:\s*(?:,|/|and|&|or|read\s+with|r/w)\s*\d{1,3}(?:\s*-?\s*[A-Z]{1,2}\b)?(?:\s*\(\s*[0-9a-z]{1,4}\s*\))*)*"
    r"(?:\s*,?\s*(?:of\s+(?:the\s+)?)?(?:[A-Z][\w.'-]*\.?\s*){0,7}(?:Act|Ordinance|Order|Code|Rules|Constitution|PPC|P\.P\.C\.?|Cr\.?P\.?C\.?|C\.?P\.?C\.?|ATA)"
    r"(?:\s*,?\s*(?:19|20)\d\d)?)?")
SLASH_SECTIONS = re.compile(r"\b\d{2,3}(?:-?[A-Z])?(?:\(\w{1,3}\))?(?:\s*/\s*\d{1,3}(?:-?[A-Z])?(?:\(\w{1,3}\))?)+\s*,?\s*(?:PPC|P\.P\.C\.?|Cr\.?P\.?C\.?|C\.?P\.?C\.?)(?![A-Za-z])")
PROCEEDINGS = [
    ("bail_before_arrest", r"pre[- ]arrest bail|bail before arrest|ad[- ]interim (?:pre[- ]arrest )?bail", "The petitioner should be granted bail before arrest."),
    ("bail_after_arrest", r"post[- ]arrest bail|bail after arrest|\bbail\b", "The accused should be released on bail."),
    ("conviction_appeal", r"\bconvicted\b|\bconviction\b|sentenced", "The conviction and sentence should not be sustained."),
    ("acquittal_appeal", r"\bacquitted\b|\bacquittal\b", "The acquittal should be set aside."),
    ("tax", r"income tax|sales tax|customs|federal excise|assessment|Commissioner Inland Revenue|Collector of Customs|tax ", "The tax authority's order should be set aside."),
    ("service", r"civil servant|service tribunal|seniority|promotion|disciplinary|dismissed from service|removal from service|pension|appointment", "The service action against the employee should be set aside."),
    ("civil_decree", r"\bsuit\b|decree|plaintiff|defendant|civil revision|specific performance|pre-emption|possession", "The impugned civil judgment and decree should be set aside."),
    ("writ", r"writ petition|constitutional petition|constitution petition|W\.\s?P\.|C\.P\.", "The impugned action or order should be declared unlawful."),
]
PROCEEDING_RES = [(name, re.compile(pattern, re.I), text) for name, pattern, text in PROCEEDINGS]


def mask_provisions(text):
    text = CITE.sub("[provision]", text)
    text = BARE_PROVISION.sub("[provision]", text)
    text = SLASH_SECTIONS.sub("[provision]", text)
    text = re.sub(r"(?:\[provision\][\s,;&/]*(?:and|read with|r/w)?\s*)+\[provision\]", "[provision]", text)
    return mask(text)


def sentences(text):
    for m in re.finditer(r"[^.!?]*?(?:\b(?:No|Nos|Mr|Mrs|Mst|Rs|Dr|Ltd|Pvt|Crl|Cr|Civ|Const|Misc|Sr|Jr|vs|v|i\.e|e\.g|etc|St|Govt|Pak|Lah|Kar|Isl|Pesh|Bal|Sh|Muhammad|M|S)\.[^.!?]*?)*[.!?](?=\s+(?:[A-Z0-9(\"“])|$)", text):
        yield m.start(), m.end(), m.group(0).strip()


def skip_caption(flat, start):
    """Move past caption and appearance text at the start of the narrative, or None if it never ends."""
    for _ in range(8):
        hits = list(CAPTION.finditer(flat, start, start + 400))
        if not hits:
            return start
        last = hits[-1].end()
        author = AUTHOR.search(flat, last, last + 1200)
        if author:
            start = author.end()
            hearing = HEARING.match(flat, start)
            start = hearing.end() if hearing else start
        else:
            boundary = SENTENCE_END.search(flat, last)
            if not boundary:
                return None
            start = boundary.end()
        start = re.compile(r"(?:\d{1,2}[./-]\d{1,2}[./-](?:19|20)?\d\d\s*|[\s.:\-]+)*").match(flat, start).end()
    return None


def skip_author(flat, start):
    """Drop a case-number heading and author line that open the narrative."""
    author = AUTHOR.search(flat, start, start + 160)
    return author.end() if author else start


def fact_span(flat, max_words=110):
    """Return (start, end) of the opening factual narrative in a whitespace-collapsed judgment."""
    head = flat[:9000]
    marker = FACT_START.search(head)
    if marker:
        start = marker.end()
    else:
        opening = OPENING.search(head)
        if not opening:
            return None
        hearing = HEARING.search(head, opening.end(), opening.end() + 400)
        start = hearing.end() if hearing else opening.end()
    start = skip_caption(flat, start)
    if start is None:
        return None
    start = skip_author(flat, start)
    end, words = start, 0
    for s, e, sentence in sentences(flat[start:start + 2500]):
        if STOP.search(sentence):
            break
        n = len(sentence.split())
        if words + n > max_words:
            if words == 0:
                return None
            break
        end, words = start + e, words + n
    return (start, end) if words >= 40 else None


def hypothesis(flat, facts_text):
    """A court-framed question when present, otherwise the relief implied by the proceeding."""
    question = QUESTION.search(flat[:9000])
    if question:
        text = question.group(1).strip()
        if 9 <= len(text.split()) <= 60 and not re.search(r"\b(?:we hold|is hereby|supra)\b", text, re.I):
            return text[0].upper() + text[1:].rstrip(".") + "?", "court-framed question"
    window = flat[:3000] + " " + facts_text
    criminal = [name for name, pattern, _ in PROCEEDING_RES[2:4] if pattern.search(window)]
    if len(criminal) == 2 and not PROCEEDING_RES[1][1].search(window):
        return "The impugned criminal court decision should be set aside.", "proceeding template: criminal_order"
    for name, pattern, text in PROCEEDING_RES:
        if pattern.search(window):
            return text, f"proceeding template: {name}"
    return None, None


def build_query(text):
    flat = " ".join(text.split())
    span = fact_span(flat)
    if not span:
        return None
    raw = flat[span[0]:span[1]]
    facts = RUNNING_HEADER.sub("", raw)
    facts = " ".join(mask_provisions(facts).split())
    if len(facts.split()) < 40 or facts.count("[provision]") > 6:
        return None
    hyp, basis = hypothesis(flat, raw)
    if not hyp:
        return None
    return {"facts": facts, "hypothesis": " ".join(mask_provisions(hyp).split()), "hypothesis_basis": basis,
            "facts_char_span": list(span)}
