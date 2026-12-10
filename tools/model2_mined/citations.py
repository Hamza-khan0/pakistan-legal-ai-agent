"""Find statutory provision citations in Pakistani judgment text."""
import re

# Canonical act key -> regex alternatives for how judgments name it.
ACT_ALIASES = {
    "crpc": r"Cr\.?\s?P\.?\s?C\.?|Code\s+of\s+Criminal\s+Procedure(?:,?\s*1898)?|Criminal\s+Procedure\s+Code(?:,?\s*1898)?",
    "ppc": r"P\.?\s?P\.?\s?C\.?|Pakistan\s+Penal\s+Code(?:,?\s*1860)?|Penal\s+Code",
    "cpc": r"C\.?\s?P\.?\s?C\.?|Code\s+of\s+Civil\s+Procedure(?:,?\s*1908)?|Civil\s+Procedure\s+Code(?:,?\s*1908)?",
    "qso": r"Qanun[\s-]*e[\s-]*Shahadat(?:\s+Order)?(?:,?\s*1984)?|Q\.?\s?S\.?\s?O\.?",
    "constitution": r"(?:the\s+)?Constitution(?:\s+of\s+(?:the\s+)?Islamic\s+Republic\s+of\s+Pakistan)?(?:,?\s*1973)?",
    "ito2001": r"Income\s+Tax\s+Ordinance,?\s*2001|I\.?T\.?O\.?,?\s*2001|(?:the\s+)?Ordinance\s+of\s+2001",
    "customs": r"Customs\s+Act(?:,?\s*1969)?",
    "salestax": r"Sales\s+Tax\s+Act(?:,?\s*1990)?",
    "landacq": r"Land\s+Acquisition\s+Act(?:,?\s*1894)?",
    "ni": r"Negotiable\s+Instruments?\s+Act(?:,?\s*1881)?|N\.?\s?I\.?\s?Act",
    "tpa": r"Transfer\s+of\s+Property\s+Act(?:,?\s*1882)?|T\.?\s?P\.?\s?Act",
    "nao": r"National\s+Accountability\s+Ordinance(?:,?\s*1999)?|N\.?A\.?O\.?(?:,?\s*1999)?|NAB\s+Ordinance(?:,?\s*1999)?",
    "excise": r"Federal\s+Excise\s+Act(?:,?\s*2005)?",
    "arms": r"Pakistan\s+Arms\s+Ordinance(?:,?\s*1965)?",
    "mflo": r"Muslim\s+Family\s+Laws?\s+Ordinance(?:,?\s*1961)?|M\.?F\.?L\.?O\.?",
}
ACT_RE = "|".join(f"(?P<{k}>{v})" for k, v in ACT_ALIASES.items())
NUM = r"\d{1,3}(?:-?[A-Z]{1,2})?(?:\s*\(\s*[0-9a-z]{1,4}\s*\))*"
NUMS = rf"{NUM}(?:\s*(?:,|/|and|&|or|read\s+with|r/w)\s*{NUM})*"
UNIT = r"(?P<unit>[Ss]ections?|[Ss]s?\.|[Uu]/[Ss]\.?|[Aa]rticles?|[Aa]rts?\.|[Oo]rder\s+[XVIL]+\s*,?\s*[Rr]ules?)"
CITE = re.compile(
    rf"{UNIT}\s*(?P<nums>{NUMS})\s*,?\s*(?:of\s+(?:the\s+)?)?(?:said\s+)?(?P<act>{ACT_RE})(?![A-Za-z])"
)
ONE_NUM = re.compile(NUM)


def base_number(token):
    """'497(2)' -> '497', '302-B' or '302B' -> '302B', '9(c)' -> '9'."""
    m = re.match(r"(\d{1,3})(?:-?([A-Z]{1,2}))?", token)
    return m.group(1) + (m.group(2) or "") if m else None


def find_citations(text):
    """Yield (act_key, unit_kind, base_number, char_start, char_end)."""
    for m in CITE.finditer(text):
        act = next(k for k in ACT_ALIASES if m.group(k))
        unit = m.group("unit").lower()
        if unit.startswith("order"):
            continue  # CPC Order/Rule citations need a separate schedule resolver.
        kind = "article" if unit.startswith("art") else "section"
        if (kind == "article") != (act in {"constitution", "qso"}):
            # QSO uses Articles; Constitution uses Articles; others use sections.
            if not (act == "qso" and kind == "section"):
                continue
        for n in ONE_NUM.finditer(m.group("nums")):
            b = base_number(n.group(0).replace(" ", ""))
            if b:
                yield act, kind, b, m.start(), m.end()
