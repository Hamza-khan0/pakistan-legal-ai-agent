from legal_ai.library import LegalLibrary
from legal_ai.text import fit_facts, sentences, windows

BAIL = ("The petitioner seeks pre-arrest bail in an FIR registered under the Pakistan Penal Code for issuing a "
        "cheque that was dishonoured. The petitioner should be granted bail before arrest.")


def test_catalogue_is_the_model2_statute_catalogue(library: LegalLibrary):
    from conftest import SYNTHETIC
    assert len(library.authorities) == (136 if SYNTHETIC else 2877)
    assert len(library.act_names()) == 12
    a = library.by_id["statute:crpc:498"]
    assert a.act == "crpc" and a.citation.startswith("Code of Criminal Procedure") and a.page and a.url


def test_search_finds_the_offence_and_the_bail_provision(library):
    # CrPC s.498 itself is missed: its catalogue text has OCR errors ("admission to bah") and only four
    # training cases cite it. See docs/pipeline.md, "Known limits".
    found = [a.id for a, _ in library.search(BAIL, k=10)]
    assert {"statute:ppc:489F", "statute:crpc:497"} <= set(found)


def test_act_filter_and_exclusion(library):
    found = library.search(BAIL, k=20, acts=["ni"], exclude=["statute:ni:118"])
    assert found and all(a.act == "ni" for a, _ in found)
    assert "statute:ni:118" not in [a.id for a, _ in found]


def test_ranks_are_reported_per_channel(library):
    (top, ranks), *_ = library.search(BAIL, k=1)
    assert ranks["fused"] > 0 and set(ranks) - {"fused"} <= set(library.channels)


def test_sentences_respect_abbreviations():
    text = "The FIR No. 12/2023 was lodged u/s 489-F PPC. Rs. 50,000 was paid on 1.2.2023. Mr. Ali denies it."
    parts = [text[s:e] for s, e in sentences(text)]
    assert parts == ["The FIR No. 12/2023 was lodged u/s 489-F PPC.", "Rs. 50,000 was paid on 1.2.2023.", "Mr. Ali denies it."]


def test_fit_facts_keeps_order_and_reports_omissions(tokenizer_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    filler = " ".join(f"The witness number {i} described the weather on that day in some detail." for i in range(40))
    facts = "The accused issued a cheque to the complainant. " + filler + " The cheque was dishonoured by the bank."
    text, omitted = fit_facts(tok, facts, "The cheque was dishonoured.", 128)
    assert len(tok(text, "The cheque was dishonoured.")["input_ids"]) <= 128
    assert omitted and text.startswith("The accused issued a cheque") and text.endswith("dishonoured by the bank.")
    unchanged, none = fit_facts(tok, "Short facts.", "An issue.", 128)
    assert unchanged == "Short facts." and none == []
    assert all(len(tok(w)["input_ids"]) <= 64 for w in windows(tok, facts, 64))
