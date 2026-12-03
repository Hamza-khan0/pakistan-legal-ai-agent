# Pakistani court judgments

The local collection lives under **data → Pakistani Court Judgments**. Open **Cleaned Judgments - Version 1** for the verified release. Files ending in JSONL contain one JSON record per line. A decision can resolve several appeals, and one dispute can generate several orders.

| Folder inside the release | What to use it for |
|---|---|
| Judgment Library | Search the cleaned judgments and orders. Each record has its text, source collections, detected case family, split and any supplied titles, dates, citations and case URLs. The separate case index contains tribunal listings that lack judgment text. |
| Judgment Text for Training | Use the text field for domain adaptation. The export picks the longest qualifying text in each detected family from the four sources with stated dataset or repository licenses. Some rights in underlying documents can differ from a repository's license. |
| Model 1 - Facts and Research Issues | Use only the input object as the prompt. The targets contain research questions and, when available, domains and missing information. Read label_method to distinguish authored vignettes, extracted court questions and fact-pattern rules. |
| Model 1 - Additional Cases for Review | Candidate fact-and-issue pairs from additional sources. A reviewer can check the text, label, source terms and evidence before promoting an example. |
| Sources and Quality Checks | Every accepted source occurrence, its raw file or row locator, rejected records and reasons, coverage counts and file checksums. Join the source ledger on judgment_id. |

Outside the release, **Original Downloads** preserves the source files and Sindh court index snapshots. **Saved Text From Downloads** caches text extraction. The GitHub repository holds the pipeline, documentation and short adapted teaching examples. The downloaded files and local release are excluded from Git.

## Collection and cleaning

### Verified first release

The pipeline examined 23,781 source entries. It retained 20,054 readable source occurrences, placed 2,250 text-free tribunal entries in the index and routed 1,477 entries to the quality ledger. After normalized text deduplication, the library contains 15,153 texts in 12,098 detected case families. These are text and family counts, not a census of Pakistani disputes.

| Source-attributed court | Distinct texts |
|---|---:|
| Sindh High Court | 8,436 |
| Supreme Court of Pakistan | 5,395 |
| Lahore High Court | 1,048 |
| District court, exact court unverified | 147 |
| Peshawar High Court | 50 |
| Federal Constitutional Court of Pakistan | 49 |
| Federal Service Tribunal | 28 |

Usable supplied decision dates range from 2002 to 2026. There are 6,693 texts without a usable supplied date, including a future date excluded from coverage statistics. The text-training export contains 3,048 training, 377 validation and 363 test documents. Model 1 has 79 training, six validation and 11 test examples across 15 authored vignettes and 81 weakly labelled examples. The additional review queue has 272 candidates.

1. Download versioned research archives or commit-pinned files. Read the Sindh court bulletin and all linked A.F.R. reports on its sitting-judge roster. Deduplicate the download links by the court's document identifier. Save the official URL and the download status. Some links labelled PDF serve Word-generated HTML.
2. Read existing text, PDF text layers, Word XML, HTML and tabular text fields. Preserve paragraph breaks where available. Normalize Unicode, control characters and redundant whitespace. Hold short, damaged and largely unreadable documents for review. Scanned pages can be missing text. This build uses embedded text and performs no new OCR.
3. Hash case-folded text with whitespace collapsed. Keep one library record per hash and retain all source occurrences. Group related records using available docket identifiers, neutral citations and similar textual content. The similarity check compares samples of overlapping 23-byte sequences. Alternate reports, related appeals and translations may still evade grouping. Common language or ambiguous dockets can also group distinct orders.
4. Assign a stable 80/10/10 target split by hashing each detected family. Related records share a split within the release. Preserve source categories as metadata. Some category folders conflict with the document heading. Dates remain unknown when a usable decision date was unavailable.
5. Mask recognizable emails, Pakistani mobile numbers and formatted national ID numbers in training text and extracted fact inputs. Party names and other identifying details may remain. The source library preserves original published text for checking.
6. For Model 1, adapt selected fact narratives by hand or extract a fact passage and pair it with an explicit court question or an issue suggested by a documented rule. The adapted examples include missing information. For example, a disputed common water source and access route can prompt research into pre-emption, demand and notice. Targets are research leads. Facts reported by a party remain allegations. No examples have lawyer sign-off. The validation and test files support pipeline experiments. A lawyer-reviewed set with checked dispute lineage is still needed for a performance claim.

## Sources

The official [Sindh High Court bulletin](https://caselaw.shc.gov.pk/caselaw/public/home) and [reportable decisions roster](https://caselaw.shc.gov.pk/caselaw/public/rpt-afr) provide primary court documents. The public bulletin and judge reports are a subset of the court's holdings.

The four sources selected for the text-training export are [Supreme Court labeled text on Kaggle](https://www.kaggle.com/datasets/muhammadahmad246/labeled-legal-cases-for-supreme-court-of-pakistan), [Supreme Court judges collection on Kaggle](https://www.kaggle.com/datasets/ammarshafiq/supreme-court-of-pakistan-judgments-dataset), [the Supreme Court PDF collection](https://github.com/sarim-01/Selenium-Web-Scraper) and [the Lahore High Court search collection](https://github.com/Hamza-AI-07/Lahore-High-Court-Judgements-Search-Engine). Kaggle lists Open Database and Database Contents terms for the labeled text and MIT for the judges collection. The two repositories list MIT.

Additional sources include [Pak-Law](https://huggingface.co/datasets/mahwizzzz/Pak-Law), [Supreme Court subject metadata and text](https://github.com/hase3b/SCPRAG), [Lahore High Court PDFs](https://github.com/xstreaminnovation/lhc_judgements_data), [Peshawar and district court research texts](https://github.com/hafeezahmadyt/legal-grammar-corpus-explorer), [Federal Constitutional Court PDFs](https://github.com/mariya-haque/fccp-judgments-rag) and [Federal Service Tribunal records](https://github.com/hamdan-ishfaq/FYP_LEGAL_CASE). The tribunal export contains many index-only records. The Pak-Law snapshot's individual URL fields are empty. Use the pinned collection, row and file locator for provenance.

[DigiLawyer](https://digilawyer.org/) returned a browser checkpoint. [Pakistan Law Site](https://www.pakistanlawsite.com/) presented subscription access and terms. Neither supplied documents for this release.

## Rebuild and verify

Run from the project root with Python 3.11. Use a new output folder for a new release. Keep the original Sindh snapshots and downloads to reproduce this particular collection because the live court indexes change.

```powershell
python -m pip install -r tools/judgment_corpus/requirements.txt
python -m tools.judgment_corpus.sources
python -m tools.judgment_corpus.sindh
python -m tools.judgment_corpus.build
python -m tools.judgment_corpus.verify
```

The verifier reconciles source counts, hash identities, input evidence offsets, declared split membership, family isolation and output checksums. It checks evidence locators mechanically. Legal correctness and representativeness require separate review.
