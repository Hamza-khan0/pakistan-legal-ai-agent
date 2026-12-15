# Milestone 5 · Reasoning validation

## Scope and reproduction

The December 16, 2026 evaluation used invented facts. No lawyer has approved the examples, the expected labels or the resulting report. These checks support review and do not establish legal accuracy.

Run the offline suite with `python -m pytest -q`. The following commands explicitly invoke the configured provider and incur charges. Keep credentials in the private .env. The first command transmits synthetic facts and the indexed text of PPC 489-F. It requires the [local knowledge index](knowledge.md). The remaining commands send fictional rules and claims.

```powershell
python -m legal_ai.evaluate_reasoning --live
python -m legal_ai.evaluate_arguments --live
python -m legal_ai.evaluate_arguments --live --full-quotes
```

The graph runs the intake agent, manager, five specialists, drafter and verifier. The evaluation deliberately fixes the evidence to one indexed provision, isolating reasoning from [PH-RAG retrieval](hybrid.md). It uses one manager question, no extra research rounds and one redraft. The generated result.json and review.md stay under data/Case Runs/Reasoning reviews. The original report and review sheet should be assessed together. Model output can vary between runs.

## Results

The live Anthropic run used claude-opus-5-5. It made 12 calls, consuming 47,900 input tokens and 31,511 output tokens according to provider usage. Five supplied factual quotations matched the synthetic statement and seven facts were marked missing. The initial draft had two passing, one qualified and three failed paragraphs. The redraft had two passing and four qualified paragraphs. The authority text matched the cleaned source. Its edition date remained unknown.

The original screen rejected findings that referenced missing facts. Offline replay of the same specialist responses with the revised screen yielded the following counts. The saved report preserves the original run. Replay did not regenerate the manager or draft.

| Specialist | Retained | Conditional | Rejected after replay |
|---|---:|---:|---:|
| Research | 1 | 5 | 0 |
| Analysis | 1 | 6 | 0 |
| Opposing | 0 | 4 | 0 |
| Procedure | 0 | 5 | 0 |
| Strategy | 0 | 3 | 0 |

A retained finding passed checks on the references it supplied. Conditional findings are presented as leads with explicit missing fact IDs. Unknown IDs, excluded sources, fabricated quotations and unreferenced findings are rejected. This measures traceability. Specialist usefulness and completeness require independent assessment.

The [paired controls](../legal_ai/reasoning_cases.json) cover extensions, cumulative lease requirements, employment review and disputed payment. Each pair uses the same record and authority. With shortened quotations the verifier qualified three defensible answers for missing context. With full quotations it passed the four defensible claims and failed the four deliberately unsound claims. This is a small diagnostic set. The author chose the labels, and the verifier saw the supplied evidence without the expected labels.

## How to review

1. Match every paragraph ID to its fact IDs, source file, page and quoted words. Inspect conflicting accounts separately. DOCX uses one logical page with body paragraphs and table rows in document order. Native PDFs retain page numbers. Scanned inputs use English OCR. Inspect OCR and complex layouts manually. Tests exercise text, table-based DOCX, native PDF and scanned PDF.
2. Check citation IDs, source excerpts, locators and legal context. For canonical references the verifier rereads checksum-checked text and compares metadata. A changed, unavailable or later-dated source fails. Unknown dates, jurisdiction differences, later editions, amendment candidates and judicial treatment require manual checks. A source date is not an effective date. Legacy records lack canonical checks. No live citator determines repeal, reversal or binding effect.
3. Inspect qualifications, withheld claims and specialist notes. Record agreement, corrections, overlooked adverse material and the review date for each paragraph. Use the workspace feedback form or `python -m legal_ai.review result.json --kind wrong_analysis --target P1 --reviewer NAME --note "correction"` for a specific finding. Feedback remains unreviewed until independently checked.
