# Milestone 2 · Inspect the legal library

The independent SQLite index lives under `data/Legal Library Index/knowledge.sqlite`. Keep the two cleaned releases beside it. The index contains private text derivatives, case metadata and source pointers. Keep all three out of Git. No training release, checkpoint, network connection or API key is needed to build or inspect this library.

## Build and check

Run from the repository root with the project environment active. Python needs SQLite FTS5. Use `LEGAL_AI_KNOWLEDGE` in the ignored `.env` to override the output location.

- `data/Pakistani Laws/Cleaned Laws - Version 1/` supplies documents.jsonl and pages.jsonl.
- `data/Pakistani Court Judgments/Cleaned Judgments - Version 1/` supplies Judgment Library/judgments.jsonl and Sources and Quality Checks/accepted_sources.jsonl.

```powershell
python -m legal_ai.knowledge.build
python -m legal_ai.knowledge stats --verify
python -m legal_ai.knowledge search "dishonestly cheque 489-F" --kind section --limit 3
python -m legal_ai.knowledge show pk-law-d9ca499b14f06ef85604:section:489F
python -m legal_ai.knowledge show pk-law-0d5f083b511f00554188:section:497
python -m legal_ai.knowledge search "dishonoured cheque" --kind judgment --jurisdiction Sindh
python -m legal_ai.knowledge versions constitution --as-of 2010-01-01
```

PowerShell can pass the first result directly to the inspector. The final command opens the whole instrument when a provision boundary is doubtful.

```powershell
$hits = python -m legal_ai.knowledge search "cheque dishonestly" --kind judgment --jurisdiction Sindh | ConvertFrom-Json
python -m legal_ai.knowledge show $hits[0].ref
python -m legal_ai.knowledge links $hits[0].ref --limit 20 --offset 0
python -m legal_ai.knowledge show pk-law-d9ca499b14f06ef85604:instrument:
```

Builds stage a fresh database, check SQLite and FTS integrity and atomically replace the old file. Stop active readers before replacement on Windows. Rebuild after changing any input or extraction code. Each read checks SHA-256 of the exact cleaned JSONL lines it uses. The verification command checks all indexed text records. These checks detect changed text files. They do not establish authenticity of a PDF or validate OCR, editorial metadata or completeness of the collection.

## What the December 2026 local build contains

| Material | Count | Interpretation |
|---|---:|---|
| Law documents | 735 | Includes 493 federal and 31 Sindh documents after classifying the Sindh-hosted Constitution as federal |
| Numbered spans | 15,895 | 13,618 sections, 956 articles and 1,321 rules, all machine extracted |
| Page entries | 22,127 | Fallbacks, often overlapping numbered spans |
| Judgments | 15,153 | Includes 8,436 Sindh High Court records. Every record has a source locator and 8,464 have original case URLs |
| Candidate citations | 143,427 | Repeated mentions and multiple editions can produce several edges |
| Amendment spans | 75 | 11 candidate links to numbered targets |
| Dated sources | 8,438 judgments and 15 instruments | One explicit later-edition link between constitutional snapshots |
| Verified text records | 40,875 | 25,722 law pages and 15,153 judgments |

Coverage expands through indexing existing releases. No new downloads were needed. Counts refer to records, which can include mirrors and historical editions. Provincial law coverage remains uneven.

## Read the evidence

- A public reference combines the source ID, kind and number. Keep the trailing colon for a judgment or instrument. The page range uses the source's page numbers. Character offsets are zero-based and exclude the end. Multi-page provisions start on the first page and stop on the last. Whole instruments join pages with two newlines.
- The extractor selects increasing numbered headings, restores short intervening provisions and retains the source between boundaries, including provisos and exceptions. Missing headings can merge neighbors. Marginal notes, scans, schedules and compilations can produce false boundaries. Check the enclosing instrument and PDF before relying on a span.
- Judgment inspection returns the full text plus candidate facts, issues, reasoning and holding spans. These are cue matches. They can describe a party's submissions or a quoted decision. Empty arrays mean unknown. 1,778 judgments had no recognized cues. Court tier and jurisdiction describe the source. They cannot decide binding effect.
- Graph rows expose the opposite endpoint. For outgoing links the inspected record is the source. For incoming links the returned record is the source. Slice that source's text with evidence_start and evidence_stop. Edition links use both document titles as evidence. Citation links use the recognized Act and number. Amendment targets use the amending document's title and instruction. Confirm each match and edition independently.
- Search supports repeated kind, family and jurisdiction filters. A date cutoff excludes unknown dates. Dates come from unambiguous parseable source metadata or an explicit edition title. A snapshot date does not establish commencement, repeal or applicability on that day. The library preserves amendments separately and never synthesizes consolidated law.

## Assistant integration

Milestone 3 replaces the interleaving described below with [five-channel retrieval and fusion](hybrid.md). The final package retains the complete source alongside model excerpts.

The original Model 1 → search → Model 2 → Model 3 flow stays intact. When the index exists, PH-RAG interleaves full-text statute and judgment matches with optional training-catalogue hits mapped back to their source. A Sindh search includes federal material. Narrow retries use Act families. Without the index the pipeline warns and falls back to its previous catalogue. Existing benchmark results apply only to that catalogue.

The models score a contiguous window of up to 370 tokenizer pieces, leaving space within the 384-token limit. The package records its character offsets. Numbered spans up to 8,000 characters are restored for inspection by downstream agents. Longer spans, judgments and pages carry excerpt IDs and a reference for full inspection. Model 3 remains advisory. Score quality for judgments needs lawyer-reviewed evaluation.

All nine language-model roles use the existing LangChain chains and LangGraph workflow. Copy missing settings from [.env.example](../.env.example) to the private `.env`. Set ANTHROPIC_API_KEY locally and choose LEGAL_AI_LLM or per-role overrides. Only run hosted agents with material authorized for that provider. The offline index and three local models make no Anthropic calls. See the [system guide](system.md) for the agent workflow and [engineering guide](stabilization.md) for test setup.
