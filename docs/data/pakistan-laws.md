# Pakistan laws corpus

The corpus has two uses. It provides traceable legal passages for research and retrieval, and it provides legal text for domain adaptation experiments. A separate annotation queue helps prepare supervised data for the Pragmatic Legal Inference model.

## Verified v1 snapshot

The build indexed 735 PDFs, matched 675 supplied text exports, and accounted for all 25,722 physical pages. OCR recovered usable text on 906 of 1,269 attempted pages. The extraction review queue holds 363 pages.

The reference corpus has 61,941 passages. The 56,042 unique training-format records are distributed across 45,583 training, 4,767 validation and 5,692 test passages. The verification command found zero exact text duplicates and zero source groups crossing splits. The overlap ledger contains 101 signals covering 96 document pairs. Federal and Azad Jammu and Kashmir sources account for about 88% of the exported words.

The weak-label and review files contain 325 inherited subject records and 250 statutory illustration candidates. Supervised Model 1 examples require case-level annotation and review.

The local v1 `manifest.json` has SHA-256 `d95f404d9aae75d7252cabffd8421abc0c07468005ee0ba30dde1a8f44351208`.

## Reproduce a build

The pipeline accepts the split archives with their shared `Document_Index.csv` and `Source_Path_Map.csv`. Run the commands from the repository root. The v1 build used Python 3.11, PyMuPDF 1.27.2.3, and Tesseract 5.5 with English and Urdu OCR weights. The generated manifest records exact tool versions and SHA-256 values for the model files. Use the local archive paths and a Tesseract data directory that contains `eng.traineddata` and `urd.traineddata`.

```powershell
$archiveFolder = "C:/path/to/archives"
$work = "data/Pakistani Laws/Data Preparation Files"
$ocrWeights = "$work/OCR Language Files"
$output = "data/Pakistani Laws/Cleaned Laws - Version 1"

python -m pip install -r tools/law_corpus/requirements.txt

python -m tools.law_corpus.ingest `
  "$archiveFolder/Pakistan_Laws_1_Federal.zip" `
  "$archiveFolder/Pakistan_Laws_2_Provinces_and_Territories.zip" `
  --work $work --tessdata-dir $ocrWeights --jobs 6

python -m tools.law_corpus.build --work $work --output $output
python -m tools.law_corpus.verify $output
```

Ingest resumes from the saved files in `Saved PDF Text`. Each `Extraction Run` folder has an ID based on the archive checksums, extraction revision, and tool versions. A build verifies a staging directory before moving it to the requested output path. Use a new output directory for a different dataset version. The local corpus and OCR weights are ignored by Git. Open the [data folder guide](../../data/Start%20Here.md) for a plain-English map.

## What the pipeline changes

1. **Inventory and reconcile.** Read ZIP members as data. Match each PDF in both metadata files, verify its SHA-256, and attach its text export when present. Hash all other archive members, including collector notes and CSVs, for the inventory. Keep jurisdiction, subject, title, source locator and original collection path. Strip expiring signing parameters from source URLs while retaining the original URL in the input index.
2. **Recover text by physical page.** Read the PDF text layer and prefer the aligned supplied text if it has comparable coverage. Apply Unicode NFC, normalize control characters and excess edge whitespace, and retain internal spacing and line breaks. Remove isolated page counters where a repeated edge number matches a stable offset on at least four and at least 65% of the document's pages.
3. **OCR sparse or damaged text.** Render the affected pages locally and use English and Urdu Tesseract models. The extraction checks use character and word signals. OCR output needs at least 70 mean word confidence plus a usable text signal. Preserve likely blank pages and pages with suspect extraction in the page file, with review reasons for the latter.
4. **Find overlapping copies.** Use PDF byte hashes, whitespace-normalized complete-text hashes for documents with at least 80 words and no pages in extraction review, normalized titles, source URLs, identical pages of at least 120 words and five-word shingle similarity. Group likely related documents for splitting. Flag near-text similarity starting at 0.50 and split pairs together at 0.78 or above. Only exact complete copies share a training representative. Individual jurisdiction and edition records remain independently traceable.
5. **Create passages and splits.** Preserve each passage as a contiguous slice of its page. Give it the nearest detected provision or chapter hint when available. Navigation pages stay in the page file. Reference passages have a 260-word cap. Training excludes fragments shorter than 12 words, repeated exact copies and repeated exact normalized passages. Assign linked source groups together and target an 80/10/10 ratio by usable word count.
6. **Verify.** Check archive-to-document coverage, page numbering, exact character-span matches, eligible text coverage, unique training hashes, split membership and output checksums. Headings, document types, jurisdiction and subject are carried as supplied or heuristic hints. Check the original page for legal reliance, especially for scanned and tabular material.

## Read the outputs

Files use UTF-8. Each JSONL line is an independent record.

| File | Record and key fields |
|---|---|
| `inventory.jsonl` | One ZIP member with archive name, member path, role, byte length, SHA-256 and linked document ID when applicable |
| `documents.jsonl` | One indexed PDF with `document_id`, source locator, archive jurisdiction, subject, hashes, quality counts, `split_group_id` and `training_representative_id` |
| `pages.jsonl` | One physical page per document. Includes 1-based PDF page number, cleaned text, extraction method, script hint, quality status, navigation flag and OCR confidence where applicable |
| `passages.jsonl` | One contiguous passage with an ID, document ID, 1-based PDF page, and 0-based half-open Unicode character offsets into that page's cleaned text |
| `overlap.jsonl` | One detected overlap relation with the detection method and whether the pair was grouped for splitting |
| `review_pages.jsonl` | One page requiring extraction review, with the original-document locator and reason |
| `training/*.jsonl` | A text training, validation or test split. The `text` field is the model text. Metadata allows audit and grouping |
| `subject_seeds.jsonl` | Document-level subject tags inherited from the index, recorded as weak labels |
| `model1_illustration_review.jsonl` | Statutory illustration locations for human annotation. Source ranges may contain illustrative outcomes |
| `DATA_CARD.md`, `audit.json`, `manifest.json` | Build results, quality findings, verification and reproducibility details |

Near-duplicate signals are approximate. A shared short legal provision, reorganized text, or a translated edition can evade these checks. The output assigns source scope from the supplied collection. Separate authority review can establish edition dates, amendments and legal currency.

## Prepare supervised examples for Model 1

Aim for one decision-point vignette per record. Record the case facts, the question or goal if supplied, jurisdiction when known, and the procedural stage. Preserve the distinction between alleged, disputed and undisputed facts. Remove outcome and reasoning text from model inputs when starting from a later judgment. Link each fact to its source page or paragraph so a reviewer can check the summary.

Annotate legal domains, issues worth investigating, possible remedy categories and missing facts as separate targets. An issue can be an appropriate research lead even when the facts are insufficient to reach a conclusion. Keep unreviewed labels distinct from explicit negative assessments. An annotator can record whether an issue is stated in the request or inferred from the facts and goal.

Use public case facts and questions, or adapt a statutory illustration into a neutral fact-only vignette for reviewer approval. The illustration queue provides locations to start from. When adapting an illustration, withhold its legal conclusion from the model input and keep a source link in the annotation. Freeze evaluation splits by case lineage, including alternate reports, appeals, pleadings from the same dispute and paraphrases.
