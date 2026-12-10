# Model 3 evidence-sufficiency data

In the [system diagram](../../Pakistan%20Legal%20AI%20System%20Diagram.html), Model 3 asks **"Do we have enough?"** after Model 2 has ranked the retrieved authorities for an issue. It checks whether the combined evidence covers the issue and packages the supporting passages, adverse authority, citations and open questions for the agents. A gap sends the system back to search (missing authority) or to the client (missing fact). After limited retries, the conclusion is qualified or withheld.

**Release 1** is the first training release. It is built from Model 2 Release 2 and keeps its splits.

## Release 1 at a glance

| Split | Issues | Packages | Authority items | Sufficient | Missing authority | Missing fact | Both |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 1,282 | 5,138 | 25,322 | 1,810 | 2,564 | 491 | 273 |
| Validation | 162 | 656 | 3,271 | 228 | 324 | 68 | 36 |
| Test | 145 | 602 | 2,995 | 207 | 290 | 66 | 39 |

Validation and test each hold over 100 fact-gap packages and over 300 authority-gap packages. That is enough to estimate either gap's AUROC to within about ±0.06 and ±0.04 (95%).

A **package** is one issue (facts and the legal question) with a set of 2–6 candidate authorities, the shape of input Model 3 receives from Model 2. Each issue gives several packages that differ in what was removed. The issues are 1,554 court-citation queries from Supreme Court and Lahore High Court judgments and the 58 assistant-authored pilot queries. Of these 1,612, 23 were skipped for lacking a cited provision or enough uncited ones.

## How the labels are made

Model 2 Release 2 records, for each issue, the provisions the deciding court cited (grade 1, or grade 2 when quoted or cited repeatedly) and six provisions it did not cite. The builder in `tools/model3_data` turns each issue into labelled packages by controlled ablation.

| Variant | What changes | Label |
|---|---|---|
| `complete` | every cited provision is present | sufficient |
| `missing_essential` | one or two essential provisions are removed | missing authority |
| `missing_background` | only background (grade-1) provisions are removed | sufficient |
| `no_positive` | only uncited provisions remain | missing authority |
| `fact_removed` | the fact sentence an included provision rests on is removed (up to three packages per issue, one per anchored sentence) | missing fact |
| `both_gaps` | one essential provision and another's factual basis are removed | both |

- **Essential provisions** are the grade-2 positives when an issue has any, and otherwise every cited provision. 43% of issues have no grade-2 positive.
- **Uncited provisions** fill each package. Every package's total size is drawn from the same range for all variants of an issue (one more than the issue's cited provisions, up to six). The number of items therefore does not reveal a removal: package size predicts the authority gap at AUROC 0.47–0.48. An uncited provision whose wording nearly duplicates a removed one (word overlap ≥ 0.6, as with PPC s.375 beside a removed s.376) is never used as filler.
- **Factual basis.** The sentence a provision rests on is located by the first of these that finds exactly one sentence. Each removed sentence records which rule found it (`removed.fact_sentence.basis`).
  1. *Annotated alignment*, for the pilot.
  2. *Provision cited in the facts*: the court cited the provision inside the fact narrative itself. The masked `[provision]` in the sentence is matched to that citation through the words leading into it, as in "a regular first appeal under [provision]" for CPC s.96.
  3. *Provision text*: the sentence shares the most distinctive words with the provision text. That means at least two words, each rare among both statutes and case narratives, with a clear margin over the next sentence. Examples: a sentence about diyat anchors PPC s.316, and advance tax at import anchors ITO s.148.
  4. *Court's citation context*: the sentence restates the court's own reasoning where it cites the provision after the facts. That needs at least three distinctive shared words, and capitalized names are ignored, so an appeal "within limitation but unaccompanied by court-fee" anchors CPC s.149.
  
  Generic procedural vocabulary (*accused, appellant, sentence, impugned, dated…*), Act names, and month and number words never count. In the test split, 50 fact gaps come from rule 2, 25 from rule 3 and 30 from rule 4.
- **Equal-length packages.** When an issue gets fact-gap packages, each of its other packages loses a *control sentence* instead. A control sentence shares almost no distinctive words with any cited provision and anchors none. Every package of the issue is then one sentence shorter, so a shorter fact pattern does not by itself reveal a gap. Fact-gap packages are built only for issues that have a control sentence. A build-time check found that facts length alone predicted the fact gap at AUROC 0.74–0.79 before this balancing, and 0.57–0.65 after. The remainder comes from issues that cannot be balanced; they have no fact gap and keep their full facts.

| Field | Level | Meaning |
|---|---|---|
| `authority_gap` | package | an essential provision is missing |
| `missing_acts` | package | the Acts (or case law) of the missing essential provisions: where to search again |
| `fact_gap` | package | an included provision's factual basis was removed |
| `decision` | package | `sufficient`, `missing_authority`, `missing_fact` or `missing_authority_and_fact` |
| `include` | authority | 1 if the court cited it, 0 if not |
| `facts_support` | authority | for cited provisions: 0 when its factual basis was removed, 1 when intact, null when no basis could be located |
| `stance` | authority | supporting, neutral or adverse; pilot only (213 items) |

Every package also records what was removed (`removed.authority_ids`, `removed.fact_sentence` with its character span in the original facts). Each package keeps its Model 2 grade per item for analysis. None of these fields are model inputs.

## What the labels do and do not teach

- **Citation stands in for necessity.** "Essential" means the court relied on the provision, not that a lawyer judged it indispensable. Courts also leave relevant provisions uncited, so an uncited filler can be genuinely relevant and some `sufficient` packages may not be.
- **Fact gaps rest on wording and citation position.** The factual basis is located through where the court cited the provision and through shared wording. A fact the provision needs, never tied to it in the judgment's words, is not detected. 583 issues have no uniquely anchored sentence, 274 have no control sentence to balance length, and 154 have too few sentences, so none of these contributes a fact-gap package. Fact gaps are therefore rarer than authority gaps, and the notebook up-weights them. A spot check of 14 removed sentences found them plausibly tied to their provision. When the court cited a provision inside the facts, the removed sentence is often the procedural one, such as the provision an appeal or petition was filed under.
- **Removed text is the only missing fact.** A fact gap means a sentence present in the court's narrative was taken away. It does not model facts that were never alleged.
- **Stance is barely supervised.** Only 141 pilot items carry stance, so the adverse and supporting lists in the gate's output are weak until reviewed stance labels exist. The gate reports each stance with its probability.
- **Statutes, not precedents.** Apart from five pilot passages, every authority is a statutory provision, matching what Model 2 is trained to rank. Precedents retrieved by the search step are outside what this release teaches.
- **One flag per authority.** The diagram's package "flags whether the facts support each legal requirement". Here a requirement is one provision: the flag says whether the facts establish what that provision needs, not each separate element inside it.
- **No lawyer review.** None of the labels has been reviewed by a lawyer.

## Baselines to beat

`baselines.json` records non-learned scores on the court-citation packages. AUROC is threshold-free: 0.5 is chance.

| Method | Validation AUROC | Test AUROC |
|---|---:|---:|
| Authority gap: citing-context BM25, share of its top 3 provisions absent from the package | 0.624 | 0.556 |
| Fact gap: weakest lexical support of the package's best-matching authority | 0.576 | 0.603 |
| Include: citing-context BM25 score of each authority | 0.611 | 0.619 |

The citing-context ranker is Model 2's strongest baseline. It indexes each provision with its text plus the facts of training cases that cited it. Always predicting "sufficient" is right on about 55% of court-citation packages for the authority gap, and about 83% for the fact gap. That is why F1 and AUROC are reported, not accuracy.

## Train the gate in Colab

Upload **Model 3 Training Data → model3-release-1.zip** to **My Drive → Pakistan Legal AI → Model 3 → Data**. Then open the [notebook](../../models/model_3/Model%203%20-%20Evidence%20Sufficiency%20Gate.ipynb) in Colab with a T4 runtime and run all cells.

- **Model 2 start.** If the trained Model 2 export exists at **Model 2 → Training Checkpoints → bert-release2 → Inference**, both encoders and the cross-attention blocks start from it. Otherwise they start from BERT. The choice is written to `initialization.json` in the run folder and never changes on resume.
- **Architecture.** Each authority is fused with the facts and issue through Model 2's two bidirectional cross-attention blocks. A two-layer set transformer then lets the authorities and a package token attend to each other. The heads are authority gap, fact gap, missing Acts, and per-authority include, factual support and stance.
- **Defaults.** Eight epochs of 1,282 steps. Each step trains one package. Each epoch visits every training issue once and cycles through its variants. The top four layers of each encoder are fine-tuned, checkpoints are saved every 500 steps and at each epoch end, and the run ID is `bert-release1`.
- **Selection and calibration.** Validation picks the epoch by the mean authority-gap and fact-gap AUROC on court-citation packages. It then calibrates the decision thresholds, which are exported with the model.
- **Outputs.** The run folder receives `validation-history.json`, `validation-metrics.json`, `test-metrics.json` and the `Inference` bundle. The notebook prints test results beside the baselines, broken down by variant, and a gate decision for a test issue.

`assess(model, tokenizer, facts, issue, evidence, thresholds, retries_used)` is the gate for one issue. `evidence` is Model 2's ranked authorities, given as authority records or `(id, text)` pairs. It returns:
- the decision and the next actions: *proceed*, *search again* (narrower toward the predicted Acts, or broader when nothing fits), *ask for clarification*, or *qualify or withhold* once `MAX_RETRIES` is reached;
- the evidence package: supporting, neutral and adverse authorities, each with its citation (for example *Pakistan Penal Code, Section 302*), source URL and PDF page, the passage itself, and whether the facts establish what it requires;
- the authorities whose factual basis is missing, with open questions about them.

`assess_case(model, tokenizer, facts, issues, thresholds)` runs the gate on every issue Model 1 raised for a case. The case proceeds to analysis only when every issue is covered.

The local CPU smoke run uses a reduced model on real packages from both label sources. It covers Model 2 initialization from a stand-in export, a deliberately damaged checkpoint, identical weights after resume, threshold calibration, the SafeTensors round trip and the retry limit.

## Files in Release 1

| File | Contents |
|---|---|
| `packages.jsonl` | One package: facts (after any ablation), issue, items with their labels, package labels, variant, label source and what was removed. |
| `authorities.jsonl` | The 1,493 authorities used, with their Act (`act`) and Model 2 source metadata. |
| `queries.jsonl` | The originating Model 2 issues, with judgment provenance and unablated facts. |
| `verification-report.json` | SHA-256 digests and record counts, the Model 2 files it was derived from, label definitions, split statistics, token maxima and build notes. |
| `baselines.json` | The baseline scores above. |

## Rebuild Release 1

With Model 2 Release 2 in place, run `python -m tools.model3_data.build` from the repository root. It writes **data → Model 3 Training Data → Release 1** and `model3-release-1.zip`. The build checks every package's labels against what was removed, split isolation, and token limits under the BERT uncased vocabulary (facts and issue ≤ 256, authority ≤ 384). The same inputs reproduce byte-identical files.
