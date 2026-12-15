# The evidence pipeline (PH-RAG)

When the [independent knowledge index](knowledge.md) is present, search also covers judgments, expanded legislation and source pages. The original twelve-Act catalogue remains the benchmark and fallback.

`legal_ai` runs the **Find evidence with PH-RAG** stage of the [system diagram](../Pakistan%20Legal%20AI%20System%20Diagram.html) on one case. The [system guide](system.md) covers the stages around it:

1. **Model 1 · What should we search for?** reads the facts with the client's objective, jurisdiction and procedural stage. It names the areas of law, the implicit issues, possible remedies and missing facts.
2. **Search the legal library.** Each issue becomes a query that searches the library by keywords, by citing context and, when available, by meaning.
3. **Model 2 · Which authorities fit?** scores each candidate's applicability to the facts and the issue. The package order combines Model 2's rank with the search's rank.
4. **Model 3 · Do we have enough?** checks whether the top six authorities cover the issue and packages them as supporting, adverse or neutral.

When the evidence falls short and Model 3 is [relied on](#model-3-is-advisory-until-it-passes-a-check), the pipeline follows the diagram's branches:
- **Missing authority:** search again. A narrower search covers the Acts Model 3 predicts and keeps the authorities it retained; a broader one searches twice as deep with no Act filter.
- **Missing fact:** ask the client. With `--interactive` the answer is added to the facts and the issue is checked again; otherwise the issue stops at *needs client facts*.
- **After two retries:** qualify or withhold the conclusion.

The report lists every search round, the final evidence package for each issue, and the questions for the client.

## Run it

```powershell
python -m legal_ai --facts "The complainant says the accused took a loan and gave a cheque that was dishonoured..." --objective "Release on bail" --jurisdiction Punjab --stage "Post-arrest bail"
```

Use `--facts-file case.txt` for longer accounts, and repeat `--issue "<hypothesis>"` to test your own issues instead of Model 1's. `--json report.json` saves the full report. `--markdown report.md` writes the Markdown to a file instead of printing it.

From Python:

```python
from legal_ai.pipeline import Case, Pipeline
pipeline = Pipeline.load()
report = pipeline.run(Case(facts="...", objective="...", jurisdiction="Punjab"))
```

## What it needs

| Component | Where it looks | Status |
|---|---|---|
| Model 1 | `models/model_1/Trained Checkpoints/bert/first-run/Inference` | Run `python -m legal_ai.models.model1` once to export the newest verified training checkpoint, then `python -m tools.model1_calibration.recalibrate` to refit its output layers and set its thresholds. |
| Model 2 | `models/model_2/Training Checkpoints/bert-release3/Inference` | **Required.** Copy the folder from **My Drive → Pakistan Legal AI → Model 2 → Training Checkpoints → bert-release3 → Inference**. |
| Model 3 | `models/model_3/Training Checkpoints/bert-release1/Inference` | Copy it from Drive. Without it a stand-in packages the top six as **unchecked**. With it, the gate is advisory until it passes the check below. |
| Library | `data/Model 2 Training Data/Release 2` | The 2,877 statute provisions Models 2 and 3 were trained on. |
| Vectors | the local Hugging Face cache | Optional. See below. |

Each path can be overridden: `LEGAL_AI_MODEL1`, `LEGAL_AI_MODEL2`, `LEGAL_AI_MODEL3`, `LEGAL_AI_MODEL2_RELEASE`, `LEGAL_AI_INDEX`, and `LEGAL_AI_EMBEDDING` (set it to `none` to turn vectors off). Every bundle's weights are checked against the SHA-256 in its `model.json` before loading.

## The library search

The canonical index uses [five-channel PH-RAG](hybrid.md). The following catalogue description and historical scores apply to the fallback search and original benchmarks.

The library is Model 2's statute catalogue: 2,877 provisions of the Constitution, PPC, CrPC, CPC, Qanun-e-Shahadat Order, Income Tax Ordinance 2001, Customs Act, Sales Tax Act, Federal Excise Act, Land Acquisition Act, Negotiable Instruments Act and Transfer of Property Act. Each provision keeps its source PDF and page.

Three channels rank it, and weighted reciprocal rank fusion combines them:

| Channel | What it matches | Weight |
|---|---|---:|
| Citing context | the provision's text plus the facts of training cases whose court cited it | 1.0 |
| Keywords | BM25 over the provision's text | 0.2 |
| Meaning | Qwen3-Embedding-0.6B vectors (when cached) | 0.5, provisional |

`python -m legal_ai.evaluate_search` measures each channel on Model 2's held-out court-citation queries. It reports the share of each case's cited provisions found in the top *k* (validation, 159 queries):

| | recall@10 | recall@30 | recall@50 | recall@100 |
|---|---:|---:|---:|---:|
| Keywords | 0.087 | 0.115 | 0.156 | 0.201 |
| Citing context | 0.375 | 0.575 | 0.662 | 0.748 |
| Equal-weight fusion | 0.205 | 0.453 | 0.571 | 0.680 |
| Weighted fusion (used) | | 0.590 | 0.652 | |

Equal weights let the weak keyword channel drag recall down, which is why the weights differ. The pipeline hands Model 2 the top 50. About two-thirds of the provisions a court actually cited are in that pool, so Model 2 cannot rank the other third.

**Vector search** is off until the embedding model is in the local cache. The pipeline never downloads it by itself. To add it, run this once (about 1.2 GB):

```powershell
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('Qwen/Qwen3-Embedding-0.6B')"
```

The catalogue's vectors are then built on first use and cached in `data/Legal Library Index`. Rerun `evaluate_search` to set the meaning channel's weight.

## How the three models measure up

Each trained model was scored on held-out cases in the role the pipeline gives it. None of the labels has had lawyer review, so these figures measure agreement with courts' citations and with the assistant-authored issue labels.

### Model 1 finds the issue once its output layers are refitted

The first training run masked every label nobody had assessed, and each record carries about one assessed negative per head. The model therefore learned to score almost every label near 1. `python -m tools.model1_calibration.recalibrate` keeps the encoders and cross-attention as trained, refits the four output layers with unassessed labels as down-weighted negatives, and picks a threshold per head on validation. Test split, 45 cases:

| | Top issue correct | Top two contain a correct issue | Issue labels returned per case (median) | Issue F1 |
|---|---:|---:|---:|---:|
| As trained, threshold 0.5 | 0.64 | 0.91 | 23 of 29 | 0.09 |
| Refitted, calibrated threshold | 0.91 | 0.98 | 1 | 0.91 |

Domains, remedies and missing facts improve the same way (top label correct 0.76 → 0.96, 0.77 → 0.94 and 0.71 → 0.93). The pipeline keeps every issue at or above the threshold, at most three. When none reaches it, the two most likely issues are kept and marked. The test split is small, and its issue labels come from the same authoring process as training.

The refit changes `model.safetensors` in the bundle and keeps the original layers beside it in `heads-as-trained.safetensors`, so the tool can be rerun. The notebook now trains this way from the start (run ID `second-run`): unassessed labels count as negatives at weight 0.1, and the run exports an `Inference` bundle with calibrated thresholds.

### Model 2 helps when combined with the search order

`python -m legal_ai.evaluate_rerank` gives Model 2 the search's top 50 for each held-out court-citation query and counts how many of the provisions the court cited reach the package of six. The figures are for the Release 3 model (`bert-release3`), with the Release 2 model it replaced in brackets.

| Order of the top 50 | Validation recall@6 | Any cited provision in the six | Test recall@6 | Any cited provision in the six |
|---|---:|---:|---:|---:|
| Search order | 0.267 | 0.503 | 0.241 | 0.457 |
| Model 2 alone | 0.230 (0.185) | 0.459 (0.377) | 0.223 (0.187) | 0.436 (0.314) |
| Combined (used) | 0.325 (0.308) | 0.585 (0.585) | 0.280 (0.262) | 0.514 (0.471) |

Release 3 added each query's six best uncited search results as wrong answers, so the model trained on the comparison it faces in the pipeline. It closed most of the distance to the search order but still does not beat it alone (validation −0.037, 95% interval −0.095 to 0.021; test −0.018, −0.076 to 0.041). The pipeline therefore still adds the two ranks: `1/(20 + search rank) + 0.5/(20 + Model 2 rank)`. Combined, the gain over the search order is now established on both splits: 0.058 on validation (0.028 to 0.090) and 0.039 on test (0.004 to 0.071). With the old model the test gain was not established. The improvement over the old model itself is small (0.017 and 0.018) and within noise on these 159 and 140 queries. A weight of 1.0 scores slightly higher on test (0.289) and lower on validation (0.312), so the weight stays at 0.5.

### Model 3 is advisory until it passes a check

On its own held-out packages (Release 1, built by removing provisions from what a court cited), Model 3 separates gaps weakly: authority-gap AUROC 0.68 on validation and 0.65 on test, fact-gap 0.62 and 0.67. The thresholds exported with it (0.08 and 0.03) flag almost everything: it let 8% of sufficient test packages through. `python -m legal_ai.evaluate_gate calibrate --write` replaces them with the pair that gives the best balance over the four decisions on validation (0.62 and 0.17). On test that raises decision accuracy from 0.30 to 0.51 and the share of sufficient packages let through to 45%, while 31% of packages with a gap also pass.

The packages the pipeline builds are different: six provisions from the search and Model 2, of which usually none or one was cited by the court. `python -m legal_ai.evaluate_gate deployed` scores the gate on those, and `check` asks whether its authority-gap score separates packages that hold every essential provision from packages that do not:

| Pipeline packages | Packages | Missing an essential provision | Authority-gap AUROC (95% interval) |
|---|---:|---:|---|
| Validation queries | 159 | 129 | 0.51 (0.40 to 0.63) |
| Test queries | 140 | 111 | 0.40 (0.29 to 0.52) |

That is no better than chance. `check --write` records the result in the bundle, and the pipeline relies on the gate only when the interval's lower end is at least 0.6. Until then the gate is **advisory**: its decision, probabilities, package and open questions are reported, every issue's status is *unchecked*, and no search-again or clarification loop runs on it. `Pipeline(..., follow_gate=True)` overrides this.

[Model 3 Release 2](data/model-3-training.md) fills each training package with the search's own uncited results. After retraining on it, run `deployed` and `check --write` again; the pipeline starts following the gate when the check passes.

```powershell
python -m legal_ai.evaluate_rerank --split validation --save rerank-validation.json
python -m legal_ai.evaluate_gate deployed --ranks rerank-validation.json --out deployed-validation.json
python -m legal_ai.evaluate_gate check deployed-validation.json --write
```

## Issues from Model 1

[`issue_catalogue.json`](../legal_ai/issue_catalogue.json) turns each of Model 1's 29 issue labels into a research question and a **hypothesis**, the claim Models 2 and 3 test. Hypotheses are worded like the ones those models were trained on, such as *"The accused should be released on bail."* Each entry also lists:
- `acts`: the library Acts to search when Model 3 asks for a narrower search but names Acts outside the library;
- `beyond_library`: enactments the issue usually turns on that the library does not hold. The report warns when one applies.

The catalogue is assistant-authored and not reviewed by a lawyer.

## Known limits

- **Model 1's encoders are from the first run.** Only its output layers were refitted. A full retrain with the notebook's new loss may do better, and its 29 issue labels cover only the kinds of case in its training data.
- **Model 2 alone still does not beat the search order.** Retraining on Release 3 narrowed the gap, and the combined order is reliably better than the search, but the model cannot yet be trusted with more weight.
- **Most packages are incomplete by the courts' standard.** For about four in five held-out queries, the six authorities miss a provision the court relied on, and for about half they hold none. The search's top 50 contains about two-thirds of the cited provisions, so better ordering can recover part of this.
- **Twelve Acts only.** Family, tenancy, service, arbitration and specific-relief matters turn on enactments the library does not hold, such as the Muslim Family Laws Ordinance, rent laws, the Specific Relief Act and the Arbitration Act. For these issues the report says so, and Model 3 will tend to report a missing authority. The cleaned law corpus (`data/Pakistani Laws`) contains many of these laws as page passages but not as provisions yet.
- **Statutes, not precedents.** Judgments are not searched yet, and neither is the legal-relationship graph in the diagram.
- **OCR noise.** Some catalogue provisions carry OCR errors that defeat keyword search. CrPC s.498 reads "admission to bah", and only four training cases cite it, so a pre-arrest bail query misses it.
- **Long facts.** Models 2 and 3 read at most 256 tokens of facts and issue together. Longer accounts are cut to the sentences most related to the issue, in their original order. The report counts the sentences left out and the JSON lists them. Model 1 reads long facts in consecutive windows and keeps each label's highest score.
- **No lawyer review** of any label, model or catalogue entry.

## Tests

```powershell
python -m pytest
```

The tests use tiny, randomly initialised models with the real tokenizer and library.
- **Parity.** The tests rebuild each notebook's own classes and inference functions from the `.ipynb` file. They check that `legal_ai`'s ports have the same weight layout and produce the same outputs. A change to a notebook's architecture therefore fails the tests until the port follows.
- **Retry loop.** A scripted gate drives each branch: narrower and broader search, clarification with and without an answer, and the cut-off.
