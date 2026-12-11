# The evidence pipeline (PH-RAG)

`legal_ai` runs the **Find evidence with PH-RAG** stage of the [system diagram](../Pakistan%20Legal%20AI%20System%20Diagram.html) on one case:

1. **Model 1 · What should we search for?** reads the facts with the client's objective, jurisdiction and procedural stage. It names the areas of law, the implicit issues, possible remedies and missing facts.
2. **Search the legal library.** Each issue becomes a query that searches the library by keywords, by citing context and, when available, by meaning.
3. **Model 2 · Which authorities fit?** ranks the candidates by applicability to the facts and the issue.
4. **Model 3 · Do we have enough?** checks whether the top six authorities cover the issue and packages them as supporting, adverse or neutral.

When the evidence falls short, the pipeline follows the diagram's branches:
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
| Model 1 | `models/model_1/Trained Checkpoints/bert/first-run/Inference` | Run `python -m legal_ai.models.model1` once. It exports the newest verified training checkpoint. |
| Model 2 | `models/model_2/Training Checkpoints/bert-release2/Inference` | **Required.** Copy the folder from **My Drive → Pakistan Legal AI → Model 2 → Training Checkpoints → bert-release2 → Inference**. |
| Model 3 | `models/model_3/Training Checkpoints/bert-release1/Inference` | Copy it from Drive once training finishes. Until then a stand-in packages Model 2's top six as **unchecked**. It never claims the evidence is sufficient. |
| Library | `data/Model 2 Training Data/Release 2` | The 2,877 statute provisions Models 2 and 3 were trained on. |
| Vectors | the local Hugging Face cache | Optional. See below. |

Each path can be overridden: `LEGAL_AI_MODEL1`, `LEGAL_AI_MODEL2`, `LEGAL_AI_MODEL3`, `LEGAL_AI_MODEL2_RELEASE`, `LEGAL_AI_INDEX`, and `LEGAL_AI_EMBEDDING` (set it to `none` to turn vectors off). Every bundle's weights are checked against the SHA-256 in its `model.json` before loading.

## The library search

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

## Issues from Model 1

[`issue_catalogue.json`](../legal_ai/issue_catalogue.json) turns each of Model 1's 29 issue labels into a research question and a **hypothesis**, the claim Models 2 and 3 test. Hypotheses are worded like the ones those models were trained on, such as *"The accused should be released on bail."* Each entry also lists:
- `acts`: the library Acts to search when Model 3 asks for a narrower search but names Acts outside the library;
- `beyond_library`: enactments the issue usually turns on that the library does not hold. The report warns when one applies.

The catalogue is assistant-authored and not reviewed by a lawyer.

## Known limits

- **Model 1 is uncalibrated.** On its validation split, a median of 23 of its 29 issue labels score at least 0.5 for a case. Training masked every label that was not explicitly assessed, and each record has about one assessed negative per head, so the model learned to rate unassessed labels near 1. Its ranking still carries signal: the top issue is correct 70% of the time and the top two contain a correct issue 83% of the time. The pipeline therefore takes the **top two issues** and the **top three missing facts**. Retraining Model 1 with more negatives, or calibrating it, would fix this at the source.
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
