# Model 2 applicability data

The [original architecture](../../Pakistan%20Legal%20AI%20System%20Diagram.html) gives Model 2 the facts, a legal hypothesis and a candidate authority. It learns factual applicability, legal ingredient matching, exceptions or conflicts, supporting or adverse stance, and relative applicability.

**Release 3** is the current training release. It is Release 2 with six more wrong candidates per court-citation query: the best uncited results of the library search the pipeline runs. [Release 3](#release-3-the-searchs-own-wrong-answers) explains why. Release 2 added 1,554 queries mined from decided cases to the 58-query Release 1 pilot, which is carried forward unchanged and described [at the end of this guide](#release-1-pilot).

## Release 3: the search's own wrong answers

The model trained on Release 2 was tested in the role the pipeline gives it: reordering the search's top 50 provisions for a held-out query. It put fewer court-cited provisions in the top six than the search order did (test recall@6 0.187 against 0.241). The [pipeline guide](../pipeline.md#how-the-three-models-measure-up) has the figures. Release 2's wrong candidates are three keyword matches and three popular provisions. The search's own near-misses are provisions that cases like this one do cite, which is a harder comparison and one Release 2 never shows.

Release 3 adds, for each court-citation query, the six highest-ranked provisions of the deployed search that the court did not cite (reason *"not cited; retrieved by the library search"*). Neighbouring sections of a cited provision and provisions usually cited with it are excluded, as for the other negatives.

- **No leakage through the search.** The search's citing-context channel indexes each provision with the facts of training cases that cited it. A training query would find its own facts there and its cited provisions would rank unrealistically high. Training queries are therefore split into five folds, and each fold is searched with an index built without that fold's cases. Validation and test queries use the index built from all training cases, as in deployment.
- **Everything else is Release 2.** Queries, positives, the six original negatives, the pilot, splits and the catalogue are unchanged. Rebuilding Release 2 with the same builder reproduces its files exactly.

| Split | Court-citation queries | Pilot queries | Candidate pairs | Search negatives added | Ranking comparisons |
|---|---:|---:|---:|---:|---:|
| Train | 1,255 | 38 | 18,703 | 7,530 | 45,042 |
| Validation | 159 | 9 | 2,377 | 954 | 5,795 |
| Test | 140 | 11 | 2,081 | 840 | 4,953 |

Each court-citation list now has 13–16 candidates. On these lists the citing-context ranker falls from nDCG@3 0.614 to 0.226 on test and citation popularity from 0.541 to 0.364, because their favourite provisions are now among the wrong answers. A trained model has to beat 0.364 on the fixed lists, and in the pipeline it has to beat the search order.

**Train on it.** Use **Model 2 Training Data → Colab → Model 2 - Legal Applicability Reranker (Release 3).ipynb**, which embeds the ZIP, on a T4 runtime. The run ID is `bert-release3` and the other defaults are unchanged; an epoch is still 1,293 steps, each with a longer candidate list. Copy the run's `Inference` folder to `models/model_2/Training Checkpoints/bert-release3/Inference`, set `LEGAL_AI_MODEL2` to it and run `python -m legal_ai.evaluate_rerank --split validation`.

**Rebuild it.** `python -m tools.model2_mined.build --release 3` writes **Release 3** and `model2-release-3.zip`. `python -m tools.model2_mined.colab` regenerates the portable notebook.

**A stopgap without a GPU.** `python -m tools.model2_calibration.refit` keeps the Release 2 model's encoders and cross-attention and refits only its final scoring layer on Release 3. It changes the bundle only if the refit does better on validation in the pipeline's own ranking test.

## Release 2 at a glance

The figures in this and the following sections describe Release 2. Release 3 changes only the candidate lists.

| Split | Court-citation queries | Pilot queries | Candidate pairs | Ranking comparisons |
|---|---:|---:|---:|---:|
| Train | 1,255 | 38 | 11,319 | 23,352 |
| Validation | 159 | 9 | 1,454 | 3,013 |
| Test | 140 | 11 | 1,274 | 2,576 |

The mined queries come from 1,093 Supreme Court and 461 Lahore High Court judgments. Training pairs include 1,740 grade-2 provisions, 1,903 grade-1 provisions and 7,530 grade-0 provisions. Release 1 trained on 38 queries, so it was too small to learn ranking: its trained model ranked below random order on the test set.

## How the court-citation labels are made

A deciding court's citations show which provisions the court relied on for the facts before it. The builder in `tools/model2_mined` turns that into ranking supervision.

1. **Statute catalogue.** Twelve Acts are split into provisions using the cleaned law release: the Constitution, PPC, CrPC, CPC, Qanun-e-Shahadat Order, Income Tax Ordinance 2001, Customs Act, Sales Tax Act, Federal Excise Act, Land Acquisition Act, Negotiable Instruments Act and Transfer of Property Act. This gives 2,877 provisions. Each provision keeps its source document, PDF page and character offset. Its text is trimmed to fit the 384-token authority encoder. Of 41,646 citations to these Acts in the judgment corpus, 40,658 resolve to a catalogued provision.
2. **Query.** The facts are the opening narrative of the judgment, up to 110 words. The builder skips court captions, counsel appearances and the author line. It stops at the first argument, reasoning or outcome sentence. Every statutory citation in the facts is replaced with `[provision]`. The hypothesis is the court's own framed question where one exists (79 queries). Otherwise it is a fixed sentence for the type of proceeding, such as *"The accused should be released on bail."* Queries fit the 256-token fact encoder.
3. **Positives.** Grade 2 means the court quoted the provision (at least two distinct 8-word overlaps with its text), or cited a provision that is not routine at least twice. Grade 1 covers the other cited provisions. A routine provision is one cited in more than 4% of judgments, such as Article 199, Article 185, section 302 PPC or section 497 CrPC. A query is dropped when its only positives are routine provisions at grade 1. Each query keeps at most four positives.
4. **Negatives.** Each query has six provisions the court did not cite. Three are BM25 hard negatives that share vocabulary with the facts. Three are drawn in proportion to how often courts cite them: two from the positives' own Acts and one from any Act. Neighbouring sections of a positive are excluded, and so are provisions courts usually cite together with it (co-cited in at least 15% of training judgments). Popularity-weighted negatives stop a model from scoring well just by preferring commonly cited provisions.
5. **Splits.** Each judgment family appears in only one split, and near-duplicate fact passages are removed. The statute catalogue is shared by all splits (its `split` is null), because the deployed reranker scores the same provisions for every case.

Only collections with a stated dataset or repository licence supply query text, as for Model 1. Passing `--all-sources` also uses the Sindh High Court and other research collections. That roughly triples the mined queries, mostly with Sindh High Court cases.

## What the labels do and do not teach

- **Ranking only for mined pairs.** The four classification heads and evidence alignment are `null` (unassessed) for court-citation pairs and are masked out of the loss. Those heads still learn only from the pilot.
- **Citation is not the same as applicability.** A court may cite a provision to reject it, and a relevant provision may go uncited. A grade-0 label means "the court did not cite it", not "inapplicable". Some negatives will be relevant.
- **The labels reflect courts, not a lawyer's review.** No court-citation label has been reviewed by a lawyer, and neither has the pilot.
- **Shared provisions across splits.** 368 of 401 test positives are also positives for some training query. This matches deployment, where the same provisions recur. Scores therefore measure matching familiar provisions to new facts, not discovering provisions never seen in training.
- **Coverage.** Only the twelve Acts above are catalogued. Citations to other statutes, rules and case law are not used. The Act versions are the editions in the law release, not the version in force when each case was decided.

## Baselines to beat

`baselines.json` in the release records these scores for the court-citation test queries. On the fixed candidate lists, a method ranks the 7–10 released candidates for each query. On the whole catalogue, it ranks all 2,877 provisions.

| Method | nDCG@3 (fixed lists) | Pair accuracy | Recall@10 (catalogue) | Recall@30 | MRR |
|---|---:|---:|---:|---:|---:|
| Random order | 0.332 | 0.499 | – | – | – |
| Training citation popularity | 0.541 | 0.687 | – | – | – |
| BM25 on provision text | 0.038 | 0.330 | 0.068 | 0.134 | 0.095 |
| BM25 on provision text plus citing training facts | 0.614 | 0.718 | 0.343 | 0.571 | 0.308 |

BM25 scores very low on the fixed lists because three of the six negatives in each list were chosen by BM25. On the whole catalogue, plain keyword search finds a cited provision in its top 10 only 7% of the time. The citing-context ranker adds, to each provision, the facts of the training cases that cited it. It is the simplest method that learns from the training split. A trained Model 2 is useful only if it clearly beats this ranker, especially on whole-catalogue recall.

## Train the reranker in Colab

Use **Model 2 Training Data → Colab → Model 2 - Legal Applicability Reranker (Release 2).ipynb**, which embeds the release ZIP. Select a T4 runtime and run all cells. On first run, the notebook saves the verified ZIP to **My Drive → Pakistan Legal AI → Model 2 → Data → model2-release-2.zip** if it is missing. The [repository notebook](../../models/model_2/Model%202%20-%20Legal%20Applicability%20Reranker.ipynb) is the same code without the embedded data.

The architecture is unchanged from Release 1: two pretrained BERT encoders, two bidirectional cross-attention blocks, four classifier heads, a ranking score and token-level evidence alignment. The Release 2 defaults are:

- six epochs of 1,293 steps each, one query per step;
- the top four layers of each encoder fine-tuned;
- facts and hypothesis allowed up to 256 tokens;
- checkpoints every 500 steps and at each epoch end;
- the run ID `bert-release2`.

Validation metrics are reported overall and separately for court-citation and pilot queries. Court-citation validation nDCG@3 selects the exported model, because the pilot's nine validation queries are too few to select on. After the held-out test report, the notebook ranks the whole statute catalogue for every court-citation test query and prints the result beside the baselines above. The whole-catalogue metrics go to **test-catalogue-metrics.json** in the run folder.

The local CPU smoke run uses reduced encoders and actual examples from both label sources. It exercises 10 short epochs, fallback after a simulated damaged checkpoint, deterministic resume, SafeTensors export, reranking and catalogue ranking. Full-size T4 training and the resulting model's held-out performance are separate from this smoke run.

## Files in Release 2

| File | Contents |
|---|---|
| `queries.jsonl` | Facts, hypothesis, split and `label_source`. Mined queries record the source judgment, court, citation, the character span of the facts and how the hypothesis was produced. |
| `authorities.jsonl` | 2,877 shared statute provisions and the 32 pilot authorities. Each provision has its Act, number, source document, PDF page and character offset. |
| `candidate-pairs.jsonl` | One query–authority pair with its grade, label source and reason (for example *"cited and quoted"* or *"not cited; BM25 hard negative"*). Head labels are null for mined pairs. |
| `ranking-comparisons.jsonl` | For one query, a preferred pair and a lower-grade pair. |
| `verification-report.json` | Schema version 2, SHA-256 file digests, split counts, label-source definitions and catalogue statistics. |
| `baselines.json` | The baseline scores above, for validation and test. |

## Rebuild Release 2

Run `python -m tools.model2_mined.build` from the repository root. It writes **data → Model 2 Training Data → Release 2** and `model2-release-2.zip` next to it. The build reads the cleaned judgment and law releases and Release 1, and uses the Model 1 tokenizer to check token limits. The same inputs reproduce identical files. Run `python -m tools.model2_mined.baselines` to recompute `baselines.json` alone. Run `python -m tools.model2_mined.colab` after a rebuild to regenerate the portable Colab notebook.

---

## Release 1 pilot

Release 1 is the 58-query pilot carried into Release 2 with the label source *"assistant-authored pilot"*. It is the only data with all four head labels and evidence alignment, which links a fact phrase to a source excerpt.

### What the existing corpus supplies

The project has 15,153 distinct judgment and order texts and 61,941 statutory reference passages. Those releases supply candidate authorities and source locations. The Model 1 release teaches issue discovery from an intake. Its labels do not say which retrieved authority should outrank another or whether an authority supports or cuts against a specific hypothesis.

The pilot uses provisions from the Criminal Procedure Code, Qanun-e-Shahadat Order, Negotiable Instruments Act and Code of Civil Procedure in the local release. It uses five cited [Sindh High Court decisions](https://caselaw.shc.gov.pk/caselaw/public/home) as candidate authorities and four separate decisions as intake sources. The builder also uses a fresh [official FBR compilation of the Income Tax Ordinance](https://download1.fbr.gov.pk/Docs/2026724177725705IncomeTaxOrdinanace2001.pdf), amended through 30 June 2026 as dated by the [FBR edition index](https://www.fbr.gov.pk/categ/income-tax-ordinance/326). It pins the downloaded PDF hash. The statutory version at the relevant time and the current status of each authority require the diagram's separate validity checks.

### Files in Release 1

| File | Contents |
|---|---|
| `queries.jsonl` | Facts, hypothesis, split and optional case provenance. |
| `authorities.jsonl` | Candidate excerpt, source URL, source group, PDF page or judgment ID, and source offsets. |
| `candidate-pairs.jsonl` | Joins an intake to an authority and records the four supervised targets, relevance grade, judgment rationale and optional alignment. |
| `ranking-comparisons.jsonl` | For one query, a preferred pair and a lower-grade pair. Equal grades remain unordered. |
| `verification-report.json` | Split counts, authority types, query provenance and SHA-256 file digests. |
| `training-readiness.json` | Label coverage by split and results from the CPU token and loss checks. |

| Split | Intakes | Candidate pairs | Ranking comparisons |
|---|---:|---:|---:|
| Train | 38 | 146 | 168 |
| Validation | 9 | 31 | 32 |
| Test | 11 | 33 | 29 |

Ten intakes are adapted from published decisions and 48 are hypothetical. Six were selected or cross-referenced through the original Sindh review queue and rewritten without party names or case outcomes. The release adds contrasts for statutory exceptions and restores missing statutory text on police statement use, bail presence and the attesting-witness proviso. All annotations were authored by the assistant and await lawyer review. The exception head has 15 assessed training pairs. Specific conflicts between authorities need their own annotated examples. The test set is too small to measure deployment performance.

### How to use the labels

The `load_dataset` function in `tools/model2_data/dataset.py` joins candidate rows to their input tables. It returns one candidate list and one list of preferred and lower-grade candidate indices per split. Pass facts and hypothesis to the facts encoder and the excerpt to the authority encoder. Keep rationales, labels and source metadata out of encoder inputs. Offsets are zero-based and end-exclusive. Release alignments identify a fact phrase and a clause span within the authority input.

Grade 2 is directly applicable to the research question, including authority that challenges the hypothesis. Grade 1 provides background. Grade 0 is distinguishable for that hypothesis. Candidate-specific reasons explain the distinctions. The loader maps a JSON null to the `-100` loss mask. An explicit `unknown` remains a supervised label whenever the recorded facts are insufficient. An empty alignment array has no evidence supervision.

The builder keeps source passages and detected judgment families within one split. Separate provisions of the same statute can appear in different splits. The comparison count measures ordered preferences and can include several comparisons from one intake. It does not measure independent cases. Examples contain deliberately selected related negatives. Measuring retrieval performance requires candidates emitted by the actual hybrid retriever and independently reviewed annotations.

### Rebuild Release 1

Run `python -m tools.model2_data.build` from the repository root. This uses the two cleaned source releases, Requests and PyMuPDF. The default output is **data → Model 2 Training Data → Release 1**. The generator checks anchors, candidate uniqueness, split isolation and round-trip JSONL reads.

Run `python -m tools.model2_data.dataset --tokenizer <local-fast-tokenizer-directory>` to check hashes, joins, split boundaries, label IDs, character and token spans, and a CPU backward pass through the four masked classification losses and pairwise ranking loss. The command without `--tokenizer` runs structural checks and writes label coverage.

The original run can be regenerated with `python -m tools.model2_data.build --pilot`. Run `python -m tools.model2_data.mine` after that build to regenerate the historical review queue. A citation qualifies a judgment for review. Reranker relevance, reasoning and stance require separate annotation.
