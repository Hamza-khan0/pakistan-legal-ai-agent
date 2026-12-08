# Model 2 applicability data

The [original architecture](../../Pakistan%20Legal%20AI%20System%20Diagram.html) gives Model 2 the facts, a legal hypothesis and a candidate authority. It learns factual applicability, legal ingredient matching, exceptions or conflicts, supporting or adverse stance, and relative applicability. This pilot includes an evidence link from a fact phrase to a source excerpt.

## Train the reranker in Colab

The [Model 2 notebook](../../models/model_2/Model%202%20-%20Legal%20Applicability%20Reranker.ipynb) uses two independently initialized pretrained BERT encoders, two bidirectional cross-attention blocks, four classifier heads, a ranking score and token-level evidence alignment. The default freezes BERT below its top two layers and fine-tunes those layers and the custom heads. It runs for 10 epochs and 380 training steps with the current release. Select a T4 runtime and run all cells.

The notebook reads **My Drive → Pakistan Legal AI → Model 2 → Data → model2-release-1.zip**. If the ZIP was added after Colab reported it missing, rerun the dataset-loading cell. The local notebook under **Model 2 Training Data → Colab** includes the ZIP and verifies and saves it at that Drive path from the same cell if the file is missing. The ZIP contains the tables and verification manifests.

Epoch and step bars show progress, training loss and learning rate. Validation nDCG@3 selects the inference export and the notebook records pair accuracy, evidence hits and each head's accuracy with the corresponding counts. The run saves checksummed weights, optimizer, scheduler, FP16 scaler, random number state and step position every 20 steps and at epoch end. Resume with the same run ID, dataset and settings. The default run folder contains **Inference**, **validation-history.json**, **test-metrics.json** and the resumable checkpoint generations.

The local CPU smoke run uses reduced BERT encoders and a subset of the actual release. It exercises 10 short epochs, fallback after a simulated damaged checkpoint, deterministic resume, SafeTensors export and reranking. Full-size T4 training and the resulting model's held-out performance are separate from this smoke run.

## What the existing corpus supplies

The project has 15,153 distinct judgment and order texts and 61,941 statutory reference passages. Those releases supply candidate authorities and source locations. The Model 1 release teaches issue discovery from an intake. Its labels do not say which retrieved authority should outrank another or whether an authority supports or cuts against a specific hypothesis.

The pilot uses provisions from the Criminal Procedure Code, Qanun-e-Shahadat Order, Negotiable Instruments Act and Code of Civil Procedure in the local release. It uses five cited [Sindh High Court decisions](https://caselaw.shc.gov.pk/caselaw/public/home) as candidate authorities and four separate decisions as intake sources. The builder also uses a fresh [official FBR compilation of the Income Tax Ordinance](https://download1.fbr.gov.pk/Docs/2026724177725705IncomeTaxOrdinanace2001.pdf), amended through 30 June 2026 as dated by the [FBR edition index](https://www.fbr.gov.pk/categ/income-tax-ordinance/326). It pins the downloaded PDF hash. The statutory version at the relevant time and the current status of each authority require the diagram's separate validity checks.

## Files in Release 1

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

## How to use the labels

The `load_dataset` function in `tools/model2_data/dataset.py` joins candidate rows to their input tables. It returns one candidate list and one list of preferred and lower-grade candidate indices per split. Pass facts and hypothesis to the facts encoder and the excerpt to the authority encoder. Keep rationales, labels and source metadata out of encoder inputs. Offsets are zero-based and end-exclusive. Release alignments identify a fact phrase and a clause span within the authority input.

Grade 2 is directly applicable to the research question, including authority that challenges the hypothesis. Grade 1 provides background. Grade 0 is distinguishable for that hypothesis. Candidate-specific reasons explain the distinctions. The loader maps a JSON null to the `-100` loss mask. An explicit `unknown` remains a supervised label whenever the recorded facts are insufficient. An empty alignment array has no evidence supervision.

The builder keeps source passages and detected judgment families within one split. Separate provisions of the same statute can appear in different splits. The comparison count measures ordered preferences and can include several comparisons from one intake. It does not measure independent cases. Examples contain deliberately selected related negatives. Measuring retrieval performance requires candidates emitted by the actual hybrid retriever and independently reviewed annotations.

## Rebuild

Run `python -m tools.model2_data.build` from the repository root. This uses the two cleaned source releases, Requests and PyMuPDF. The default output is **data → Model 2 Training Data → Release 1**. The generator checks anchors, candidate uniqueness, split isolation and round-trip JSONL reads.

Run `python -m tools.model2_data.dataset --tokenizer <local-fast-tokenizer-directory>` to check hashes, joins, split boundaries, label IDs, character and token spans, and a CPU backward pass through the four masked classification losses and pairwise ranking loss. The command without `--tokenizer` runs structural checks and writes label coverage.

The original run can be regenerated with `python -m tools.model2_data.build --pilot`. Run `python -m tools.model2_data.mine` after that build to regenerate the historical review queue. A citation qualifies a judgment for review. Reranker relevance, reasoning and stance require separate annotation.
