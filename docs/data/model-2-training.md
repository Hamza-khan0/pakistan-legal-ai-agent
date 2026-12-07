# Model 2 applicability data

The [original architecture](../../Pakistan%20Legal%20AI%20System%20Diagram.html) gives Model 2 the facts, a legal hypothesis and a candidate authority. It learns factual applicability, legal ingredient matching, exceptions or conflicts, supporting or adverse stance, and relative applicability. This pilot includes an evidence link from a fact phrase to a source excerpt.

## What the existing corpus supplies

The project has 15,153 distinct judgment and order texts and 61,941 statutory reference passages. Those releases supply candidate authorities and source locations. The Model 1 release teaches issue discovery from an intake. Its labels do not say which retrieved authority should outrank another or whether an authority supports or cuts against a specific hypothesis.

The pilot uses provisions from the Criminal Procedure Code, Qanun-e-Shahadat Order, Negotiable Instruments Act and Code of Civil Procedure in the local release. It uses five cited [Sindh High Court decisions](https://caselaw.shc.gov.pk/caselaw/public/home) as candidate authorities and four separate decisions as intake sources. The builder also uses a fresh [official FBR compilation of the Income Tax Ordinance](https://download1.fbr.gov.pk/Docs/2026724177725705IncomeTaxOrdinanace2001.pdf), amended through 30 June 2026 as dated by the [FBR edition index](https://www.fbr.gov.pk/categ/income-tax-ordinance/326). It pins the downloaded PDF hash. The statutory version at the relevant time and the current status of each authority require the diagram's separate validity checks.

## Files in Pilot 1

| File | Contents |
|---|---|
| `queries.jsonl` | Facts, hypothesis, split and optional case provenance. |
| `authorities.jsonl` | Candidate excerpt, source URL, source group, PDF page or judgment ID, and source offsets. |
| `candidate-pairs.jsonl` | Joins an intake to an authority and records the four supervised targets, relevance grade, judgment rationale and optional alignment. |
| `ranking-comparisons.jsonl` | For one query, a preferred pair and a lower-grade pair. Equal grades remain unordered. |
| `additional-annotation-queue.jsonl` | Fifty citation-linked Sindh cases from the original training partition awaiting annotation. Forty-five concern further inquiry in bail proceedings. |
| `verification-report.json` | Split counts, authority types, annotation queue coverage and SHA-256 file digests. |

Train has 22 intakes and 88 candidate pairs. Validation has six intakes and 21 pairs. Test has seven intakes and 22 pairs. All annotations were authored by the assistant and await lawyer review. Thirty-one intakes are hypothetical and four are adapted from published decisions. The data supports testing the batch format, heads, masks and ranking loss. The held-out sample is too small to estimate deployment performance.

## How to use the labels

Join the candidate rows to the two input tables by ID. Pass only facts and hypothesis to the facts encoder and only the excerpt to the authority encoder. Keep rationales, labels and source metadata out of the encoder inputs. Offsets are zero-based and end-exclusive. Evidence supervision links a fact phrase to the selected authority excerpt. It does not annotate token-to-token proof or establish that the fact is true.

Grade 2 is directly applicable to the research question, including authority that challenges the hypothesis. Grade 1 provides background. Grade 0 is distinguishable for that hypothesis. Candidate-specific reasons explain the distinctions. A JSON null means the head was unassessed. An explicit `unknown` label means the facts are insufficient for a determination. An empty alignment array has no evidence supervision.

The builder keeps source passages and detected judgment families within one split. Separate provisions of the same statute can appear in different splits. The comparison count measures ordered preferences and can include several comparisons from one intake. It does not measure independent cases. Examples contain deliberately selected related negatives. Measuring retrieval performance requires candidates emitted by the actual hybrid retriever and independently reviewed annotations.

## Rebuild

Run `python -m tools.model2_data.build` from the repository root. This uses the two cleaned source releases, Requests and PyMuPDF. The default output is **data → Model 2 Training Data → Pilot 1**. The generator checks anchors, candidate uniqueness, split isolation and round-trip JSONL reads.

Run `python -m tools.model2_data.mine` after the default build to regenerate the annotation queue. It checks for a provision number, instrument name, topic cue and preceding narrative in each eligible judgment. A citation qualifies the case for review. Relevance, whether the court applied the provision and stance still need assessment.
