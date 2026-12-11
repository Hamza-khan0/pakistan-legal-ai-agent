# Model 1 training data

The local release is in **data → Model 1 Training Data → Release 1**. The Colab notebook reads **My Drive → Pakistan Legal AI → Model 1 → Data → training.json** in train mode. BERT and DistilBERT use the same file. **Verification report.json** records the release checksum, actual split counts, label coverage and maximum sequence lengths.

## Reading a record

The fact encoder reads `facts`. The context encoder reads `context.objective`, `jurisdiction` and `procedural_stage`. Each of the four heads receives positive and explicitly assessed negative IDs. All other IDs are unassessed. The notebook trains them as negatives at a low weight (`UNASSESSED_WEIGHT = 0.1`); see [Unassessed labels](#unassessed-labels). Source, origin and annotation metadata stay outside the encoders. Jurisdiction can be null. A Supreme Court case can involve a provincial dispute.

**Organic** means that the factual passage or anonymized summary comes from an actual decision. This includes short summaries constructed from a reported amount or time interval. Judicial descriptions can contain allegations and reflect the parties' later litigation positions. These are not original client interviews. `objective_basis` distinguishes documented requests from unknown goals and invented scenarios. No record has been approved by a lawyer.

**Synthetic** includes hypothetical client objectives attached to a real narrative, changed factual circumstances written in plain English, paired civil and evidentiary scenarios, and fictional intakes grounded in statutory passages. For example, two tenants can each have a receipt. If the parties accept the signature and dispute the rental period, authenticity is a poor lead. If the landlord denies the signature and the tenant identifies a different signer, authority and authenticity warrant investigation. A positive label denotes an issue or remedy to research, not a finding or entitlement.

## Unassessed labels

A record names its positive labels and about one assessed negative per head. The first training run (`first-run`) masked every other label out of the loss. Nothing then told the model that an unlisted label was wrong, and it learned to score almost every label near 1: a median of 23 of the 29 issue labels reached 0.5 for a test case.

Two things fix this.

- **The trained model.** `python -m tools.model1_calibration.recalibrate` keeps the first run's encoders and cross-attention, refits the four output layers with unassessed labels as negatives at a low weight, and calibrates one threshold per head on validation. It tries the weights 0.02, 0.05, 0.1, 0.25 and 0.5 and keeps the one with the best validation ranking (0.1). On the test split the top issue is then correct for 91% of cases (64% before) and a median of one issue label is returned. The [pipeline guide](../pipeline.md#how-the-three-models-measure-up) has the full table. The report is saved as **Head recalibration report.json** in the release folder.
- **The notebook.** It now trains with the same loss from the start, under the run ID `second-run`, calibrates thresholds on validation after training, and writes an `Inference` bundle that `legal_ai` loads directly.

Treating an unassessed label as a negative is an assumption. Where a record's facts do raise an issue nobody listed, the model is taught to miss it. The low weight limits the damage, and assessed labels keep full weight.

## Collection, cleaning and splitting

- The first [court collection](pakistan-judgments.md) and [law collection](pakistan-laws.md) supply the source material. A fresh [Sindh High Court bulletin](https://caselaw.shc.gov.pk/caselaw/public/home) yielded 131 newly listed documents relative to that snapshot. Text was recoverable for 130. Five were selected for individually written summaries. The pinned supplement records original court links and downloaded file hashes.
- For research collections selected in the first release's licensing screen, the builder looks for factual, party-specific clauses in the opening narrative. For the official Sindh collection it uses individually written summaries and short factual abstractions. Rules exclude many judicial conclusions, editorial text and malformed excerpts. OCR artifacts, counsel's arguments and explicit issue terminology can still survive. A detected legal topic is a weak label for issue discovery.
- Source locators include judgment and family IDs, URLs where available, and source-text offsets for extracted spans. Statutory examples carry the passage ID and PDF page. Trace the older judgment IDs through the local accepted-source ledger.
- The builder selects at most one organic narrative per detected family and drops normalized duplicates and high-overlap four-word sequences. It inherits existing splits, keeps related synthetic scenarios with the originating training family, and reserves validation and test for real-case-derived examples. New individually summarized court decisions enter training. Deterministic shuffling mixes the two origins in training. The case grouping and similarity filter cannot establish independence of every connected dispute.
- Weak negatives include deliberately unrelated issue domains. Harder negatives in the authored pairs turn on one material factual change. Missing facts refer to evidence needed in the supplied vignette. Silence in a short extract does not establish that evidence was absent in the litigation.
- The two commonest synthetic forms reuse an underlying fact narrative with different goals. Their count measures training rows, not extra independent cases. Shared wording and document-request templates can make the task easier. Inspect performance separately on real cases and use a fresh lawyer-labelled set of goal-sensitive scenarios for a substantive comparison.

## Rebuild

Run from the repository root with the two cleaned source releases present. The collector caches downloaded documents and verifies pinned file hashes. The verification command uses the notebook's actual loader, forces CPU for schema validation and checks every input against both backbones' vocabulary and token limits.

```powershell
python -m tools.model1_data.collect
python -m tools.model1_data.build
python -m tools.model1_data.verify
```

The Git repository contains the generator, source manifest, topic rules and authored examples. The generated dataset and source snapshots are kept outside Git.
