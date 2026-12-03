# Model 1 — Pragmatic Legal Inference

## Decision

Build a supervised issue ranker on XLM-RoBERTa-base. Use one pretrained encoder shared across all candidate issues. Start with English intake, the language of the current teaching examples. The multilingual backbone preserves the option of Urdu intake. Urdu and mixed-language performance will need their own reviewed examples and evaluation. The checkpoint was pretrained across 100 languages and supports downstream sequence classification. [Pinned model card](https://huggingface.co/FacebookAI/xlm-roberta-base/blob/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089/README.md)

Training an encoder from random weights would spend our small supervised dataset teaching basic language representations. Pakistani judgments provide domain vocabulary, but reading a judgment alone gives no training signal about which questions a lawyer should have asked at intake. The project's custom work is the issue catalogue, fact-and-goal representation, supervision, ranking and evaluation.

## From intake to a research request

1. Accept the reported facts, the client's stated objective, jurisdiction and procedural stage. Preserve allegations, denials and uncertainty. Leave unavailable fields empty. Use only information available at the chosen decision point.
2. Maintain a versioned catalogue of research issues. Each entry needs a stable ID, a plain-language description, legal domains and a question a lawyer could investigate. For the pilot, score every entry so an initial keyword filter cannot silently remove an implicit issue.
3. Encode each intake and issue description as a text pair. The transformer's attention lets each issue word interact with the facts and objective. Use the pooled first-token representation, dropout and a linear layer to produce one relevance score per pair. Independent scores permit several relevant issues in one matter. Use explicit fact chunks with retained source offsets for long intakes, repeat the objective and context with each chunk, and evaluate case-level maximum scores for false positives.
4. Return ranked issue IDs, research questions, associated domains and catalogue version to the retrieval module. Treat scores as ranking scores until calibration has been evaluated. An empty or poorly supported result can be sent for review. Record novel issues outside the catalogue for its next version.

For example, a buyer reports that a neighbour challenges the sale and claims a shared water channel. One candidate asks whether the neighbour can assert pre-emption. A useful follow-up asks where the land is and whether the properties actually share irrigation. The output initiates research. Establishing the legal right requires authorities and verified facts downstream.

## How training will work

The current training file contains 79 fact narratives with research questions, 58 with domain targets and 13 with missing-information targets. It contains no remedy targets. There are six validation and eleven test examples. All are unreviewed. The 15,153 judgment texts are a reference library and possible source of further vignettes.

Map varied wording in the training questions to catalogue IDs. Have a reviewer mark each assessed intake–issue pair as relevant, irrelevant or uncertain, and distinguish issues stated in the intake from issues inferred by the reviewer. Keep unassessed pairs unknown. For difficult negatives, choose a plausible adjacent issue and have the reviewer confirm why it fails to follow from these facts. Record the rationale and supporting fact spans for inspection. Where objectives matter, include paired examples with the same facts and different stated goals.

First run a BM25 keyword baseline on issue descriptions. Then freeze the pretrained encoder and fit the scoring head on reviewed positive and negative pairs using binary cross-entropy. Exclude unknown and uncertain pairs from the loss. Once reviewed coverage grows, fine-tune the upper encoder layers at a lower learning rate than the head. Compare both versions on the same held-out families. Keep rule-generated labels identified separately and measure whether adding them helps. Choose the simpler model if fine-tuning adds no measured benefit.

## What ships first and what waits

The first learned output is issue relevance. Domain tags can come from the ranked catalogue entries. Missing-fact prompts can initially come from reviewer-written questions attached to those entries and should be shown as possible follow-ups. These are associated prompts, not predictions that a fact is actually missing. Learned missing-fact and remedy outputs need separate supervision. A remedy target should express an avenue worth researching, with jurisdiction and procedural stage where known.

The original architecture proposed two encoders with a bespoke bidirectional cross-attention block for facts and context. Keep that as a later controlled experiment. The single-encoder pair scorer already supports token interaction and requires fewer newly initialized components. Test the custom block only after collecting examples with real goals and context. Compare against the single encoder using identical data, catalogue and splits.

## Evidence required before calling the model useful

Keep entire dispute families together, including translations, paraphrases and different objectives derived from the same case. Design the catalogue using training material and legal expertise, then freeze it before testing. Reserve a fresh lawyer-reviewed evaluation set. Exclude those disputes from training, including any later legal-text pretraining. Avoid using judicial reasoning, orders and outcomes as intake features.

Measure how many lawyer-identified implicit issues appear among the first three suggestions, how many displayed suggestions the lawyer regards as relevant, and how often the correct issue is absent from the catalogue. Report denominators, explicit and implicit results, jurisdiction and domain coverage, and examples of consequential errors. Compare a facts-only input with a facts-plus-objective input. Use the current small splits for pipeline checks. Select the architecture for deployment only once improvement over the keyword baseline holds on unseen reviewed disputes.
