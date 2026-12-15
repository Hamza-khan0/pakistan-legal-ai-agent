# Milestone 1 · Evidence and verification integrity

The [original architecture](../Pakistan%20Legal%20AI%20System%20Diagram.html) defines the stages. The changes here concern the data passed between those stages. See [system execution](system.md) and [PH-RAG](pipeline.md) for the graph and model evaluations.

## Follow a claim through the system

1. **Intake** assigns each uploaded page a source name and page number. Give documents distinct names. The recorder's fact IDs must be unique and every timeline reference must resolve. The application checks the quotation against that specific page. A failed match stays visible for review. The original text of a follow-up fact is the source for its new page.
2. **Retrieval** records each research question, facts used and omitted, search rounds, Model 2 rankings and the final Model 3 assessment. A search with no matches produces an empty package and an explicit authority gap. An advisory gate leaves the issue unchecked.
3. **Evidence handoff** keeps source text, citation, document ID, URL, page and available character offset under `evidence.authorities`. The offset marks the source provision's start on its page. `truncated` compares the excerpt's word count with the extractor's recorded length. It flags possible omissions. The original source still needs review for extraction errors, exceptions and amendments.
4. **Issue-specific predictions** live under `evidence.issues[].assessment`. Its package retains supporting, adverse, neutral and excluded items, probabilities, stance, factual support, questions and actions. A candidate excluded everywhere is visible in the audit data and withheld from the agent source list. A source accepted for another issue becomes available there. The predictions for both issues remain distinct. A citation currently identifies an authority at case level. The verifier still has to assess whether it applies to the particular claim.
5. **Drafting** assigns P1, P2 and so on in document order on each revision. A paragraph ID belongs to a particular report revision. Use the report ID as well when recording feedback.
6. **Verification** checks source text, authority eligibility, fact references and argument verdicts. Facts and applications require factual references. Missing facts and failed quotations can be discussed in caveats. A missing verdict fails that paragraph and enters the existing retry path. Duplicate verdicts, unknown IDs, contradictory supported verdicts and malformed structured replies stop the step. The saved case can be retried. Every paragraph must have exactly one outcome before release.

The agent schemas are checked locally in [llm.py](../legal_ai/llm.py). [contracts.py](../legal_ai/contracts.py) validates shared records and converts them to plain data for graph checkpoints and reports. Older reports without per-issue predictions can still be rendered. Rerun a case to obtain new provenance fields. A successful quote match establishes that the words occur in the supplied text. It cannot establish legal applicability or current authority.

## Run the tests

Use Python 3.11 and install Tesseract with English language data for the OCR test. In a project virtual environment run the following from the repository root.

```powershell
python -m pip install -r legal_ai/requirements.txt
python -m pytest -q -rs
```

The local integration suite uses the BERT tokenizer, Model 1 label catalogue and Model 2 Release 2 statute catalogue. The active reranker uses the Release 3 weights. See [the pipeline guide](pipeline.md) for the local directory layout. Tests that require missing local assets can skip. Check the skip summary.

For a clean checkout use the same synthetic mode as [GitHub Actions](../.github/workflows/tests.yml).

```powershell
$env:LEGAL_AI_TEST_FIXTURES = "synthetic"
python -m pytest -q -rs
Remove-Item Env:LEGAL_AI_TEST_FIXTURES
```

This mode builds a small vocabulary, label set and fictional statute catalogue in temporary directories. Both modes run tiny CPU models and scripted agent replies through the graph. They test routing, recovery, provenance, model parity and release rules. Neither measures live legal quality. No credentials or private corpus files are required by CI.

## Validate a Model 3 export

```powershell
python -m legal_ai.check_export "models/model_3/Training Checkpoints/bert-release2/Inference"
```

The command checks required files, the weight checksum, architecture and label compatibility, tokenizer loading, thresholds and a CPU inference pass. Failure exits with a nonzero code. The check is read-only. An incomplete directory needs the matching weights from the same training run. Mixing releases invalidates the manifest.

At the December 15 audit, the Release 2 export lacked `model.safetensors`. The Release 1 bundle passed the CPU check and remains advisory. After recovering a complete export, repeat the [deployed-package evaluation](pipeline.md#model-3-is-advisory-until-it-passes-a-check) with the current reranker. Evaluation requires both complete and incomplete packages. Review the incomplete-package approval rate alongside the confidence interval before relying on corrective retrieval.
