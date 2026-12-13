# Pakistan Legal AI Agent status audit

13 December 2026

**The project is an integrated local research prototype.** The code connects intake, PH-RAG, specialist analysis, drafting, verification and lawyer review. All three models have local BERT inference bundles. The biggest gaps against the original plan are judgment retrieval, legal relationships and authority status, measured Model 2 improvement, a reliable Model 3 gate, and live lawyer-reviewed evaluation.

The original system diagram and the written Final System Architecture are the reference for this audit. **Built** means the stated feature exists with local evidence. **Partial** means the component runs with limited coverage, weak results or scripted testing. **Pending** means this audit found no working implementation of the planned capability.

[Original system diagram](../Pakistan%20Legal%20AI%20System%20Diagram.html)

## Architecture and current coverage

```mermaid
flowchart TD
    C["Cleaned laws and judgments · Built"]
    U["Case question or documents"]
    I["Intake and sourced case record · Partial"]
    M1["Model 1 · Issue discovery and hypotheses · Partial"]
    R["Hybrid search · Partial<br/>2,877 provisions across 12 Acts"]
    X["Judgment search, legal graph,<br/>adverse search and domain budgeting · Pending"]
    M2["Model 2 · Applicability reranking · Partial"]
    M3["Model 3 · Evidence sufficiency · Advisory"]
    Q["Search again or ask the client<br/>Built, inactive by default"]
    A["Five specialists, manager and drafter · Partial"]
    V["Citation and argument checks · Partial"]
    O["Markdown or JSON report and feedback capture · Built"]
    E["Live evaluation, lawyer review, application and deployment · Pending"]

    U --> I --> M1 --> R --> M2 --> M3 --> A --> V --> O
    C -->|12 Acts indexed| R
    C -.-> X
    X -.-> R
    M3 -.-> Q
    Q -.->|More facts or authorities| R
    V -->|Evidence gap| R
    V -->|Redraft| A
    O -.-> E

    classDef built fill:#def4e6,color:#163c28,stroke:#4b8060;
    classDef partial fill:#fff1cc,color:#593800,stroke:#987233;
    classDef pending fill:#fce5e4,color:#651f1b,stroke:#a05b55;
    class C,O built;
    class I,M1,R,M2,M3,Q,A,V partial;
    class X,E pending;
```

The original design has two correction loops. The Model 3 loop exists and is exercised by tests, but the current gate runs in advisory mode. The separate verification loop can send an evidence gap back to search or a failed paragraph back to the drafter. The manager can also request one targeted research round before drafting. [Evidence pipeline](pipeline.md) · [System flow](system.md)

## Comparison with the original roadmap

| Planned milestone | Status and evidence | Work left |
| --- | --- | --- |
| **1. Legal knowledge base** | **Built for the first offline corpus.** 61,941 statutory reference passages from 735 PDFs and 15,153 distinct judgment/order texts, including 8,436 attributed to the Sindh High Court. Source ledgers, deduplication, quality queues and reproducible builders exist. | Finish provision-level extraction beyond the pilot catalogue, preserve exceptions and provisos, improve OCR and judgment segmentation, and check dates, sources and court metadata. |
| **2. Baseline retrieval** | **Partial.** BM25, a citing-context channel and reciprocal-rank fusion operate over 2,877 provisions from 12 Acts. Dense search is implemented behind a locally cached embedding model. The reported comparison covers lexical and citing-context retrieval. | Index judgments and expand the statute catalogue for Sindh and federal matters. Run the dense and hybrid benchmark on the same benchmark queries. |
| **3. Legal knowledge graph** | **Pending.** The issue catalogue and judgment-to-statute citation mining supply ingredients for a graph. | Build and query source-backed links for interpretation, amendment, distinguishing and overruling, plus issues, remedies and exceptions. Verify later treatment and authority hierarchy. |
| **4. Model 1 — pragmatic legal inference** | **Partial.** Separate fact and context encoders, bidirectional cross-attention and four heads are implemented. A recalibrated BERT bundle is wired into the pipeline. The same notebook supports DistilBERT. The release has 1,394 train, 46 validation and 45 test records. | Run the corrected full training and the requested BERT vs. DistilBERT comparison on the same splits. Obtain independent lawyer labels and test cases in which changing the client's objective should change the issue predictions. |
| **5. Model 2 — applicability reranker** | **Partial.** Fact/issue and authority encoders, cross-attention, ranking, classification and evidence alignment are implemented. The integrated BERT run uses Release 2. Release 3 adds difficult search negatives. The pilot supplies the full multi-head and alignment labels. The larger mined set primarily supervises ranking with court citations. Both Release 3 notebook copies default to six epochs. | Set at least 10 epochs as previously requested, train Release 3, benchmark against the original search order, and add reviewed applicability, ingredient, exception, stance and span labels for statutes and judgments. |
| **6. Model 3 — retrieval quality control** | **Partial.** A BERT gate scores evidence coverage, distinguishes authority gaps from fact gaps, and packages supporting, adverse and neutral passages. Release 2 is prepared locally. The Release 1 bundle is advisory, with issues reported as unchecked. | Retrain on Release 2 and evaluate on packages actually produced by search and reranking. Demonstrate usable gap detection before enabling the gate's corrective actions by default. |
| **7. Complete PH-RAG integration** | **Partial.** All three inference modules run in the local pipeline. The issue catalogue converts Model 1 labels into questions, and the manager can add issues. | Add the original plan's dedicated adverse-authority search, statistical or learned cross-domain candidate allocation, graph traversal and broader query expansion. Test the full client-clarification round trip after enabling Model 3. |
| **8. Intake, specialist agents and drafting** | **Partial.** CLI and Python entry points, document parsing and OCR, page-linked case record, five specialists, manager synthesis and a drafter exist. The current checkout uses LangChain and LangGraph. | Run the case-to-report workflow with a real reasoning provider on de-identified cases. Evaluate long files, OCR, language handling, supporting and adverse precedent, and output quality across document types. |
| **9. Verification and review** | **Partial.** Deterministic checks match authority IDs, quoted passages and fact references. A separate verifier chain assesses arguments. Pass, qualify, retry and withhold paths exist. Markdown/JSON reporting and local CLI feedback capture are built. | Validate citations and entailment on lawyer-labelled claims. Check authoritative source, hierarchy, time in force and subsequent treatment. Turn reviewed feedback into evaluation or training data. |
| **10. Research evaluation** | **Partial.** Held-out Model 1, search, reranking and gate comparisons exist. Tests cover notebook/inference parity, the correction paths and scripted reasoning workflows. | Build a lawyer-reviewed Sindh and federal benchmark. Run the planned dense, hybrid, standard-reranker, GraphRAG and agentic baselines, and the pragmatics, graph, reranker and gate ablations. Measure implicit issue recall, cross-domain recall, citation accuracy, unsupported claims and latency. |
| **11. Application and deployment** | **Pending beyond the local CLI, documentation and prototype report.** | Build the FastAPI service, React/Next.js interface, case and feedback persistence, packaging and deployment. Provide a reproducible demonstration. |

[Corpus guides](data/pakistan-laws.md) · [Judgment sources](data/pakistan-judgments.md) · [Model 1](data/model-1-training.md) · [Model 2](data/model-2-training.md) · [Model 3](data/model-3-training.md) · [Pipeline evaluation](pipeline.md) · [System guide](system.md)

## What the model results say

- **Model 1 gives the prototype a usable starting point for issue discovery.** Recalibrating the BERT output heads raised the top-issue score from 64% to 91% on 45 held-out real-case-derived examples. That test shares the annotation process used for training. A confirmed second full BERT run and a trained DistilBERT comparison are still missing. [Recalibration report](../data/Model%201%20Training%20Data/Release%201/Head%20recalibration%20report.json)
- **Model 2 has yet to show a dependable gain over the search results.** For 140 held-out court-citation queries, the share of court-cited provisions recovered in the top six was 24.1% for search alone, 18.7% for Model 2 alone and 26.2% for the current combination. The confidence interval for the combination's gain includes zero. A court citation is a useful relevance signal. An uncited provision can still apply. [Reranking evaluation](pipeline.md#model-2-helps-only-when-combined-with-the-search-order)
- **Model 3 cannot yet decide when the pipeline has enough evidence.** On packages produced for the same 140 held-out queries, 111 packages lacked at least one provision marked essential under the court-citation benchmark. The gate's authority-gap AUROC was 0.40, with a 95% interval of 0.29–0.52. Its result is advisory and the follow-up loop stays off by default. [Gate evaluation](pipeline.md#model-3-is-advisory-until-it-passes-a-check)

## What can be run and reproduced

- **Local artifacts.** The three inference bundles' SHA-256 hashes match their manifests. The visible project Drive checkpoint directories show Model 1 BERT first-run, Model 2 BERT Releases 1 and 2, and Model 3 BERT Release 1. Model 2 Release 3 and Model 3 Release 2 dataset ZIPs exist locally. No matching newer training export was found in the local bundles or standard project checkpoint directories checked for this audit.
- **Audit reruns.** The current checkout passed all 46 tests. An offline CLI run loaded the actual trained weights and returned a six-authority package on a fictional Sindh cheque dispute. It picked a cheque-debt issue and surfaced the evidence as unchecked. It missed bail as a separate issue despite the example's explicit bail objective. Include this scenario in the evaluation.
- **Reasoning evaluation.** Scripted model responses exercise the graph, verification rules, retries and reporting. Live-provider analysis and lawyer review remain separate acceptance checks.
- **Delivery state.** The checkout is on `evidence-pipeline` at `0e857a0` with pre-existing uncommitted changes, including the LangChain/LangGraph integration. Verified GitHub `main` is at `9104e82`, seven commits behind that local branch. The current integrated pipeline is local.
- **Technology choices relative to the plan.** The prototype uses NumPy vector scoring and local files. The original proposed stack lists FAISS, a legal graph, PostgreSQL, FastAPI, React/Next.js and Docker. Those production integrations are still open.

## Recommended order to finish

1. **Unblock the next training runs.** Finish Model 2 Release 3, check it on the same search-pool benchmark, then train Model 3 Release 2 from the newer Model 2 checkpoint. Check the gate on actual pipeline packages. Run the Model 1 BERT/DistilBERT comparison on a common split.
2. **Close the largest coverage gap.** Put the cleaned Sindh and federal judgments and the most relevant missing Acts into the live index. Add citation and legal-status links, then test explicit adverse-authority search and cross-domain retrieval.
3. **Run a small live evaluation early.** Use a few known, de-identified Sindh and federal matters with a real provider. Have a lawyer check the retrieved authorities, facts, quotations and unsupported claims. Expand to the full benchmark and ablation plan after fixing the failures.
4. **Consolidate and deliver.** Review the local-only work before syncing GitHub, package a reproducible demo, then build the API, review interface and deployment once the evidence path is reliable.
