# Pakistan Legal AI Agent

A research project for an AI assistant that helps lawyers investigate Pakistani legal questions, find supporting and adverse authorities, and prepare source-backed analyses for review.

## Project status

For one invited reviewer on another laptop, follow the [private lawyer trial guide](docs/pilot.md). The Windows host approves each browser locally. Only the invited email address can open the link, and everything the reviewer saves is encrypted on the host.

Open the [Daftar application guide](docs/workspace.md) for the local FastAPI and React workspace, account setup, case management and browser tests.

The [Milestone 3 PH-RAG guide](docs/hybrid.md) covers the five retrieval channels, local vector setup, candidate fusion, full-source inspection and held-out measurements.

The [Milestone 2 legal library guide](docs/knowledge.md) shows how to build and inspect the independent judgment and statute index, follow citations to their sources and compare available editions.

See the [Milestone 1 engineering guide](docs/stabilization.md) for the evidence and verification contracts, Model 3 export checks, and test commands for a clean checkout.

Architecture defined. The first data preparation milestone builds a source-linked Pakistani legal corpus from the supplied federal and provincial/territorial law archives. Models 1, 2 and 3 each have a training notebook, a training release and a first trained run.

The [evidence pipeline](docs/pipeline.md) (`python -m legal_ai`) connects the first three models. Model 1 finds a case's issues, the legal library is searched for each one, Model 2 ranks the authorities, and Model 3 decides whether they are enough. It searches again or asks for missing facts when they are not. The guide also reports [how each trained model measures up](docs/pipeline.md#how-the-three-models-measure-up) on held-out cases: Model 1 is usable after its output layers were refitted, Model 2 helps only in combination with the search order, and Model 3 is advisory until it is retrained and passes a check on real packages.

The [rest of the system](docs/system.md) (`python -m legal_ai.system`) is built around that pipeline: it reads a case's documents into a case record, runs five specialist agents, a manager and a drafting agent on the evidence, checks every citation and argument in the draft, and produces a report for lawyer review with a way to record the lawyer's corrections. The agents are LangChain chains orchestrated by a LangGraph graph, and `.env` names the model each one uses. The [live reasoning evaluation](docs/reasoning.md) used synthetic facts and fixed evidence. Independent lawyer review remains pending.

Open [the architecture and status page](docs/architecture.html) from a local checkout for one view of every module: what it does, how, what is built and what remains.

Open [the interactive system diagram](Pakistan%20Legal%20AI%20System%20Diagram.html) from a local checkout in your browser. It follows a fictional property dispute through case intake, evidence retrieval, legal analysis, verification, and lawyer review.

The [data folder guide](data/Start%20Here.md) explains where to find the cleaned laws and training files. The [legal corpus guide](docs/data/pakistan-laws.md) documents the preparation commands, data format, and annotation requirements for Model 1.

## Planned development

The [Model 1 design](docs/models/model-1-legal-issue-discovery.md) links to the Colab notebook and describes the dual encoders, pragmatic cross-attention, four prediction heads and training data contract.

The [judgment corpus guide](docs/data/pakistan-judgments.md) covers the case library, sources, reproducible collection pipeline and first supervised issue-discovery examples.

1. Build a small, source-traceable corpus of Pakistani statutes and judgments.
2. Benchmark keyword and semantic search against lawyer-reviewed research questions.
3. Develop Pragmatics-Aware Hybrid Retrieval-Augmented Generation (PH-RAG) to surface implicit legal issues, rank authorities by applicability, and check evidence coverage.
4. Add specialist reasoning and drafting agents with citation and argument verification.
5. Compare the system against retrieval baselines and measure issue discovery, citation accuracy, and unsupported claims.
