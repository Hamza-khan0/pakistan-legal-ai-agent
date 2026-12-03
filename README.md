# Pakistan Legal AI Agent

A research project for an AI assistant that helps lawyers investigate Pakistani legal questions, find supporting and adverse authorities, and prepare source-backed analyses for review.

## Project status

Architecture defined. The first data preparation milestone builds a source-linked Pakistani legal corpus from the supplied federal and provincial/territorial law archives. Model implementation and evaluation are planned.

Open [the interactive system diagram](Pakistan%20Legal%20AI%20System%20Diagram.html) from a local checkout in your browser. It follows a fictional property dispute through case intake, evidence retrieval, legal analysis, verification, and lawyer review.

The [data folder guide](data/Start%20Here.md) explains where to find the cleaned laws and training files. The [legal corpus guide](docs/data/pakistan-laws.md) documents the preparation commands, data format, and annotation requirements for Model 1.

## Planned development

The [Model 1 design](docs/models/model-1-legal-issue-discovery.md) specifies the pretrained backbone, issue-ranking task, training labels and evaluation plan.

The [judgment corpus guide](docs/data/pakistan-judgments.md) covers the case library, sources, reproducible collection pipeline and first supervised issue-discovery examples.

1. Build a small, source-traceable corpus of Pakistani statutes and judgments.
2. Benchmark keyword and semantic search against lawyer-reviewed research questions.
3. Develop Pragmatics-Aware Hybrid Retrieval-Augmented Generation (PH-RAG) to surface implicit legal issues, rank authorities by applicability, and check evidence coverage.
4. Add specialist reasoning and drafting agents with citation and argument verification.
5. Compare the system against retrieval baselines and measure issue discovery, citation accuracy, and unsupported claims.
