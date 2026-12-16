# Pakistan Legal AI Agent

**A research system in which nine language-model roles investigate a Pakistani legal question, argue both sides, and produce a draft whose citations are checked against the source text before a lawyer sees it.**

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)
![PyTorch](https://img.shields.io/badge/Models-PyTorch-EE4C2C)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![React 19](https://img.shields.io/badge/UI-React_19-61DAFB)
[![Tests](https://github.com/Hamza-khan0/pakistan-legal-ai-agent/actions/workflows/tests.yml/badge.svg)](.github/workflows/tests.yml)

> This is a research project. No lawyer has reviewed its output, and nothing it produces is legal advice.

**Contents:** [Why this exists](#why-this-exists) · [What it does](#what-it-does) · [Architecture](#architecture) · [How the agents communicate](#how-the-agents-communicate) · [Evidence retrieval](#evidence-retrieval) · [Tech stack](#tech-stack) · [Engineering decisions](#engineering-decisions-worth-noting) · [Measurements](#measurements) · [Project structure](#project-structure) · [Getting started](#getting-started) · [Testing](#testing) · [Status and limitations](#status-and-limitations)

## Why this exists

A legal answer is only useful if the reader can check it. A language model can produce a fluent memo that cites a case that does not exist, misquotes one that does, or leaves out the authority that hurts the client. This project treats those as engineering problems: facts are tied to pages, citations to stored text, adverse authority has its own place in the search, and a paragraph that fails its checks is withheld and listed.

## What it does

- **Reads case files.** PDF, DOCX, text and scanned images (English OCR through Tesseract) become a case record in which each fact is marked documented, alleged, disputed or missing, with its source page and quotation.
- **Finds issues and authority.** A trained issue model and a manager agent propose legal questions. A five-channel search over Pakistani statutes and judgments looks for authority on each one.
- **Argues both sides.** Five specialist agents work in parallel: research, analysis, strategy, opposing counsel and procedure.
- **Asks when facts are missing.** A run can pause, put questions to the lawyer, and resume from its saved state.
- **Checks its own draft.** Rule-based citation checks and a verifier agent mark each paragraph pass, qualify or fail.
- **Continues the conversation.** A later message can add a fact, ask a new question, request a redraft or record a correction.
- **Runs as a local workspace.** "Daftar" is a FastAPI and React app with user accounts, case files, editable reports, source viewing and feedback.

## Architecture

```mermaid
flowchart TD
    UI["React workspace<br/>web/src.jsx"] -->|"HTTP, polling"| API["FastAPI app<br/>legal_ai/app.py"]
    CLI["Command line<br/>legal_ai.system"] --> G
    API --> G["LangGraph case graph<br/>legal_ai/system.py"]
    API --> ADB[("app.sqlite<br/>users, sessions, cases")]
    G <-->|"checkpoint after each step"| CP[("runs.sqlite")]
    G --> AG["Agent roles<br/>agents.py, llm.py"]
    AG --> LLM["Configured LLM provider"]
    G --> P["Evidence pipeline<br/>pipeline.py"]
    P --> M1["Model 1<br/>issue discovery"]
    P --> H["Five-channel search<br/>knowledge/hybrid.py"]
    P --> M2["Model 2<br/>applicability reranker"]
    P --> M3["Model 3<br/>evidence sufficiency"]
    H --> K[("Read-only library<br/>statutes and judgments")]
    G --> V["Verification<br/>verify.py, validity.py"]
    V --> K
```

The language models plan, argue, draft and review. The locally trained models and the search supply the evidence, and the drafter may cite only authorities in that package.

## How the agents communicate

**The agents never message each other.** They communicate through one shared, typed state object, `CaseState`, in a [LangGraph](https://github.com/langchain-ai/langgraph) `StateGraph` defined in [`legal_ai/system.py`](legal_ai/system.py). Each node reads the parts of the state it needs and returns an update. LangGraph merges the update, saves a checkpoint and follows the next edge.

Three details make this work:

- **Parallel writes are merged by a reducer.** `work` is declared as `Annotated[dict, merge]`, so five specialists can finish in any order and each adds its report under its own role. The edge into `reconcile` waits for all five.
- **Every agent reply has a schema.** Each role is a LangChain chain that requests structured output and validates it against a JSON Schema ([`agents.py`](legal_ai/agents.py), [`llm.py`](legal_ai/llm.py)). Case records, evidence, drafts and verdicts also have strict Pydantic contracts in [`contracts.py`](legal_ai/contracts.py) that reject unknown fields.
- **Work is screened at the handoff.** `screen_findings` removes a specialist finding that misquotes an authority, cites an unknown fact or has no reference. A finding that depends on a missing fact is passed on as conditional. The manager sees what survives, and rejected items stay in the audit.

### Who hands what to whom

| Agent | Job | Receives | Produces | Hands off to |
|---|---|---|---|---|
| Record | Turn pages into facts with page references | Input pages, objective, jurisdiction | `record` (`CaseRecord`) | Evidence search |
| Manager, planning | Decide which questions need research | `record`, issues already found | More issues in `evidence` | Five specialists |
| Research | Establish what the authorities say | `record`, `evidence` | `work["research"]` | Manager |
| Analysis | Apply the law to the facts | `record`, `evidence` | `work["analysis"]` | Manager |
| Strategy | Set out the client's options | `record`, `evidence` | `work["strategy"]` | Manager |
| Opposing | Make the other side's best case | `record`, `evidence` | `work["opposing"]` | Manager |
| Procedure | Check forum, time limits and procedure | `record`, `evidence` | `work["procedure"]` | Manager |
| Manager, reconciling | Weigh the reports and record disagreement | Screened `work` | `reconciled` positions, research requests, client questions | Targeted research, the lawyer or Drafter |
| Drafter | Write numbered paragraphs with citations and fact IDs | `record`, `evidence`, `reconciled`, corrections | `drafted` (`Draft`) | Verifier |
| Verifier | Judge whether the sources support each paragraph | `drafted`, cited text, facts | `check` with an outcome per paragraph | Report, Drafter or evidence search |
| Manager, routing | Classify a follow-up message | Message, `record`, last memo | `route` | Record, specialists, Drafter or stop |

The manager is one model role used at three points. Each role can use a different model through an environment variable, so the verifier need not share the drafter's model.

### The graph

```mermaid
flowchart TD
    S(["Start"]) --> E{"New case or<br/>follow-up?"}
    E -->|"new"| RI["read_inputs"] --> CR["case_record"] --> FE["find_evidence"] --> PR["plan_research"]
    E -->|"follow-up"| FU["follow_up"]
    FU -->|"new fact"| CR
    FU -->|"new question"| SP
    FU -->|"redraft"| D
    FU -->|"feedback or other"| X(["Stop"])
    PR --> SP["Five specialists<br/>in parallel"]
    SP --> RC["reconcile"]
    RC -->|"evidence missing"| TR["targeted_research"]
    TR -->|"new authority found"| SP
    TR -->|"nothing new"| AC["ask_client"]
    RC --> AC
    AC -->|"answer adds facts"| CR
    AC --> D["draft"]
    D --> V["verify"]
    V -->|"evidence gap"| RE["return_to_evidence"] --> D
    V -->|"reasoning or drafting error"| D
    V -->|"passed or retries used"| R["report"] --> X
```

Run `python -m legal_ai.system --graph` to print the graph from the code. It needs no model or API key.

### One request, start to finish

```mermaid
sequenceDiagram
    actor L as Lawyer
    participant A as FastAPI
    participant G as Case graph
    participant P as Evidence pipeline
    participant S as Specialists
    participant M as Manager
    participant D as Drafter
    participant V as Verifier
    L->>A: POST /api/cases/{id}/messages
    A-->>L: 202 Accepted, the page starts polling
    A->>G: start(files, text, objective)
    G->>G: build the case record from pages
    G->>P: search authority for each issue
    P-->>G: supporting, adverse and neutral passages
    G->>M: plan further questions
    M->>P: search the planned questions
    par five roles at once
        G->>S: record and evidence
        S-->>G: findings with quotations
    end
    G->>M: screened findings
    M-->>G: positions, disagreements, open questions
    opt facts are missing
        G-->>L: run pauses with questions
        L->>G: answers become a new input page and the case record is rebuilt
    end
    G->>D: positions and evidence
    D-->>G: numbered paragraphs with citations
    G->>V: rule checks, then model review
    V-->>G: pass, qualify or fail per paragraph
    G-->>A: report event
    A-->>L: memo, with failed paragraphs listed separately
```

Every exchange between roles in this diagram passes through the graph state.

### When something goes wrong

| Situation | What happens |
|---|---|
| A model refuses, hits its length limit or returns invalid JSON | `LLMError` stops that step and a `failed` event names it. `retry` resumes from the last checkpoint. |
| Reconciliation finds missing evidence | One targeted research round, with at most three requests |
| A paragraph fails for lack of evidence | Up to two new searches, then a redraft |
| A paragraph fails on reasoning or wording | The drafter gets the reasons and tries again |
| A paragraph still fails after two retries | It is withheld from the memo and listed with the reasons |
| The server restarts during a run | The workspace marks the run failed so it can be retried |

**Human gates.** The graph uses LangGraph's `interrupt` to ask the lawyer for missing facts, at most once per run. In the workspace the lawyer can edit the report and leave feedback. Feedback is stored as `unreviewed` by [`review.py`](legal_ai/review.py) and is not used for training automatically.

## Evidence retrieval

[`pipeline.py`](legal_ai/pipeline.py) runs four steps for each issue. The project calls the design PH-RAG, Pragmatics-Aware Hybrid Retrieval-Augmented Generation.

1. **Model 1, issue discovery.** Two BERT encoders with cross-attention score 29 issue labels from the facts. Optional at run time.
2. **Hybrid search.** [`knowledge/hybrid.py`](legal_ai/knowledge/hybrid.py) combines five channels by weighted reciprocal-rank fusion and returns 50 candidates.
3. **Model 2, applicability reranking.** A trained cross-attention model reorders the candidates. Its rank is fused with the search rank instead of replacing it.
4. **Model 3, evidence sufficiency.** This checks whether the top six authorities are enough. Its result is advisory by default, for the reason given under [Measurements](#measurements).

| Channel | Weight | Finds |
|---|---:|---|
| Lexical | 1.00 | Exact terms, using SQLite FTS5 with BM25 ranking |
| Dense | 0.85 | Similar meaning, using static 256-dimension embeddings |
| Graph | 0.70 | Authorities up to two citation or amendment links away |
| Cross-domain | 0.35 | Relevant law filed under another subject |
| Adverse | 0.25 | Authority against the proposition |

Cross-domain and adverse results have protected slots, so fusion cannot crowd them out completely.

## Tech stack

| Layer | Technology | Used for |
|---|---|---|
| Orchestration | LangGraph, SQLite checkpointer | Shared state, parallel branches, pause and resume |
| Language models | LangChain chat models | Anthropic, OpenAI, Google, Groq or Mistral, chosen per role |
| Contracts | Pydantic, JSON Schema | Validating records, evidence, drafts and verdicts |
| Trained models | PyTorch, Transformers | Issue discovery, reranking and evidence sufficiency |
| Search | SQLite FTS5, static embeddings | Five-channel retrieval over a read-only library |
| Intake | Tesseract, PDF and DOCX readers | Text from case files and scans |
| API | FastAPI | Local workspace, accounts, files and reports |
| Frontend | React 19, Vite 8 | Case list, conversation, report editor and source viewer |
| Testing | pytest, Playwright, GitHub Actions | Python and browser tests |

## Engineering decisions worth noting

- **Shared state instead of agent chat.** Handoffs can be inspected, resumed and tested, and no agent depends on another's conversation history. The cost is that each new kind of handoff needs a state field and a schema.
- **Rules first, then a model.** [`verify.py`](legal_ai/verify.py) checks that the authority is in the package, the quotation is in its text and the fact IDs exist. Only a model can judge whether a true quotation supports a conclusion, so the verifier handles that part. [`validity.py`](legal_ai/validity.py) rereads the checksummed source and warns about dates, territory and amendments.
- **A weak model is kept advisory.** Model 3 did not separate complete from incomplete authority on real pipeline output, so its decision does not steer the run unless its bundle is marked reliable. The run does more work than a trusted gate would allow.
- **Rank fusion over replacement.** Model 2 alone ranked worse than the original search on the test set, while the two combined ranked better than either.
- **Bounded loops.** Research, client questions and verification all have fixed limits. A hard case may end with withheld paragraphs, but a run cannot loop indefinitely at the provider's price.

## Measurements

These are local runs recorded in the project's documentation. They have not been reviewed by a lawyer and do not measure legal correctness.

| What was measured | Result | Source |
|---|---|---|
| Library size | 735 law documents, 15,153 judgment texts | [`docs/knowledge.md`](docs/knowledge.md) |
| Search recall at 10, 140 held-out queries | Fusion 0.259, lexical alone 0.186 | [`docs/hybrid.md`](docs/hybrid.md) |
| Search recall at 50, same queries | Fusion 0.410, lexical alone **0.436** | [`docs/hybrid.md`](docs/hybrid.md) |
| Reranking recall at 6 | Search 0.241, Model 2 alone 0.223, combined 0.280 | [`docs/pipeline.md`](docs/pipeline.md) |
| Model 3 authority-gap AUROC, its own held-out test packages | 0.65, where chance is 0.50 | [`docs/pipeline.md`](docs/pipeline.md) |
| Model 3 authority-gap AUROC, packages built by the pipeline | 0.40 | [`docs/pipeline.md`](docs/pipeline.md) |

AUROC (area under the ROC curve) measures how well a score separates two groups. Fusion helps near the top of the list and slightly hurts deeper down. The adverse channel contributed almost nothing on this benchmark.

## Project structure

```text
legal_ai/
  system.py          case graph, shared state, start/answer/message/retry
  agents.py          agent prompts, schemas and screening
  llm.py             per-role model selection and structured output
  contracts.py       Pydantic contracts between stages
  intake.py          case files to pages to case record
  pipeline.py        issue, search, rerank and sufficiency steps
  verify.py          citation checks and the verification gate
  validity.py        source, date and territory warnings
  review.py          report rendering and lawyer feedback
  app.py             FastAPI workspace
  knowledge/         library build, store and five-channel search
  models/            inference code for Models 1, 2 and 3
models/              training notebooks
tools/               dataset and corpus builders
web/                 React workspace and browser tests
tests/               Python tests
docs/                design notes, data cards and measurements
```

Further reading: [system](docs/system.md), [pipeline](docs/pipeline.md), [hybrid search](docs/hybrid.md), [reasoning and verification](docs/reasoning.md), [workspace](docs/workspace.md).

## Getting started

**What a fresh clone can do.** The trained checkpoints, legal corpus and search index are not in Git. You can run the tests and inspect the graph straight away. Running a real case also needs a Model 2 bundle, a built library and an API key. See [`data/Start Here.md`](data/Start%20Here.md) for the expected layout.

**Prerequisites:** Python 3.11, Node.js 24, and [Tesseract](https://github.com/tesseract-ocr/tesseract) for scanned files.

```bash
git clone https://github.com/Hamza-khan0/pakistan-legal-ai-agent.git
cd pakistan-legal-ai-agent
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r legal_ai/requirements.txt
npm ci --prefix web
npm run build --prefix web
cp .env.example .env             # Windows PowerShell: Copy-Item .env.example .env
```

| Variable | Purpose | Required |
|---|---|---|
| `LEGAL_AI_LLM` | Default model, written as `provider:model` | Yes |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `GROQ_API_KEY` or `MISTRAL_API_KEY` | Key for the chosen provider | The one you use |
| `LEGAL_AI_LLM_<ROLE>` | Override one role, for example `LEGAL_AI_LLM_VERIFIER` | No |
| `LEGAL_AI_LLM_EFFORT`, `LEGAL_AI_LLM_MAX_TOKENS` | Reasoning effort and output limit | No |
| `LEGAL_AI_MODEL1`, `LEGAL_AI_MODEL2`, `LEGAL_AI_MODEL3` | Paths to trained bundles | Only if not in the default place |
| `LEGAL_AI_KNOWLEDGE`, `LEGAL_AI_INDEX`, `LEGAL_AI_EMBEDDING` | Paths to the library, index and embedding model | Only if not in the default place |
| `LEGAL_AI_RUNS`, `LEGAL_AI_FEEDBACK` | Where checkpoints and feedback are saved | No |

With the corpus and models in place, build the library and start the workspace:

```bash
python -m legal_ai.knowledge.build
python -m legal_ai.knowledge.dense --fetch
python -m legal_ai.app
```

Open **http://127.0.0.1:8765**. To run a case from the command line:

```bash
python -m legal_ai.system --file notice.pdf --objective "Challenge the notice" --ask --out report.md
```

Case text is sent to whichever LLM provider you configure. Do not use confidential files unless that is acceptable.

## Testing

```bash
# macOS/Linux
LEGAL_AI_TEST_FIXTURES=synthetic python -m pytest -q -rs
```

```powershell
# Windows PowerShell
$env:LEGAL_AI_TEST_FIXTURES = "synthetic"
python -m pytest -q -rs
```

Browser tests run against a scripted engine. On Windows they expect the `.venv` created above.

```bash
cd web
npx playwright install chromium
npm test
```

The tests use very small models and scripted replies. They cover routing, contracts, retrieval, verification, recovery and access control, not the quality of live legal answers. [GitHub Actions](.github/workflows/tests.yml) runs both suites.

## Status and limitations

**Working in code:** the full graph, follow-up messages, pause and resume, five-channel search, three model integrations, verification and the local workspace.

**Know before relying on it:**

- No lawyer has reviewed the training labels, benchmarks or generated memos.
- The documented end-to-end run with a live language model used invented facts and fixed evidence. It shows that the stages connect, not that the legal work is sound.
- The library is a collected subset of Pakistani law. Many judgments have no usable date, and a match does not prove an authority is still good law. Matched authorities are therefore qualified with warnings at best.
- Model 3 is advisory because it performed no better than chance at spotting missing authority in packages the pipeline built.
- OCR is configured for English only.
- The workspace binds to `127.0.0.1` and runs one case at a time. It is not set up for public hosting.
- [`docs/project-status-audit.md`](docs/project-status-audit.md) is a dated snapshot. Some items it lists as pending have since been built.
