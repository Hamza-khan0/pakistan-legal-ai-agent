# The whole system: from a case to a report for lawyer review

`python -m legal_ai.system` runs every stage of the [system diagram](../Pakistan%20Legal%20AI%20System%20Diagram.html) on one case. The [evidence pipeline](pipeline.md) is the second stage. The other four are built with LangChain and LangGraph and are described here.

**These stages have been tested with scripted stand-ins for the language model, not with a real one.** The graph, the chains, the citation checks and the report are tested. The quality of the analysis is not, because no real case has been run end to end yet.

| Stage | What it does | Code |
|---|---|---|
| 1. Understand the case | Reads typed text, PDFs, Word files and scans. Builds a case record and plans the research. | `intake.py`, `agents.plan` |
| 2. Find evidence | Model 1, the library search, Model 2 and Model 3. | `pipeline.py` |
| 3. Analyze and draft | Five specialists, a manager who reconciles them, and a drafting agent. | `agents.py` |
| 4. Verify the draft | Checks every citation and every paragraph's argument, then gates the draft. | `verify.py` |
| 5. Report and review | Renders the report and records the lawyer's corrections. | `review.py` |

## How it is built

- **Each agent is a LangChain chain**: a prompt, then a chat model that must answer with one JSON object following that agent's schema. `llm.py` opens the models with LangChain's `init_chat_model`, so any provider with a LangChain package can be used.
- **The orchestration is a LangGraph graph** in `system.py`. Each stage is a node, the five specialists run side by side, and the diagram's return arrows are conditional edges.
- **`.env` names the models and holds the key.** Nothing else in the code chooses a model.

```mermaid
graph TD;
    read_inputs --> case_record --> find_evidence --> plan_research
    plan_research --> research_specialist & analysis_specialist & strategy_specialist & opposing_specialist & procedure_specialist
    research_specialist & analysis_specialist & strategy_specialist & opposing_specialist & procedure_specialist --> reconcile
    reconcile -. authority missing .-> targeted_research
    targeted_research -. new evidence .-> research_specialist & analysis_specialist & strategy_specialist & opposing_specialist & procedure_specialist
    targeted_research -. nothing new .-> ask_client
    reconcile -.-> ask_client
    ask_client -. the lawyer answered .-> case_record
    ask_client -.-> draft
    follow_up -. new fact .-> case_record
    follow_up -. new question .-> research_specialist & analysis_specialist & strategy_specialist & opposing_specialist & procedure_specialist
    follow_up -. redraft .-> draft
    draft --> verify
    verify -. evidence gap .-> return_to_evidence --> draft
    verify -. reasoning or drafting error .-> draft
    verify -. passed, or retries used up .-> report
```

`python -m legal_ai.system --graph` prints the graph exactly as LangGraph compiled it.

## Set-up

**1. Fill in `.env`.** It sits at the top of the repository and is never committed. [`.env.example`](../.env.example) lists every setting.

| Line in `.env` | What it sets |
|---|---|
| `LEGAL_AI_LLM=anthropic:claude-opus-5-5` | The model for every agent, written as `provider:model` |
| `ANTHROPIC_API_KEY=...` | The provider's key, under the provider's usual name (`OPENAI_API_KEY`, `GOOGLE_API_KEY`, `GROQ_API_KEY`) |
| `LEGAL_AI_LLM_VERIFIER=...` | One agent's own model. The agents are `RECORD`, `MANAGER`, `RESEARCH`, `ANALYSIS`, `STRATEGY`, `OPPOSING`, `PROCEDURE`, `DRAFTER` and `VERIFIER` |
| `LEGAL_AI_LLM_EFFORT=high` | Reasoning effort, for Anthropic and OpenAI models |
| `LEGAL_AI_LLM_MAX_TOKENS=32000` | The most one answer may run to |
| `LEGAL_AI_LLM_STRUCTURED=json_schema` | How the model is made to answer in JSON. Use `function_calling` for a model without JSON-schema output |
| `LEGAL_AI_MODEL1`, `LEGAL_AI_MODEL2`, `LEGAL_AI_MODEL3` | The folders of the three trained models, when they are not the defaults |

A variable already set in the terminal wins over the file. If the model name or its key is missing, the command says which and stops before loading anything.

**2. Use the project's virtual environment.** The machine's own Python has an old LangChain connector for Claude, and it was left as it is because other projects share that Python. The current connector is in `.venv`, which still uses the machine's PyTorch:

```powershell
python -m venv --system-site-packages .venv
```

```powershell
.venv\Scripts\python -m pip install -U langchain-anthropic
```

For another provider, install its LangChain package there the same way, for example `langchain-openai`.

Scanned pages need the Tesseract OCR program, which is installed on this machine.

## Run it

```powershell
.venv\Scripts\python -m legal_ai.system --file plaint.pdf --text "My brother sold our late father's house using a power of attorney I never signed." --objective "Set the sale aside" --jurisdiction Punjab --out report.md --json report.json
```

Repeat `--file` for several documents. `--document "bail application brief"` changes what is drafted; the default is a research memo. `--json` saves the full result, which is what lawyer feedback is recorded against.

A case takes about two minutes for the three models on a CPU, plus about ten model requests.

From Python:

```python
from legal_ai.system import LegalSystem
system = LegalSystem.load()
result = system.run(files=["plaint.pdf"], objective="Set the sale aside")
```

`LegalSystem(pipeline, models, research_rounds=1, verify_retries=2, planned_issues=3)` sets the loop limits. `LegalSystem.load()` saves runs to disk; pass `saved=False` to keep them in memory only. `system.graph` is the compiled graph, for tracing with LangSmith.

## A case as a conversation

A chat interface, or any other, talks to the system through four calls on `LegalSystem`. Each returns a stream of events, and [`events.py`](../legal_ai/events.py) is the whole contract: an interface renders events and never reaches into the graph.

| Call | When | What happens in the graph |
|---|---|---|
| `start(text=..., files=..., ask=True)` | The lawyer's first message | Runs from the start. With `ask=True` it pauses once at `ask_client` if facts are missing |
| `answer(thread_id, answers)` | The lawyer answers the questions | The answer becomes a new input page and the case reruns from the case record. An empty answer continues without the facts |
| `message(thread_id, text)` | Any later message on a reported case | `follow_up` classifies it and reruns only what it needs (table below) |
| `retry(thread_id)` | A step failed, for example on a rate limit | Runs again from the failed step; earlier steps are not repeated |

`snapshot(thread_id)` says where a case stands (new, waiting, stopped or done) and `cases()` lists every saved case.

| A follow-up understood as | Reruns |
|---|---|
| A new or corrected fact | Everything from the case record |
| A new research question | A library search for it, then the specialists, manager, drafter and verifier |
| A redraft ("make it a legal notice", "shorten the analysis") | The drafter and verifier |
| A correction for the record | Nothing; it is saved as lawyer feedback |
| Anything else | Nothing; the reply says what the system can do |

The events are `run_started`, `stage_started`, `stage_finished` (with a short summary such as the number of facts or the verification tally), `question`, `report`, `reply`, `failed` and `run_finished`. All are plain JSON.

**Saved runs.** The graph's state is saved after every node in `data/Case Runs/runs.sqlite` (set `LEGAL_AI_RUNS` to move it), so a case survives a restart while it waits for an answer. The file holds case details and is not committed.

From the terminal, `--ask` asks the questions there, `--cases` lists saved cases, and `--case <id> --message "..."` sends a follow-up.

### Adding a feature without getting lost

1. **Logic goes in its stage's file** (`intake.py`, `agents.py`, `verify.py`, `review.py`) as a plain function.
2. **Flow goes in `system.py`**: one node that calls the function, and an edge. `python -m legal_ai.system --graph` redraws the picture.
3. **Anything new on screen goes in `events.py`**: a new event type or a new summary field.
4. **A test drives the real graph** with scripted models, as the existing ones do.

## Stage 1: understand the case

`read_inputs` returns the text page by page, and each page keeps its file name and page number. A PDF page with almost no text layer is treated as a scan and read by OCR, and so is an image.

`build_case_record` asks the record agent for the record: a neutral summary, the client's goals, the jurisdiction, the procedural stage, a timeline and the facts. Each fact is **documented**, **alleged**, **disputed** or **missing**, and names the page and the exact words it comes from. The code then looks for those words on that page. A fact whose quotation is not there is marked in the record and in the report, and the agents are told.

The manager then reads the record and may add up to three research questions to the ones Model 1 raises. Model 1 knows 29 kinds of issue, so this is how a question outside that list gets researched.

## Stage 3: analyze and draft

Every agent reads the same case record and the same evidence package: the full text of each authority the pipeline retrieved, under its id.

One rule governs all of them: **a legal point must cite an authority in the package by its id and quote the words relied on.** They may not state the law from memory or cite a case that is not in the package, because the system could not check it. When the law or a fact is missing, they report the gap.

| Agent | Its brief |
|---|---|
| Research | What each authority provides: ingredients, conditions, provisos and exceptions |
| Analysis | The rules applied to the facts, ingredient by ingredient |
| Strategy | The remedies compared, and what each requires |
| Opposing counsel | The weaknesses: unproven ingredients, adverse provisos, facts the other side will dispute |
| Procedure | Forum, limitation, preconditions, and whether the claim can proceed now |

The manager reconciles the five reports into one position per issue, records where they disagreed, and may ask for targeted research. Each request goes back through the evidence pipeline as a new issue, and the specialists then run again on the larger package. This happens once at most.

The drafting agent writes the document as short paragraphs. Each has a kind (law, application, strategy, procedure, fact or caveat), its citations and the facts it relies on.

## Stage 4: verify the draft

Two checks run on every paragraph.

**Citations are checked by rule, not by a model.** The cited authority must be in the package. The quoted words must be in that authority's text, allowing for case, line breaks and curly quotation marks. The fact ids must be in the case record. A paragraph that states or applies law must cite something.

**The argument is checked by a separate verification agent** that did not write the draft. Give it a different model from the drafter's with `LEGAL_AI_LLM_VERIFIER` if you want an independent check. It decides whether the quoted passage supports the specific claim, whether the rule applies, and whether the record holds the facts relied on. It names the problem: an evidence gap, a fact gap, a reasoning error or a drafting error.

The gate then gives each paragraph one outcome:

| Outcome | When | What happens |
|---|---|---|
| Pass | Both checks are clean | Released |
| Qualify | The verifier found it partly supported | Released with the verifier's note printed under it |
| Fail | A citation rule is broken, the verifier found it unsupported, or it got no verdict | Retried, then withheld |

A failure sends the system back, as in the diagram. For an evidence gap it searches the library for the claim the verifier names. In every case the drafting agent gets its draft back with the verifier's notes. After two retries, a paragraph that still fails is removed from the memo and listed under **Withheld by verification** with the reason. If no legal point survives, the report says the memo was withheld.

## Stage 5: the report and the lawyer's feedback

The report shows the memo with each citation's quoted passage, source page and link. Under it are the withheld points, the conflicts the verifier found, the questions for the client, the case record with each fact's status and source, and the evidence package with the full text of every authority, marked as cited or only retrieved.

A reviewing lawyer records a correction against the saved result:

```powershell
python -m legal_ai.review report.json --kind citation_error --target P4 --note "Section 42 does not say this" --reviewer "A. Khan"
```

```powershell
python -m legal_ai.review --list
```

The kinds are `missed_issue`, `irrelevant_authority`, `citation_error`, `wrong_analysis`, `wrong_fact` and `other`. `--target` takes a paragraph id or an authority id. Entries are appended to `data/Lawyer Feedback/feedback.jsonl` with the text they refer to and the case summary, so they can later become evaluation or training examples. Each starts as *unreviewed*. The folder holds case details and is not committed to Git.

## Known limits

- **Not run with a real language model yet.** See the note at the top.
- **A declined request stops the run.** If the provider refuses a step, the run ends with a message naming the step. The earlier direct-SDK build asked Anthropic to retry on another model; LangChain has no equivalent setting.
- **The evidence is the weak link.** The agents can only cite what the pipeline retrieves. On held-out cases about four in five packages miss a provision the court relied on, and Model 3 cannot yet tell a complete package from an incomplete one, so every issue is reported as *unchecked*. Expect many caveats and withheld points until Models 2 and 3 are retrained. See [how the three models measure up](pipeline.md#how-the-three-models-measure-up).
- **Statutes only.** The library holds twelve Acts and no judgments. The research specialist cannot trace precedents or later treatment, and the opposing-counsel specialist has no adverse case law to use.
- **A quotation check is not a meaning check.** The rule-based check proves the quoted words exist. Whether they support the claim rests on the verifier model, which can be wrong.
- **OCR errors pass into the record.** A fact quoted from a badly scanned page can fail its quotation check even when it is right. Pages read by OCR are labelled for the agents.
- **Long case files are not split.** All input pages go to the record agent in one request.
- **Feedback is stored, not used.** Nothing reads the feedback file yet.
- **No lawyer has reviewed** any prompt, output or report.

## Tests

```powershell
python -m pytest tests/test_system.py
```

The tests run the real LangGraph graph and the real LangChain chains. Only the model at the end of each chain is scripted, and every scripted answer is checked against that agent's JSON schema. They cover page numbering and OCR, the quotation check on facts, each citation rule, the gate's three outcomes, a full run to a report, a misquoted citation sent back for redrafting, an evidence gap sent back to the library, the manager's targeted research, withholding after retries run out, feedback capture, the graph's edges, the event stream, pausing for the client and rerunning with the answer, each kind of follow-up message, retrying a failed step, saved cases surviving a restart, reading models and keys from the environment, and how a declined, truncated or unparsed answer is handled.
