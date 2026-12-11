# The whole system: from a case to a report for lawyer review

`python -m legal_ai.system` runs every stage of the [system diagram](../Pakistan%20Legal%20AI%20System%20Diagram.html) on one case. The [evidence pipeline](pipeline.md) is the second stage. The other four are built on Claude and are described here.

**These stages have been tested with a scripted stand-in for Claude, not with Claude itself.** No Anthropic sign-in exists on the development machine, so no real case has been run end to end. The tests prove the control flow, the citation checks and the report. They say nothing about the quality of the analysis.

| Stage | What it does | Code |
|---|---|---|
| 1. Understand the case | Reads typed text, PDFs, Word files and scans. Builds a case record and plans the research. | `intake.py`, `agents.plan` |
| 2. Find evidence | Model 1, the library search, Model 2 and Model 3. | `pipeline.py` |
| 3. Analyze and draft | Five specialists, a manager who reconciles them, and a drafting agent. | `agents.py` |
| 4. Verify the draft | Checks every citation and every paragraph's argument, then gates the draft. | `verify.py` |
| 5. Report and review | Renders the report and records the lawyer's corrections. | `review.py` |

`system.py` runs the stages in order and owns the loops between them.

## Run it

```powershell
.venv\Scripts\python -m legal_ai.system --file plaint.pdf --text "My brother sold our late father's house using a power of attorney I never signed." --objective "Set the sale aside" --jurisdiction Punjab --out report.md --json report.json
```

Repeat `--file` for several documents. `--document "bail application brief"` changes what is drafted; the default is a research memo. `--json` saves the full result, which is what lawyer feedback is recorded against.

A case takes about two minutes for the three models on a CPU, plus about ten Claude requests.

### Set-up

The stages need the current Anthropic SDK. Another package on this machine (`langchain-anthropic`) needs an old one, so the SDK is installed in a virtual environment inside the project that still uses the machine's PyTorch:

```powershell
python -m venv --system-site-packages .venv
```

```powershell
.venv\Scripts\python -m pip install "anthropic>=2.20"
```

Claude needs a sign-in. Run `ant auth login` once (a Claude Console account), or set `ANTHROPIC_API_KEY`. The code reads the sign-in from the environment and stores no key. Without one, the command stops before loading the models and says so.

Scanned pages need the Tesseract OCR program, which is installed on this machine.

### Settings

| Setting | Default | Change it with |
|---|---|---|
| Claude model | `claude-opus-5-5` | `LEGAL_AI_LLM` |
| Reasoning effort | high (medium for the case record and the plan) | `ClaudeLLM(effort=...)` |
| Fallback when a request is declined | on: the API reruns it on the model Anthropic recommends | `ClaudeLLM(fallbacks=False)` |
| Extra questions from the manager's plan | 3 | `LegalSystem(planned_issues=...)` |
| Rounds of targeted research | 1 | `LegalSystem(research_rounds=...)` |
| Verification retries | 2 | `LegalSystem(verify_retries=...)` |

## Stage 1: understand the case

`read_inputs` returns the text page by page, and each page keeps its file name and page number. A PDF page with almost no text layer is treated as a scan and read by OCR, and so is an image.

`build_case_record` asks Claude for the record: a neutral summary, the client's goals, the jurisdiction, the procedural stage, a timeline and the facts. Each fact is **documented**, **alleged**, **disputed** or **missing**, and names the page and the exact words it comes from. The code then looks for those words on that page. A fact whose quotation is not there is marked in the record and in the report, and the agents are told.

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

**The argument is checked by a separate Claude request** that did not write the draft. It decides whether the quoted passage supports the specific claim, whether the rule applies, and whether the record holds the facts relied on. It names the problem: an evidence gap, a fact gap, a reasoning error or a drafting error.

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

- **Not run with Claude yet.** See the note at the top.
- **The evidence is the weak link.** The agents can only cite what the pipeline retrieves. On held-out cases about four in five packages miss a provision the court relied on, and Model 3 cannot yet tell a complete package from an incomplete one, so every issue is reported as *unchecked*. Expect many caveats and withheld points until Models 2 and 3 are retrained. See [how the three models measure up](pipeline.md#how-the-three-models-measure-up).
- **Statutes only.** The library holds twelve Acts and no judgments. The research specialist cannot trace precedents or later treatment, and the opposing-counsel specialist has no adverse case law to use.
- **A quotation check is not a meaning check.** The rule-based check proves the quoted words exist. Whether they support the claim rests on the verifier model, which can be wrong.
- **OCR errors pass into the record.** A fact quoted from a badly scanned page can fail its quotation check even when it is right. Pages read by OCR are labelled for the agents.
- **Long case files are not split.** All input pages go to Claude in one request.
- **Feedback is stored, not used.** Nothing reads the feedback file yet.
- **No lawyer has reviewed** any prompt, output or report.

## Tests

```powershell
python -m pytest tests/test_system.py
```

A scripted model answers each step, and every answer is checked against that step's JSON schema. The tests cover page numbering and OCR, the quotation check on facts, each citation rule, the gate's three outcomes, a full run to a report, a misquoted citation sent back for redrafting, an evidence gap sent back to the library, the manager's targeted research, withholding after retries run out, feedback capture, and the shape of the request sent to Claude.
