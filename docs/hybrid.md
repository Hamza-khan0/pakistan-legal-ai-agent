# Milestone 3 · Hybrid evidence retrieval

Build the [canonical knowledge index](knowledge.md) first. Use Python 3.11 with the project dependencies.

```powershell
python -m legal_ai.knowledge.dense --fetch
python -m legal_ai.check_hybrid
python -m legal_ai.evaluate_hybrid --split test --count 140
```

The first command explicitly downloads two pinned, SHA-256 checked files from minishlab/potion-base-8M on Hugging Face. Later builds can omit --fetch. Keep the weights and the generated array under LEGAL_AI_INDEX private. Rebuild after changing the SQLite file. Its digest identifies the vector cache. Normal search runs offline. Missing vectors produce a warning. The optional legacy embedding setting applies to the fallback catalogue. Setting LEGAL_AI_EMBEDDING to none disables vectors throughout.

## From issue to sources

1. Model 1 domain probabilities and hypothesis cues allocate an integer budget across up to four domains. Catalogue vocabulary expands the hypothesis. Manager follow-ups without predictions use the cues.
2. The lexical branch combines FTS5 BM25, statute matches and optional training-only citing context. Dense search compares normalized 256-dimensional static token embeddings over titles and bodies. It interleaves provisions, judgments, pages and similar training cases mapped to cited provisions. The local build contains 53,175 vectors.
3. A bounded two-hop traversal follows candidate citations and amendment targets in either direction from lexical and vector seeds. Paths retain offsets. Cross-domain queries target alternative families. The adverse search requires counterargument language, including opposite bail outcomes. Each match is a lead for review.
4. Weighted reciprocal ranks use a denominator of 20 plus rank. Lexical, dense, graph, cross-domain and adverse weights are 1, .85, .70, .35 and .25. At depth 50 the pool protects the first five matches from each of the last two branches. Model 2 reranks the combined candidates. No stance is guaranteed a place in the final package.
5. Inspect rounds for budgets and channel counts. Package items carry ranks, graph paths, model offsets and a source reference. When passage is an excerpt, complete_text stores the entire indexed provision or judgment. For fallback pages it contains the whole parent instrument. In that case provenance.ref identifies the matched page, provenance.complete_ref identifies the instrument and model_window indexes the instrument. This can increase saved report size. Model 3 remains advisory.

The offline acceptance check runs a synthetic Sindh cheque and bail question through the local pipeline. It requires nonempty results from all five branches, validates the evidence contract, and rereads each ranked source from the verified library. It prints the loaded components so you can identify missing checkpoints. It makes no hosted model calls. This checks integration and text fidelity. A lawyer still needs to check legal relevance and whether a detected provision boundary is correct.

## Held-out benchmark

The 140 Model 2 test openings took 206.54 seconds locally. Each branch returned candidates for every query. Source judgments and their families were excluded before traversal. One unmapped target counted as a miss. Training and test families were disjoint. This measures candidate generation before reranking using supplied hypotheses and lexical domain cues. It does not measure decision quality or adverse stance accuracy.

| Channel | Recall@10 | Recall@30 | Recall@50 | MRR@50 |
|---|---:|---:|---:|---:|
| Lexical | .1857 | .3369 | .4357 | .1983 |
| Dense including training context | .1518 | .2256 | .2857 | .1905 |
| Graph | .0554 | .1673 | .2530 | .0486 |
| Cross-domain | .0536 | .0726 | .0815 | .0430 |
| Adverse | .0000 | .0071 | .0071 | .0003 |
| Equal fusion | .1964 | .3256 | .3827 | .1652 |
| Weighted fusion | .2589 | .3661 | .4101 | .2632 |

Weighted fusion retrieved more court-cited provisions near the top. Lexical search retained higher recall at 50. These labels only identify cited provisions. A lawyer-reviewed set of contrary decisions is still needed to evaluate adverse search.
