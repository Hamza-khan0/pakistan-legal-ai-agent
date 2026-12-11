"""Build Model 2 Release 2 or 3: court-citation supervision mined from decided cases, plus the authored pilot.

Each mined query is the opening factual narrative of a licensed judgment with statutory citations
masked, paired with a hypothesis (the court's framed question or the relief the proceeding seeks).
Candidates are statutory provisions from the cleaned laws release:

* grade 2: the court quoted the provision, or cited a specific (not routinely cited) provision
  at least twice;
* grade 1: any other provision the court cited;
* grade 0: provisions the court did not cite: three BM25 hard negatives and three provisions that
  courts cite often elsewhere (two from the positives' acts), excluding neighbouring provisions and
  provisions commonly cited alongside the cited ones.

Release 3 (`--release 3`) is Release 2 plus six more grade-0 provisions per query: the highest-ranked
uncited provisions the deployed library search (legal_ai.library) returns for that query. Model 2
reranks that search's output, and the Release 2 model, trained without such candidates, ordered them
worse than the search did.

Inputs are trimmed to the notebook's token limits with the BERT uncased WordPiece vocabulary.

The labels say what the deciding court relied on. They are weak supervision, not lawyer review.
"""
import argparse
import json
import math
import random
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from tools.judgment_corpus.records import LICENSED
from .citations import find_citations
from .queries import build_query
from .statutes import ACT_DOCUMENTS, load_provisions

ROOT = Path(__file__).resolve().parents[2] / "data"
JUDGMENTS = ROOT / "Pakistani Court Judgments" / "Cleaned Judgments - Version 1" / "Judgment Library" / "judgments.jsonl"
PILOT = ROOT / "Model 2 Training Data" / "Release 1"
OUT = ROOT / "Model 2 Training Data" / "Release 2"
OUT3 = ROOT / "Model 2 Training Data" / "Release 3"
TOKENIZER = ROOT.parent / "models" / "model_1" / "Trained Checkpoints" / "bert" / "first-run" / "Tokenizer"
QUERY_TOKENS, AUTHORITY_TOKENS = 256, 384
SEED = 20261210
SHINGLE = 8
MAX_POSITIVES = 4
HARD_NEGATIVES = 3
POPULAR_NEGATIVES = 3
POPULAR_SAME_ACT = 2
SEARCH_NEGATIVES = 6       # Release 3: uncited provisions from the top of the deployed search
SEARCH_DEPTH = 50          # how many search results the pipeline hands to Model 2
SEARCH_FOLDS = 5
GENERIC_SHARE = 0.04       # provisions cited in more than 4% of judgments count as routine
COCITE_SHARE = 0.15        # P(n cited | p cited) above this keeps n out of p's negatives
TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = set("""a an the of to in on for by with and or not be is are was were been being as at from that this
these those it its he she they his her their him them which who whom whose shall may any such said under section
sections article articles provision code act order rule rules court""".split())


def rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def tokens(text):
    return TOKEN.findall(text.lower())


def provision_id(act, number):
    return f"statute:{act}:{number}"


class BM25:
    def __init__(self, documents, k1=1.2, b=0.75):
        self.ids = list(documents)
        self.tf = [Counter(t for t in tokens(documents[i]) if t not in STOPWORDS) for i in self.ids]
        self.lengths = [sum(tf.values()) for tf in self.tf]
        self.avg = sum(self.lengths) / len(self.lengths)
        df = Counter(t for tf in self.tf for t in tf)
        n = len(self.ids)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.postings = defaultdict(list)
        for index, tf in enumerate(self.tf):
            for term, count in tf.items():
                self.postings[term].append((index, count))
        self.k1, self.b = k1, b

    def scores(self, text):
        out = defaultdict(float)
        for term in set(t for t in tokens(text) if t not in STOPWORDS):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for index, count in self.postings[term]:
                norm = count + self.k1 * (1 - self.b + self.b * self.lengths[index] / self.avg)
                out[self.ids[index]] += idf * count * (self.k1 + 1) / norm
        return out


def load_tokenizer(path=TOKENIZER):
    from transformers import BertTokenizerFast
    tokenizer = BertTokenizerFast.from_pretrained(str(path))
    require_uncased = tokenizer("Section")["input_ids"] == tokenizer("section")["input_ids"]
    assert require_uncased and tokenizer.vocab_size == 30522, "Expected the bert-base-uncased vocabulary"
    return tokenizer


def fit_words(text, fits):
    """Drop trailing words (preferring a sentence end) until fits(text) holds."""
    if fits(text):
        return text
    words = list(re.finditer(r"\S+", text))
    lo, hi = 1, len(words)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(text[:words[mid - 1].end()]):
            lo = mid
        else:
            hi = mid - 1
    cut = text[:words[lo - 1].end()]
    ends = list(re.finditer(r"[.;:](?=\s|$)", cut))
    if ends and ends[-1].end() > len(cut) * 0.6:
        cut = cut[:ends[-1].end()]
    return cut


def catalogue(tokenizer=None):
    tokenizer = tokenizer or load_tokenizer()
    fits = lambda t: len(tokenizer(t)["input_ids"]) <= AUTHORITY_TOKENS
    provisions = load_provisions()
    authorities, order = {}, {}
    for act, items in provisions.items():
        for rank, (number, record) in enumerate(items.items()):
            pid = provision_id(act, number)
            prefix = f"{record['act_name']}. "
            authorities[pid] = {
                "id": pid,
                "title": f"{record['act_name']}, {record['unit']} {number}",
                "source_group": f"provision-catalogue:{act}:{number}",
                "text": fit_words(prefix + record["text"], fits),
                "source": {"kind": "statute provision", "act": act, "unit": record["unit"], "number": number,
                           "document_id": record["document_id"], "document_title": record["document_title"],
                           "pdf_page_1_based": record["pdf_page_1_based"],
                           "page_char_start": record["page_char_start"], "url": record["source_url"],
                           "excerpt_words": len(record["text"].split()), "provision_words": record["full_words"],
                           "offset_basis": "text = act name prefix + whitespace-normalized provision excerpt"},
                "text_prefix_chars": len(prefix),
                "split": None,
            }
            order[pid] = (act, rank)
    return provisions, authorities, order


def shingle_index(authorities):
    index = defaultdict(set)
    for pid, row in authorities.items():
        words = tokens(row["text"][row["text_prefix_chars"]:])
        for i in range(len(words) - SHINGLE + 1):
            index[hash(tuple(words[i:i + SHINGLE]))].add(pid)
    return index


def quoted(text, cited, index):
    words = tokens(text)
    hits = Counter()
    for i in range(len(words) - SHINGLE + 1):
        for pid in index.get(hash(tuple(words[i:i + SHINGLE])), ()):
            if pid in cited:
                hits[pid] += 1
    # Two distinct 8-word overlaps avoid crediting a single shared stock phrase.
    return {pid for pid, n in hits.items() if n >= 2}


def collect(authorities, all_sources=False):
    """One pass over the judgments: citations, queries and co-citation statistics.

    By default only collections with a stated dataset or repository licence supply query text, the
    policy used for the judgment training export and Model 1. all_sources also reads the official
    Sindh High Court documents and the other research collections."""
    index = shingle_index(authorities)
    cases, cite_docs, cocite, citing = [], Counter(), defaultdict(Counter), 0
    for judgment in rows(JUDGMENTS):
        if not all_sources and not LICENSED.intersection(judgment["sources"]):
            continue
        mentions = Counter()
        for act, kind, number, start, end in find_citations(judgment["text"]):
            pid = provision_id(act, number)
            if pid in authorities:
                mentions[pid] += 1
        if not mentions:
            continue
        cited = set(mentions)
        citing += 1
        cite_docs.update(cited)
        if judgment["split"] == "train":
            for a in cited:
                cocite[a].update(cited - {a})
        query = build_query(judgment["text"])
        if not query:
            continue
        cases.append({"judgment": judgment, "query": query, "mentions": mentions,
                      "quoted": quoted(judgment["text"], cited, index)})
    return cases, cite_docs, cocite, citing


def grade_case(case, cite_docs, documents_with_citations):
    graded = {}
    for pid, count in case["mentions"].items():
        routine = cite_docs[pid] / documents_with_citations > GENERIC_SHARE
        if pid in case["quoted"] or (count >= 2 and not routine):
            graded[pid] = 2
        else:
            graded[pid] = 1
    return graded


def weighted_sample(rng, pool, weights, k):
    """Sample k distinct items with probability proportional to their weight."""
    keyed = sorted(pool, key=lambda p: rng.random() ** (1.0 / weights[p]), reverse=True)
    return keyed[:max(k, 0)]


def excluded_negatives(cited, order, cocite, cite_docs, positions):
    blocked = set(cited)
    for pid in cited:
        act, rank = order[pid]
        for neighbour in (rank - 1, rank + 1):
            other = positions[act].get(neighbour)
            if other:
                blocked.add(other)
        for other, count in cocite[pid].items():
            if count >= 3 and count / max(cite_docs[pid], 1) >= COCITE_SHARE:
                blocked.add(other)
    return blocked


def search_negatives(mined, authorities, per_query):
    """For each mined query, the best uncited provisions the deployed library search returns.

    The search's citing-context channel indexes each provision with the facts of the training cases
    that cited it. A training query would therefore find its own positives through its own facts, so
    training queries are searched in folds, each against an index built without that fold's queries.
    Validation and test queries use the full training index, as the deployed search does."""
    import numpy as np
    from legal_ai.library import BM25 as SearchBM25, fuse
    pids = sorted(authorities)
    texts = [authorities[pid]["text"] for pid in pids]
    keywords = SearchBM25(texts)
    fold_of = {m["qid"]: int(sha256(m["qid"].encode()).hexdigest(), 16) % SEARCH_FOLDS
               for m in mined if m["split"] == "train"}

    def citing_index(leave_out):
        contexts = defaultdict(list)
        for m in mined:
            if m["split"] == "train" and fold_of[m["qid"]] != leave_out:
                for pid in m["positives"]:
                    contexts[pid].append(m["text"])
        return SearchBM25([" ".join([text, *contexts.get(pid, [])]) for pid, text in zip(pids, texts)])

    indexes = {fold: citing_index(fold) for fold in (None, *range(SEARCH_FOLDS))}
    found = {}
    for m in mined:
        citing = indexes[fold_of.get(m["qid"])]
        allowed = np.array([pid not in m["blocked"] and pid not in m["used"] for pid in pids])
        best = fuse({"citing_context": citing.scores(m["text"]), "keywords": keywords.scores(m["text"])}, SEARCH_DEPTH)
        found[m["qid"]] = [pids[i] for i, _, _ in best if allowed[i]][:per_query]
    return found


def build(output, seed=SEED, tokenizer_path=TOKENIZER, all_sources=False, from_search=0):
    rng = random.Random(seed)
    tokenizer = load_tokenizer(tokenizer_path)
    provisions, authorities, order = catalogue(tokenizer)
    positions = defaultdict(dict)
    for pid, (act, rank) in order.items():
        positions[act][rank] = pid
    by_act = defaultdict(list)
    for pid, (act, _) in order.items():
        by_act[act].append(pid)
    bm25 = BM25({pid: row["text"] for pid, row in authorities.items()})
    # Routine-citation share uses every licensed judgment that cites a catalogued provision.
    cases, cite_docs, cocite, documents_with_citations = collect(authorities, all_sources)
    cited_pool = sorted(p for p in cite_docs if cite_docs[p] >= 3)

    # One query per detected case family: keep the opinion with the most strongly supported positives.
    best = {}
    for case in cases:
        graded = grade_case(case, cite_docs, documents_with_citations)
        case["graded"] = graded
        score = (sum(g == 2 for g in graded.values()), len(graded), case["judgment"]["judgment_id"])
        family = case["judgment"]["family_id"]
        if family not in best or score > best[family][0]:
            best[family] = (score, case)
    selected = sorted((c for _, c in best.values()), key=lambda c: c["judgment"]["judgment_id"])

    query_rows, pair_rows, comparisons, used = [], [], [], set()
    mined = []
    seen_facts = set()
    counts = defaultdict(Counter)
    for case in selected:
        judgment, query, graded = case["judgment"], case["query"], case["graded"]
        hypothesis_tokens = len(tokenizer(query["hypothesis"])["input_ids"]) - 1
        facts = fit_words(query["facts"], lambda t: len(tokenizer(t)["input_ids"]) + hypothesis_tokens <= QUERY_TOKENS)
        if hypothesis_tokens > 80 or len(facts.split()) < 35:
            counts[judgment["split"]]["skipped: too long for the query encoder"] += 1
            continue
        query = dict(query, facts=facts)
        fingerprint = re.sub(r"\W+", "", query["facts"].casefold())[:400]
        if fingerprint in seen_facts:
            continue
        seen_facts.add(fingerprint)
        # A query supported only by routinely cited jurisdiction or procedure provisions teaches little.
        if not any(cite_docs[p] / documents_with_citations <= GENERIC_SHARE or graded[p] == 2 for p in graded):
            counts[judgment["split"]]["skipped: only routine citations"] += 1
            continue
        positives = sorted(graded, key=lambda p: (-graded[p], cite_docs[p], p))[:MAX_POSITIVES]
        blocked = excluded_negatives(set(graded), order, cocite, cite_docs, positions)
        text = (query["facts"] + " " + query["hypothesis"]).replace("[provision]", " ")
        ranked = sorted(bm25.scores(text).items(), key=lambda kv: (-kv[1], kv[0]))
        hard = [pid for pid, _ in ranked if pid not in blocked][:HARD_NEGATIVES]
        if not hard:
            continue
        chosen = set(positives) | set(hard)
        # Popular negatives: provisions courts cite often, but not in this case. Without them a model
        # could rank by citation frequency alone, because positives are cited far more than random text.
        positive_acts = {order[p][0] for p in positives}
        same_act = [p for p in cited_pool if order[p][0] in positive_acts and p not in blocked and p not in chosen]
        popular = weighted_sample(rng, same_act, cite_docs, POPULAR_SAME_ACT)
        chosen |= set(popular)
        anywhere = [p for p in cited_pool if p not in blocked and p not in chosen]
        popular += weighted_sample(rng, anywhere, cite_docs, POPULAR_NEGATIVES - len(popular))
        split = judgment["split"]
        qid = "cited-" + judgment["judgment_id"][:16]
        query_rows.append({
            "id": qid, "split": split, "facts": query["facts"], "hypothesis": query["hypothesis"],
            "origin": "judgment opening with citations masked",
            "label_source": "court citation",
            "hypothesis_basis": query["hypothesis_basis"],
            "fact_source": {"judgment_id": judgment["judgment_id"], "family_id": judgment["family_id"],
                            "court": judgment["court"], "collections": judgment["sources"],
                            "urls": judgment["original_case_urls"], "citations": judgment["citations"],
                            "span_in_whitespace_collapsed_judgment": query["facts_char_span"]},
            "lawyer_reviewed": False,
        })
        current = []
        candidates = [(p, graded[p], "cited and quoted" if p in case["quoted"] else
                       f"cited {case['mentions'][p]} time(s)") for p in positives]
        candidates += [(p, 0, "not cited; BM25 hard negative") for p in hard]
        candidates += [(p, 0, "not cited; frequently cited elsewhere") for p in popular]
        for pid, grade, reason in candidates:
            used.add(pid)
            pair = {"id": f"{qid}/{pid}", "query_id": qid, "authority_id": pid, "split": split,
                    "applicability_grade": grade, "factual_applicability": None,
                    "legal_ingredient_matching": None, "exception_or_conflict": None,
                    "authority_stance": None, "evidence_alignment": [],
                    "label_source": "court citation", "annotation_reason": reason}
            current.append(pair)
            pair_rows.append(pair)
            counts[split]["candidates"] += 1
            counts[split][f"grade_{grade}"] += 1
        for a, b in combinations(current, 2):
            if a["applicability_grade"] == b["applicability_grade"]:
                continue
            preferred, lower = sorted((a, b), key=lambda r: -r["applicability_grade"])
            comparisons.append({"query_id": qid, "split": split, "preferred_pair_id": preferred["id"],
                                "other_pair_id": lower["id"],
                                "grade_margin": preferred["applicability_grade"] - lower["applicability_grade"]})
            counts[split]["comparisons"] += 1
        counts[split]["queries"] += 1
        counts[split]["hypothesis: " + query["hypothesis_basis"]] += 1
        mined.append({"qid": qid, "split": split, "text": text, "positives": positives, "blocked": blocked,
                      "used": {pid for pid, _, _ in candidates}, "pairs": current})

    if from_search:
        # Insert each query's search negatives straight after its other pairs and comparisons.
        found = search_negatives(mined, authorities, from_search)
        extra_pairs, extra_comparisons = {}, {}
        for m in mined:
            qid, split = m["qid"], m["split"]
            extra_pairs[qid], extra_comparisons[qid] = [], []
            for pid in found[qid]:
                used.add(pid)
                pair = {"id": f"{qid}/{pid}", "query_id": qid, "authority_id": pid, "split": split,
                        "applicability_grade": 0, "factual_applicability": None,
                        "legal_ingredient_matching": None, "exception_or_conflict": None,
                        "authority_stance": None, "evidence_alignment": [],
                        "label_source": "court citation",
                        "annotation_reason": "not cited; retrieved by the library search"}
                extra_pairs[qid].append(pair)
                counts[split]["candidates"] += 1
                counts[split]["grade_0"] += 1
                counts[split]["search negatives"] += 1
                for positive in m["pairs"]:
                    if positive["applicability_grade"] > 0:
                        extra_comparisons[qid].append({
                            "query_id": qid, "split": split, "preferred_pair_id": positive["id"],
                            "other_pair_id": pair["id"], "grade_margin": positive["applicability_grade"]})
                        counts[split]["comparisons"] += 1

        def with_extras(table, extras):
            out = []
            for index, row in enumerate(table):
                out.append(row)
                if index + 1 == len(table) or table[index + 1]["query_id"] != row["query_id"]:
                    out += extras[row["query_id"]]
            return out
        pair_rows, comparisons = with_extras(pair_rows, extra_pairs), with_extras(comparisons, extra_comparisons)

    # Ship the whole provision catalogue so a run can also rank every provision for a query.
    mined_authorities = [authorities[pid] for pid in sorted(authorities)]

    # Carry the assistant-authored pilot forward unchanged as the gold-labelled subset.
    pilot_queries = [dict(r, label_source="assistant-authored pilot") for r in rows(PILOT / "queries.jsonl")]
    pilot_authorities = list(rows(PILOT / "authorities.jsonl"))
    pilot_pairs = [dict(r, label_source="assistant-authored pilot") for r in rows(PILOT / "candidate-pairs.jsonl")]
    pilot_comparisons = list(rows(PILOT / "ranking-comparisons.jsonl"))
    for r in pilot_queries:
        counts[r["split"]]["pilot queries"] += 1

    tables = {
        "queries": pilot_queries + query_rows,
        "authorities": pilot_authorities + mined_authorities,
        "candidate-pairs": pilot_pairs + pair_rows,
        "ranking-comparisons": pilot_comparisons + comparisons,
    }
    stats = statistics(query_rows, pair_rows, authorities)
    write(output, tables, counts, stats, provisions, from_search)
    return tables, counts, stats


def statistics(query_rows, pair_rows, authorities):
    split_of = {q["id"]: q["split"] for q in query_rows}
    train_pos = {p["authority_id"] for p in pair_rows if p["split"] == "train" and p["applicability_grade"] > 0}
    held = defaultdict(Counter)
    for p in pair_rows:
        if p["split"] != "train" and p["applicability_grade"] > 0:
            held[p["split"]]["positives"] += 1
            held[p["split"]]["positive provision also positive in train"] += p["authority_id"] in train_pos
    acts = Counter(authorities[p["authority_id"]]["source"]["act"] for p in pair_rows if p["applicability_grade"] > 0)
    return {"held_out_positive_overlap": held, "positives_by_act": acts,
            "courts": Counter(q["fact_source"]["court"] for q in query_rows)}


def write(output, tables, counts, stats, provisions, from_search=0):
    staging = output.with_name(output.name + ".partial")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    files = {}
    for name, data in tables.items():
        path = staging / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in data:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        assert list(rows(path)) == data
        files[path.name] = {"records": len(data), "sha256": sha256(path.read_bytes()).hexdigest()}
    report = {
        "schema_version": 2,
        "files": files,
        "splits": counts,
        "label_sources": {
            "court citation": "Mined: positives are provisions the deciding court cited (grade 1) or quoted or "
                              "repeatedly cited (grade 2); grade 0 provisions were not cited. Classification heads "
                              "and evidence alignment are unassessed." +
                              (f" {from_search} of each query's grade-0 provisions are the best uncited results of the "
                               f"deployed library search (top {SEARCH_DEPTH}); training queries were searched in "
                               f"{SEARCH_FOLDS} folds so that none finds its positives through its own facts."
                               if from_search else ""),
            "assistant-authored pilot": "Release 1 annotations with all four heads and evidence alignment.",
        },
        "shared_authorities": "Statute provision records have split null: the same provision catalogue serves "
                              "every split, as it would at inference. Queries are split by judgment family.",
        "statistics": stats,
        "provision_catalogue": {act: {"document": ACT_DOCUMENTS[act][0], "provisions": len(items)}
                                for act, items in provisions.items()},
        "review": "No lawyer review. Mined labels reflect court citation behaviour; the pilot labels were "
                  "authored by the assistant.",
    }
    (staging / "verification-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    from .baselines import evaluate
    (staging / "baselines.json").write_text(json.dumps(evaluate(staging), indent=2), encoding="utf-8")
    if output.exists():
        shutil.rmtree(output)
    staging.rename(output)
    archive = output.parent / f"model2-{output.name.lower().replace(' ', '-')}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(output.iterdir()):
            zf.write(path, path.name)
    print(json.dumps({k: report[k] for k in ("files", "splits", "statistics")}, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=int, choices=(2, 3), default=2,
                        help="3 adds each query's best uncited library-search results as grade-0 candidates.")
    parser.add_argument("--output", type=Path, help="Defaults to the release's folder.")
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER,
                        help="Local directory with the bert-base-uncased fast tokenizer files.")
    parser.add_argument("--all-sources", action="store_true",
                        help="Also take query text from collections without a stated licence (see collect).")
    args = parser.parse_args()
    build(args.output or (OUT3 if args.release == 3 else OUT), tokenizer_path=args.tokenizer,
          all_sources=args.all_sources, from_search=SEARCH_NEGATIVES if args.release == 3 else 0)


if __name__ == "__main__":
    main()
