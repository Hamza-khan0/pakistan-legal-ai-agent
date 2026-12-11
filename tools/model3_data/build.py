"""Build a Model 3 evidence-sufficiency release from a Model 2 release's queries.

Release 1 is built from Model 2 Release 2. Release 2 (`--release 2`) is built from Model 2 Release 3
and fills every package with the uncited provisions the deployed library search returns for the issue,
which is what stands beside the cited provisions in a package the pipeline builds.

Model 3 answers "do we have enough?" for one legal issue: given the case facts, the issue and a
package of retrieved authorities, it decides whether an essential authority is missing, whether a
fact the authorities depend on is missing, which items belong in the package and whether the facts
support each included authority.

Every Model 2 query is turned into several labelled packages by controlled ablation:

  complete            every cited provision is present                -> sufficient
  missing_essential   one or two essential provisions are removed     -> authority gap
  missing_background  only background (grade-1) provisions removed    -> sufficient
  no_positive         only uncited provisions remain                  -> authority gap
  fact_removed        the sentence an essential provision rests on    -> fact gap
  both_gaps           one essential removed and another's fact removed -> both gaps

Where an issue has a control sentence (one that no cited provision rests on), the complete,
missing_essential, missing_background and no_positive packages each lose a randomly chosen control
sentence. Every package of such an issue is then one sentence shorter, so a shortened fact pattern
does not by itself reveal a fact gap. Fact-gap packages are built only for these issues.

Essential provisions are the grade-2 positives (quoted or cited repeatedly) when a query has any,
and otherwise every cited provision. Model 2's family-level splits are kept unchanged, so a Model 3
initialized from the trained Model 2 never sees a validation or test judgment in training.
"""
import argparse
import hashlib
import json
import math
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from tools.model2_mined.build import BM25, JUDGMENTS, STOPWORDS, load_tokenizer, provision_id, tokens
from tools.model2_mined.citations import find_citations

DATA = Path(__file__).resolve().parents[2] / "data"
SOURCE = DATA / "Model 2 Training Data" / "Release 2"
OUT = DATA / "Model 3 Training Data" / "Release 1"
ZIP = DATA / "Model 3 Training Data" / "model3-release-1.zip"
RELEASES = {1: (SOURCE, OUT, ZIP),
            2: (DATA / "Model 2 Training Data" / "Release 3", DATA / "Model 3 Training Data" / "Release 2",
                DATA / "Model 3 Training Data" / "model3-release-2.zip")}
MAX_PACKAGE = 6
FROM_SEARCH = "not cited; retrieved by the library search"
SEED = 20261211
QUERY_TOKENS, AUTHORITY_TOKENS = 256, 384
DISTINCT_WEIGHT = 2.5    # a shared word counts toward an anchor only if this rare among laws and facts
CRITICAL_MIN = 6.0       # distinctive weight a sentence must share with a provision to count as its factual basis
CRITICAL_TERMS = 2       # from at least this many distinct words
CRITICAL_MARGIN = 1.5    # and it must beat the next sentence by this factor
CONTROL_MAX = 2.5        # a control sentence shares at most this much with every cited provision
CONTEXT_TERMS = 3        # a citation-context anchor needs at least this many distinctive shared words
CONTEXT_MIN = 9.0        # and this much distinctive weight
CONTEXT_BEFORE, CONTEXT_AFTER = 300, 200   # characters of the court's reasoning kept around each citation
NEAR_DUPLICATE = 0.6     # word overlap (Jaccard) above which an uncited provision is too close to a removed one
MAX_FACT_VARIANTS = 3    # fact-gap packages per issue, one per distinct anchored sentence
GENERIC = set("""has have had having after before upon through against other others also into within without
between during about above below over under then than there here where when what which while would could should
must will can did does done made make makes made being same such each every either neither both all any some
many much more most less least only own very said says say appear appears appeared require required requires
including include included mentioned mention constitution pakistan accused trial case cases high judgment
judgments petitioner petitioners appellant appellants respondent respondents learned impugned order orders
passed filed file filing dated date matter matters present instant thus therefore hence whereas being show
shows showing shown showed held hold holds near day days week weeks month months year years time times
january february march april may june july august september october november december one two three four
five six seven eight nine ten first second third special written information members member ppc crpc cpc qso
penal criminal civil procedure ordinance act acts code section sections article articles provision provisions""".split())
ACTS = ("constitution", "ppc", "crpc", "cpc", "qso", "ito2001", "customs", "salestax",
        "excise", "landacq", "ni", "tpa", "case_law")
PILOT_TITLES = {"Code of Criminal Procedure": "crpc", "Qanun e Shahadat": "qso", "Code of Civil Procedure": "cpc",
                "Income Tax Ordinance": "ito2001", "NEGOTIABLE INSTRUMENTS": "ni"}
VARIANTS = ("complete", "missing_essential", "missing_background", "no_positive",
            "fact_removed", "both_gaps")
STANCES = ("adverse", "neutral", "supporting")
FILES = ("queries.jsonl", "authorities.jsonl", "packages.jsonl")


def rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def act_of(authority):
    source = authority["source"]
    if source["kind"] == "statute provision":
        return source["act"]
    if source["kind"] == "judgment":
        return "case_law"
    act = next((code for title, code in PILOT_TITLES.items() if title.lower() in authority["title"].lower()), None)
    assert act, f"No act for pilot authority {authority['id']}"
    return act


ABBREVIATIONS = set("""no nos mr mrs mst ms rs dr ltd pvt crl cr civ const misc sr jr vs v st govt pak lah kar isl pesh
bal sh co corp dist art arts sec ss u r w p e i viz etc""".split())
BOUNDARY = re.compile(r"[.!?][\"”’)]?\s+(?=[A-Z“\"(])")
MIN_SENTENCE_WORDS = 6


def fact_sentences(facts):
    """Sentence character spans. Breaks only before a capital, never after an abbreviation, and
    merges fragments shorter than six words into the previous sentence (dates, case numbers)."""
    spans, start = [], 0
    for match in BOUNDARY.finditer(facts):
        word = re.search(r"([A-Za-z]+)\.?[\"”’)]?$", facts[start:match.start() + 1])
        if word and (word.group(1).lower() in ABBREVIATIONS or len(word.group(1)) == 1):
            continue
        spans.append([start, match.start() + 1])
        start = match.end()
    spans.append([start, len(facts)])
    merged = []
    for span in spans:
        if not facts[span[0]:span[1]].strip():
            continue
        if merged and len(facts[span[0]:span[1]].split()) < MIN_SENTENCE_WORDS:
            merged[-1][1] = span[1]
        else:
            merged.append(span)
    if len(merged) > 1 and len(facts[merged[0][0]:merged[0][1]].split()) < MIN_SENTENCE_WORDS:
        merged[1][0] = merged[0][0]
        merged.pop(0)
    trimmed = []
    for s, e in merged:
        piece = facts[s:e]
        lead = len(piece) - len(piece.lstrip())
        trimmed.append((s + lead, s + len(piece.rstrip())))
    return trimmed


def remove_span(facts, span):
    start, end = span
    return " ".join((facts[:start] + " " + facts[end:]).split())


class Overlap:
    """Weighted content words a fact sentence shares with a provision. A word's weight is the smaller
    of its rarity among provisions and among case facts, so procedural vocabulary that every
    narrative uses ("accused", "appellant", "sentence") cannot anchor a provision on its own."""

    def __init__(self, authority_texts, fact_texts):
        self.idf_law = BM25(authority_texts).idf
        self.idf_facts = BM25(fact_texts).idf

    def words(self, text):
        return {t for t in tokens(text) if t not in STOPWORDS and t not in GENERIC and not t.isdigit() and len(t) > 2}

    def weight(self, term):
        return min(self.idf_law.get(term, 0.0), self.idf_facts.get(term, 0.0))

    def shared(self, sentence, authority_text):
        return [w for w in (self.weight(t) for t in self.words(sentence) & self.words(authority_text)) if w >= DISTINCT_WEIGHT]

    def score(self, sentence, authority_text):
        shared = self.shared(sentence, authority_text)
        return sum(shared) if len(shared) >= CRITICAL_TERMS else 0.0

    def context_score(self, sentence, context):
        """Distinctive words a fact sentence shares with the court's reasoning around a citation.
        Words capitalized inside the sentence are treated as names and ignored, so a party's or
        place's name cannot anchor a provision."""
        names = {w.lower() for w in re.findall(r"(?<=[a-z,;] )[A-Z][a-z]+", sentence)}
        words = (self.words(sentence) - names) & self.words(context)
        shared = [w for w in (self.weight(t) for t in words) if w >= DISTINCT_WEIGHT]
        return sum(shared) if len(shared) >= CONTEXT_TERMS else 0.0


def clear_winner(scores, minimum):
    scores = sorted(scores, reverse=True)
    if scores and scores[0][0] >= minimum and (len(scores) == 1 or scores[0][0] >= CRITICAL_MARGIN * scores[1][0]):
        return scores[0][1]
    return None


def lead_words(text, count=3):
    return tuple(re.findall(r"[a-z]+", text.lower())[-count:])


def invoking_sentence(facts, spans, prefixes):
    """The one fact sentence whose masked [provision] is preceded by the same words as the court's
    citation of this provision inside the facts, or None."""
    hits = set()
    for index, (s, e) in enumerate(spans):
        sentence = facts[s:e]
        for match in re.finditer(r"\[provision\]", sentence):
            if lead_words(sentence[:match.start()]) in prefixes:
                hits.add(index)
    return hits.pop() if len(hits) == 1 else None


def critical_sentence(facts, spans, authority_text, overlap, alignment=(), context="", prefixes=frozenset()):
    """(index, basis) of the sentence an authority rests on, or (None, None).

    In order: the pilot's annotated alignment; the fact sentence in which the court cited the
    provision; the sentence sharing distinctive wording with the provision text; the sentence the
    court restates where it cites the provision in its reasoning."""
    for evidence in alignment:
        start, end = evidence["facts_char_span"]
        hit = [i for i, (s, e) in enumerate(spans) if s < end and e > start]
        if len(hit) == 1:
            return hit[0], "annotated alignment"
    if prefixes:
        index = invoking_sentence(facts, spans, prefixes)
        if index is not None:
            return index, "provision cited in the facts"
    index = clear_winner([(overlap.score(facts[s:e], authority_text), i) for i, (s, e) in enumerate(spans)], CRITICAL_MIN)
    if index is not None:
        return index, "provision text"
    if context:
        index = clear_winner([(overlap.context_score(facts[s:e], context), i) for i, (s, e) in enumerate(spans)],
                             CONTEXT_MIN)
        if index is not None:
            return index, "court's citation context"
    return None, None


def judgment_evidence(queries, positives_by_query):
    """For each court-citation issue and cited provision: the court's reasoning around its citations
    after the facts, and the words leading into each citation inside the facts."""
    wanted = {q["fact_source"]["judgment_id"]: q for q in queries.values()
              if q["label_source"] == "court citation" and q.get("fact_source")}
    contexts = defaultdict(lambda: defaultdict(list))
    prefixes = defaultdict(lambda: defaultdict(set))
    found = set()
    with JUDGMENTS.open(encoding="utf-8") as stream:
        for line in stream:
            if line[16:80] not in wanted:   # {"judgment_id":"<64 hex>" is each record's first field
                continue
            judgment = json.loads(line)
            found.add(judgment["judgment_id"])
            query = wanted[judgment["judgment_id"]]
            flat = " ".join(judgment["text"].split())
            before, after = query["fact_source"]["span_in_whitespace_collapsed_judgment"]
            cited = positives_by_query[query["id"]]
            for act, _, number, start, end in find_citations(flat):
                pid = provision_id(act, number)
                if pid not in cited:
                    continue
                if start >= after:
                    contexts[query["id"]][pid].append(flat[max(after, start - CONTEXT_BEFORE):end + CONTEXT_AFTER])
                elif start >= before:
                    prefixes[query["id"]][pid].add(lead_words(flat[max(before, start - 80):start]))
    assert len(found) >= 0.95 * len(wanted), f"Only {len(found)} of {len(wanted)} source judgments were found"
    return ({q: {p: " ".join(v) for p, v in by_pid.items()} for q, by_pid in contexts.items()},
            {q: {p: frozenset(v) for p, v in by_pid.items()} for q, by_pid in prefixes.items()})


def package(query, variant, facts, items, removed_authorities, removed_sentence, essential_acts, suffix=""):
    included = [i for i in items if i["include"]]
    authority_gap = int(bool(removed_authorities))
    fact_gap = int(any(i["facts_support"] == 0 for i in included))
    decision = {(0, 0): "sufficient", (1, 0): "missing_authority",
                (0, 1): "missing_fact", (1, 1): "missing_authority_and_fact"}[(authority_gap, fact_gap)]
    return {
        "id": f"{query['id']}#{variant}{suffix}", "query_id": query["id"], "split": query["split"],
        "label_source": query["label_source"], "variant": variant, "facts": facts, "issue": query["hypothesis"],
        "items": items, "authority_gap": authority_gap, "fact_gap": fact_gap,
        "missing_acts": sorted(essential_acts) if authority_gap else [], "decision": decision,
        "removed": {"authority_ids": sorted(removed_authorities), "fact_sentence": removed_sentence},
    }


def build_query(query, pairs, authorities, overlap, rng, contexts=None, prefixes=None):
    facts = query["facts"]
    spans = fact_sentences(facts)
    positives = [p for p in pairs if p["applicability_grade"] > 0]
    negatives = [p for p in pairs if p["applicability_grade"] == 0]
    # Where the source release records the library search's own uncited results, they are the filler.
    from_search = [p for p in negatives if p.get("annotation_reason") == FROM_SEARCH]
    if len(from_search) >= 2:
        negatives = from_search
    if not positives or len(negatives) < 2:
        return [], Counter({"skipped: no positive or too few uncited provisions": 1})
    grade2 = [p for p in positives if p["applicability_grade"] == 2]
    essential = {p["authority_id"] for p in (grade2 or positives)}
    contexts, prefixes = contexts or {}, prefixes or {}
    found = {p["authority_id"]: critical_sentence(facts, spans, authorities[p["authority_id"]]["text"], overlap,
                                                  p.get("evidence_alignment") or (), contexts.get(p["authority_id"], ""),
                                                  prefixes.get(p["authority_id"], frozenset()))
             for p in positives}
    critical = {a: index for a, (index, _) in found.items()}
    basis_of = {index: basis for index, basis in found.values() if index is not None}
    stance = {p["authority_id"]: p.get("authority_stance") for p in pairs}

    def item(pair, support):
        aid = pair["authority_id"]
        return {"authority_id": aid, "include": int(pair["applicability_grade"] > 0),
                "facts_support": support if pair["applicability_grade"] > 0 else None,
                "stance": stance[aid], "model2_grade": pair["applicability_grade"]}

    words = {p["authority_id"]: set(re.findall(r"[a-z]{3,}", authorities[p["authority_id"]]["text"].lower()))
             for p in pairs}

    def similar(a, b):
        return len(words[a] & words[b]) >= NEAR_DUPLICATE * max(1, len(words[a] | words[b]))

    size_low = max(2, len(positives) + 1)
    size_high = max(size_low, min(len(negatives), MAX_PACKAGE))

    def assemble(kept, removed=(), dropped_sentence=None):
        """Kept positives plus uncited provisions, shuffled. The package size is drawn from the same
        range for every variant of an issue, so the number of items does not reveal a removal.
        Uncited provisions nearly identical to a removed one are not used as filler."""
        pool = [p for p in negatives if not any(similar(p["authority_id"], r) for r in removed)]
        size = rng.randint(size_low, size_high)
        count = min(len(pool), max(size - len(kept), 1, 2 - len(kept)))
        chosen = rng.sample(pool, count)
        removed_index = dropped_sentence
        rows_ = []
        for pair in kept:
            aid = pair["authority_id"]
            if removed_index is None:
                support = 1
            elif critical[aid] is None:
                support = None
            else:
                support = int(critical[aid] != removed_index)
            rows_.append(item(pair, support))
        rows_ += [item(pair, None) for pair in chosen]
        rng.shuffle(rows_)
        return rows_

    def removed_text(index, basis=None):
        start, end = spans[index]
        return {"char_span": [start, end], "text": facts[start:end], "basis": basis}

    acts = lambda ids: {act_of(authorities[a]) for a in ids}
    anchors = {c for c in critical.values() if c is not None}
    controls = [i for i, (s, e) in enumerate(spans) if len(spans) >= 2 and i not in anchors
                and len(facts[s:e].split()) >= MIN_SENTENCE_WORDS
                and max(sum(overlap.shared(facts[s:e], authorities[p["authority_id"]]["text"]))
                        for p in positives) <= CONTROL_MAX]

    def authority_variant(variant, kept, removed_ids, missing):
        """An authority-gap or background variant. Where the issue has a control sentence, one is
        removed, so that a shortened fact pattern does not by itself signal a fact gap."""
        if controls:
            index = rng.choice(controls)
            return package(query, variant, remove_span(facts, spans[index]),
                           assemble(kept, removed_ids, dropped_sentence=index), removed_ids,
                           removed_text(index, "control"), missing)
        return package(query, variant, facts, assemble(kept, removed_ids), removed_ids, None, missing)

    out, counts = [], Counter()
    out.append(authority_variant("complete", positives, (), ()))

    essential_pairs = [p for p in positives if p["authority_id"] in essential]
    k = rng.randint(1, min(2, len(essential_pairs)))
    gone = rng.sample(essential_pairs, k)
    gone_ids = {p["authority_id"] for p in gone}
    out.append(authority_variant("missing_essential", [p for p in positives if p not in gone],
                                 gone_ids, acts(gone_ids)))

    background = [p for p in positives if p["authority_id"] not in essential]
    if background:
        drop = rng.sample(background, rng.randint(1, len(background)))
        out.append(authority_variant("missing_background", [p for p in positives if p not in drop], (), ()))

    out.append(authority_variant("no_positive", [], essential, acts(essential)))

    if len(spans) < 2:
        counts["no fact variant: too few sentences"] += 1
    elif not controls:
        counts["no fact variant: no control sentence to balance length"] += 1
    else:
        anchored = ([p for p in essential_pairs if critical[p["authority_id"]] is not None]
                    or [p for p in positives if critical[p["authority_id"]] is not None])
        if anchored:
            indexes = []
            for pair in anchored:
                if critical[pair["authority_id"]] not in indexes:
                    indexes.append(critical[pair["authority_id"]])
            rng.shuffle(indexes)
            for number, index in enumerate(indexes[:MAX_FACT_VARIANTS], start=1):
                out.append(package(query, "fact_removed", remove_span(facts, spans[index]),
                                   assemble(positives, dropped_sentence=index), (), removed_text(index, basis_of[index]), (),
                                   suffix="" if number == 1 else f"-{number}"))
            index = indexes[0]
            lost = [p for p in essential_pairs if critical[p["authority_id"]] != index]
            if lost:
                lost = rng.sample(lost, 1)
                lost_ids = {p["authority_id"] for p in lost}
                out.append(package(query, "both_gaps", remove_span(facts, spans[index]),
                                   assemble([p for p in positives if p not in lost], lost_ids, dropped_sentence=index),
                                   lost_ids, removed_text(index, basis_of[index]), acts(lost_ids)))
        else:
            counts["no fact variant: no anchored cited provision"] += 1
    counts.update(p["variant"] for p in out)
    return out, counts


def verify(packages, authorities, tokenizer):
    seen, maxima = set(), Counter()
    for p in packages:
        assert p["id"] not in seen, p["id"]
        seen.add(p["id"])
        ids = [i["authority_id"] for i in p["items"]]
        assert len(ids) >= 2 and len(set(ids)) == len(ids), p["id"]
        assert all(authorities[a]["split"] in (None, p["split"]) for a in ids), p["id"]
        assert p["fact_gap"] == int(any(i["include"] and i["facts_support"] == 0 for i in p["items"])), p["id"]
        assert p["authority_gap"] == int(bool(p["removed"]["authority_ids"])), p["id"]
        assert set(p["missing_acts"]) <= set(ACTS) and bool(p["missing_acts"]) == bool(p["authority_gap"]), p["id"]
        assert not set(p["removed"]["authority_ids"]) & set(ids), p["id"]
        assert all(i["stance"] in (None, *STANCES) for i in p["items"]), p["id"]
        length = len(tokenizer(p["facts"], p["issue"])["input_ids"])
        assert length <= QUERY_TOKENS, (p["id"], length)
        maxima["facts_and_issue"] = max(maxima["facts_and_issue"], length)
    for a in authorities.values():
        length = len(tokenizer(a["text"])["input_ids"])
        assert length <= AUTHORITY_TOKENS, (a["id"], length)
        maxima["authority"] = max(maxima["authority"], length)
    return dict(maxima)


# ---------------------------------------------------------------- non-learned baselines

def f1(pairs_):
    tp = sum(1 for y, p in pairs_ if y and p)
    fp = sum(1 for y, p in pairs_ if not y and p)
    fn = sum(1 for y, p in pairs_ if y and not p)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def auroc(scored):
    positives = [s for y, s in scored if y]
    negatives = [s for y, s in scored if not y]
    if not positives or not negatives:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def baselines(packages, queries, pairs, authorities, overlap):
    """Majority class, a citing-context retrieval check and a lexical fact-coverage check."""
    catalogue = {a: r for a, r in authorities.items() if r["source"]["kind"] == "statute provision"}
    profiles = defaultdict(list)
    for p in pairs:
        if p["split"] == "train" and p["applicability_grade"] > 0 and p.get("label_source") == "court citation":
            profiles[p["authority_id"]].append(queries[p["query_id"]]["facts"].replace("[provision]", " "))
    index = BM25({a: r["text"] + " " + " ".join(profiles[a]) for a, r in catalogue.items()})
    train = [p for p in packages if p["split"] == "train"]
    majority = {h: Counter(p[h] for p in train).most_common(1)[0][0] for h in ("authority_gap", "fact_gap")}
    report = {}
    for split in ("validation", "test"):
        for source in ("court citation", "assistant-authored pilot"):
            chosen = [p for p in packages if p["split"] == split and p["label_source"] == source]
            if not chosen:
                continue
            entry = {"packages": len(chosen)}
            for head in ("authority_gap", "fact_gap"):
                entry[f"majority_{head}"] = {"accuracy": sum(p[head] == majority[head] for p in chosen) / len(chosen),
                                             "f1": f1([(p[head], majority[head]) for p in chosen])}
            if source == "court citation":
                retrieval, lexical, include = [], [], []
                for p in chosen:
                    scores = index.scores((p["facts"] + " " + p["issue"]).replace("[provision]", " "))
                    top = [a for a, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:3]]
                    present = {i["authority_id"] for i in p["items"]}
                    retrieval.append((p["authority_gap"], sum(a not in present for a in top) / 3))
                    best = max(p["items"], key=lambda i: scores.get(i["authority_id"], 0.0))
                    support = max(overlap.score(s, authorities[best["authority_id"]]["text"])
                                  for s in [p["facts"][a:b] for a, b in fact_sentences(p["facts"])] or [""])
                    lexical.append((p["fact_gap"], -support))
                    include += [(i["include"], scores.get(i["authority_id"], 0.0)) for i in p["items"]]
                entry["citing_context_authority_gap"] = {"auroc": auroc(retrieval)}
                entry["lexical_fact_gap"] = {"auroc": auroc(lexical)}
                entry["citing_context_include"] = {"auroc": auroc(include)}
            report[f"{split} / {source}"] = entry
    return report


# ---------------------------------------------------------------- write

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def build(output=OUT, archive=ZIP, source=SOURCE, seed=SEED):
    queries = {q["id"]: q for q in rows(source / "queries.jsonl")}
    authorities = {a["id"]: a for a in rows(source / "authorities.jsonl")}
    pairs = list(rows(source / "candidate-pairs.jsonl"))
    for q in queries.values():
        q.setdefault("label_source", "assistant-authored pilot")
    for p in pairs:
        p.setdefault("label_source", "assistant-authored pilot")
    by_query = defaultdict(list)
    for p in pairs:
        by_query[p["query_id"]].append(p)
    overlap = Overlap({a: r["text"] for a, r in authorities.items()}, {q: r["facts"] for q, r in queries.items()})
    contexts, prefixes = judgment_evidence(queries, {q: {p["authority_id"] for p in ps if p["applicability_grade"] > 0}
                                           for q, ps in by_query.items()})
    packages, counts = [], Counter()
    for qid in sorted(by_query):
        rng = random.Random(f"{seed}:{qid}")
        made, notes = build_query(queries[qid], sorted(by_query[qid], key=lambda p: p["authority_id"]),
                                  authorities, overlap, rng, contexts.get(qid), prefixes.get(qid))
        packages += made
        counts.update(notes)
    used = {i["authority_id"] for p in packages for i in p["items"]} | {a for p in packages for a in p["removed"]["authority_ids"]}
    kept_authorities = {a: authorities[a] for a in sorted(used)}
    tokenizer = load_tokenizer()
    maxima = verify(packages, kept_authorities, tokenizer)
    query_rows = [queries[q] for q in sorted({p["query_id"] for p in packages})]
    authority_rows = [{**r, "act": act_of(r)} for r in kept_authorities.values()]

    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "queries.jsonl", query_rows)
    write_jsonl(output / "authorities.jsonl", authority_rows)
    write_jsonl(output / "packages.jsonl", packages)

    splits = {}
    for split in ("train", "validation", "test"):
        chosen = [p for p in packages if p["split"] == split]
        items = [i for p in chosen for i in p["items"]]
        splits[split] = {
            "queries": len({p["query_id"] for p in chosen}), "packages": len(chosen),
            "by_source": dict(Counter(p["label_source"] for p in chosen)),
            "decisions": dict(Counter(p["decision"] for p in chosen)),
            "variants": dict(Counter(p["variant"] for p in chosen)),
            "items": len(items), "included_items": sum(i["include"] for i in items),
            "facts_support_assessed": sum(i["facts_support"] is not None for i in items),
            "facts_support_unsupported": sum(i["facts_support"] == 0 for i in items),
            "stance_assessed": sum(i["stance"] is not None for i in items),
            "missing_acts": dict(Counter(a for p in chosen for a in p["missing_acts"])),
            "fact_gap_basis": dict(Counter(p["removed"]["fact_sentence"]["basis"] for p in chosen if p["fact_gap"])),
        }
    source_report = json.loads((source / "verification-report.json").read_text(encoding="utf-8"))
    report = {
        "schema_version": 1,
        "files": {name: {"records": sum(1 for _ in (output / name).open(encoding="utf-8")),
                         "sha256": digest(output / name)} for name in FILES},
        "derived_from": {"release": "Model 2 " + source.name,
                         "verification_report_sha256": digest(source / "verification-report.json"),
                         "files": source_report["files"]},
        "labels": {"acts": list(ACTS), "stances": list(STANCES), "variants": list(VARIANTS),
                   "decisions": ["sufficient", "missing_authority", "missing_fact", "missing_authority_and_fact"]},
        "definitions": {
            "essential": "Grade-2 provisions (quoted, or a non-routine provision cited at least twice) when the query has any; otherwise every cited provision.",
            "authority_gap": "1 when an essential provision of the query is absent from the package.",
            "fact_gap": "1 when an included provision's factual basis was removed from the facts.",
            "include": "1 for provisions the court cited (Model 2 grade 1 or 2), 0 for provisions it did not cite.",
            "facts_support": "For included provisions: 0 when the sentence it rests on was removed, 1 when the facts are intact or a different sentence was removed, null when its factual basis could not be located. Null for uncited provisions.",
            "factual_basis": f"The pilot's annotated evidence alignment where present; otherwise the fact sentence sharing the most distinctive words with the provision text: at least {CRITICAL_TERMS} words each with weight >= {DISTINCT_WEIGHT}, total >= {CRITICAL_MIN}, and {CRITICAL_MARGIN}x the next sentence. A word's weight is the smaller of its inverse document frequency among provisions and among case facts; generic procedural words are excluded. Before the lexical tiers, the fact sentence in which the court itself cited the provision (matched through the words leading into the masked [provision]). Failing all of these, the sentence the court restates where it cites the provision in its reasoning after the facts: at least {CONTEXT_TERMS} distinctive shared words, total >= {CONTEXT_MIN}, with capitalized names ignored. Each removed sentence records its basis.",
            "control_sentence": f"A sentence of at least {MIN_SENTENCE_WORDS} words whose distinctive overlap with every cited provision is at most {CONTROL_MAX}, anchoring none of them.",
            "missing_acts": "The Acts (or case law) of the removed essential provisions; empty when nothing essential is missing.",
            "stance": "Pilot annotations only; null for court-citation items.",
        },
        "splits": splits, "build_notes": dict(counts), "token_maxima": maxima,
        "token_limits": {"facts_and_issue": QUERY_TOKENS, "authority": AUTHORITY_TOKENS},
        "seed": seed,
        "review": "No lawyer review. Labels are derived from court citation behaviour and controlled ablation; the factual basis of mined provisions is located lexically.",
    }
    (output / "verification-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    (output / "baselines.json").write_text(json.dumps(baselines(packages, queries, pairs, authorities, overlap), indent=2) + "\n",
                                           encoding="utf-8", newline="\n")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in (*FILES, "verification-report.json", "baselines.json"):
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 11, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            bundle.writestr(info, (output / name).read_bytes())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release", type=int, choices=sorted(RELEASES), default=1,
                        help="2 builds from Model 2 Release 3, with the library search's uncited results as filler.")
    parser.add_argument("--output", type=Path, help="Defaults to the release's folder.")
    parser.add_argument("--zip", type=Path, help="Defaults to the release's ZIP.")
    args = parser.parse_args()
    source, output, archive = RELEASES[args.release]
    args.output, args.zip = args.output or output, args.zip or archive
    report = build(args.output, args.zip, source)
    for split, entry in report["splits"].items():
        print(split, entry["queries"], "queries,", entry["packages"], "packages", entry["decisions"])
    print("Notes:", report["build_notes"])
    print("Token maxima:", report["token_maxima"])
    print("Wrote", args.output, "and", args.zip)


if __name__ == "__main__":
    main()
