"""Sentence splitting and fitting case facts into a model's token limit."""
import re

WORD = re.compile(r"[a-z0-9]+")
# Abbreviations common in Pakistani pleadings and judgments that end in a full stop mid-sentence.
# Titles and reference words never end a sentence; other abbreviations do when a capital follows.
TITLES = {"no", "nos", "s", "ss", "art", "arts", "mr", "mrs", "ms", "dr", "rs", "vs", "v", "sr", "jr", "st",
          "cl", "para", "paras", "p", "pp", "sub", "r", "o", "cj", "hcj", "messrs", "m/s"}
ABBREVIATIONS = TITLES | {"u", "co", "ltd", "pvt", "govt", "dept", "i.e", "e.g", "etc", "viz", "w", "d", "c", "m", "j"}
BOUNDARY = re.compile(r"[.?!][\"'”’)\]]*\s+|\n\s*\n")


def words(text):
    return WORD.findall(text.lower())


def sentences(text):
    """The text's sentences as (start, end) character spans, whitespace trimmed."""
    spans, start = [], 0
    for match in BOUNDARY.finditer(text):
        end = match.end()
        before = text[start:match.start() + 1]
        last = re.search(r"([A-Za-z.]+)[.?!]$", before.strip())
        following = text[end:end + 1]
        word = last.group(1).lower().rstrip(".") if last else ""
        if word in TITLES and "\n\n" not in match.group(0):
            continue
        if word in ABBREVIATIONS and following and not following.isupper():
            continue
        if text[start:end].strip():
            spans.append(_trim(text, start, end))
        start = end
    if text[start:].strip():
        spans.append(_trim(text, start, len(text)))
    return spans


def _trim(text, start, end):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def token_count(tokenizer, first, second=None):
    return len(tokenizer(first, second, truncation=False)["input_ids"]) if second is not None \
        else len(tokenizer(first, truncation=False)["input_ids"])


def fit_facts(tokenizer, facts, issue, limit, focus=""):
    """Facts that fit with the issue into `limit` tokens.

    When the whole account fits it is returned unchanged. Otherwise sentences are kept in their
    original order, most relevant to the issue (and `focus` words) first, until the limit is reached.
    Returns the text and the omitted sentences, so nothing is dropped silently."""
    if token_count(tokenizer, facts, issue) <= limit:
        return facts, []
    spans = sentences(facts)
    target = set(words(issue + " " + focus))
    budget = limit - token_count(tokenizer, "", issue)
    scored = []
    for index, (start, end) in enumerate(spans):
        sentence_words = words(facts[start:end])
        overlap = len(target.intersection(sentence_words)) / (1 + len(set(sentence_words)) ** 0.5)
        # The opening sentence usually states who the parties are and what is sought.
        scored.append((overlap + (0.5 if index == 0 else 0.0), index))
    chosen = set()
    for _, index in sorted(scored, key=lambda pair: (-pair[0], pair[1])):
        trial = sorted(chosen | {index})
        text = " ".join(facts[spans[i][0]:spans[i][1]] for i in trial)
        if token_count(tokenizer, text) - 1 <= budget:   # the issue pair shares one [CLS]
            chosen.add(index)
    if not chosen:
        raise ValueError("No single sentence of the facts fits the model's input limit with this issue.")
    kept = sorted(chosen)
    text = " ".join(facts[spans[i][0]:spans[i][1]] for i in kept)
    while token_count(tokenizer, text, issue) > limit and len(kept) > 1:
        kept.pop(min(range(len(kept)), key=lambda k: scored[kept[k]][0]))
        text = " ".join(facts[spans[i][0]:spans[i][1]] for i in kept)
    omitted = [facts[s:e] for i, (s, e) in enumerate(spans) if i not in kept]
    return text, omitted


def windows(tokenizer, facts, limit):
    """Consecutive runs of sentences, each within `limit` tokens, covering the whole account."""
    if token_count(tokenizer, facts) <= limit:
        return [facts]
    out, current = [], []
    for start, end in sentences(facts):
        sentence = facts[start:end]
        trial = " ".join(current + [sentence])
        if current and token_count(tokenizer, trial) > limit:
            out.append(" ".join(current))
            current = [sentence]
        else:
            current.append(sentence)
        if token_count(tokenizer, " ".join(current)) > limit:
            raise ValueError(f"A single sentence of the facts exceeds {limit} tokens: {sentence[:80]}…")
    if current:
        out.append(" ".join(current))
    return out
