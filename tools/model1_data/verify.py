"""Use the actual notebook loader and both WordPiece vocabularies on the complete release."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import requests
from transformers import BertTokenizerFast

from .build import HEADS, ROOT
from .collect import ONLINE


def verify():
    p = ROOT/"Release 1"/"training.json"
    nb = next(Path("models/model_1").glob("*.ipynb"))
    cells = ["".join(c["source"]) for c in json.loads(nb.read_text(encoding="utf8"))["cells"]]
    loader = next(c for c in cells if "raw = DATA.read_bytes()" in c)
    # Only validation runs here. Keep the production mode and ingestion code; select CPU.
    loader = loader.replace('torch.device("cpu" if MODE == "smoke" else "cuda")','torch.device("cpu")')
    ns = {"DATA":p,"MODE":"train","BACKBONE":"bert"}
    exec(compile(loader,str(nb),"exec"),ns)
    exec(compile(next(c for c in cells if "def batchify(" in c),str(nb),"exec"),ns)
    data = ns["bundle"]
    rows = data["records"]
    counts, by_court, types = Counter(), Counter(), Counter()
    family = {}
    positive = defaultdict(Counter)
    negative = defaultdict(Counter)
    for r in rows:
        counts[r["split"]+" / "+r["origin"]] += 1
        if r["origin"]=="organic":
            by_court[r["source"]["court"]] += 1
        types[r["variant"]] += 1
        assert r["origin"]=="organic" or r["split"]=="train"
        assert family.setdefault(r["facts"].casefold(),r["family_id"])==r["family_id"]
        assert r["source"] and r["lawyer_reviewed"] is False
        for h in HEADS:
            positive[r["split"]][h] += bool(r["labels"][h]["positive"])
            negative[r["split"]][h] += bool(r["labels"][h]["negative"])
    lengths = {}
    for repo in ["google-bert/bert-base-uncased","distilbert/distilbert-base-uncased"]:
        vocab = ONLINE/(repo.split("/")[0]+"-vocab.txt")
        if not vocab.exists():
            res = requests.get(f"https://huggingface.co/{repo}/resolve/main/vocab.txt",timeout=30)
            res.raise_for_status()
            vocab.write_bytes(res.content)
        tok = BertTokenizerFast(vocab_file=str(vocab))
        assert len(tok)==30522
        peak = [0,0]
        for records in ns["splits"].values():
            for i in range(0,len(records),32):
                f,c,_ = ns["batchify"](records[i:i+32],tok)
                for j,b in enumerate((f,c)):
                    peak[j] = max(peak[j],b["input_ids"].shape[1])
        lengths[repo]=peak
    report = dict(records=len(rows),families=len(set(family.values())),counts=counts,
                  source_courts=by_court,variants=types,records_with_positive_targets=positive,
                  records_with_negative_targets=negative,max_fact_context_tokens=lengths,
                  catalog_sizes={h:len(data["label_catalog"][h]) for h in HEADS},
                  unknown_objectives=sum(r["context"]["objective"] is None for r in rows),
                  sha256=sha256(p.read_bytes()).hexdigest())
    (p.parent/"Verification report.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    verify()
