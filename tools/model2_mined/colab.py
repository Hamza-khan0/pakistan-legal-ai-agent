"""Write the portable Colab copy of the Model 2 notebook with the release ZIP embedded.

The copy matches the repository notebook except for a note in the first cell and a provisioning
block in the dataset cell, which saves the verified ZIP to the configured Drive path when missing.
"""
import argparse
import base64
import json
from hashlib import sha256
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO / "models" / "model_2" / "Model 2 - Legal Applicability Reranker.ipynb"
ZIP = REPO / "data" / "Model 2 Training Data" / "model2-release-3.zip"
# Kept beside the earlier releases' copies rather than replacing them.
OUTPUT = REPO / "data" / "Model 2 Training Data" / "Colab" / "Model 2 - Legal Applicability Reranker (Release 3).ipynb"

NOTE = ("\n\nThis Colab copy embeds the release ZIP. After you authorize Drive, it places the ZIP at the "
        "configured path on first run if it is missing.")
PROVISION = '''# Provision the verified dataset on the first run when the mounted Drive has no copy.
import base64

def provision_release(target, encoded):
    payload = base64.b64decode(encoded, validate=True)
    if hashlib.sha256(payload).hexdigest() != RELEASE_ZIP_SHA256:
        raise ValueError("Embedded release ZIP failed its checksum.")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.partial")
    try:
        with temporary.open("xb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        if not target.exists():
            os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)

RELEASE_ZIP_SHA256 = @DIGEST@
RELEASE_BASE64 = (
@PAYLOAD@
)

'''
LOAD = "DATASET, CATALOGUE, BASELINES, DATA_FINGERPRINT = read_release(DATA)"
PROVISION_CALL = '''if IN_COLAB and not DATA.exists():
    provision_release(DATA, RELEASE_BASE64)
    print("Verified dataset saved to", DATA)
'''


def set_source(cell, text):
    lines = text.split("\n")
    cell["source"] = [line + "\n" for line in lines[:-1]] + [lines[-1]]


def build(notebook=NOTEBOOK, archive=ZIP, output=OUTPUT):
    nb = json.loads(notebook.read_text(encoding="utf-8"))
    data = archive.read_bytes()
    encoded = base64.b64encode(data).decode("ascii")
    payload = "\n".join(f"    {encoded[i:i + 100]!r}" for i in range(0, len(encoded), 100))
    cells = nb["cells"]
    set_source(cells[0], "".join(cells[0]["source"]) + NOTE)
    dataset_cell = next(c for c in cells if LOAD in "".join(c["source"]))
    source = "".join(dataset_cell["source"])
    assert source.count(LOAD) == 1
    source = source.replace(LOAD, PROVISION_CALL + LOAD)
    set_source(dataset_cell, PROVISION.replace("@DIGEST@", repr(sha256(data).hexdigest())).replace("@PAYLOAD@", payload) + source)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=ZIP)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print("Wrote", build(archive=args.zip, output=args.output))


if __name__ == "__main__":
    main()
