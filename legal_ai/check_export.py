"""Check a Model 3 inference export offline without replacing the active gate."""
import argparse
import json
from pathlib import Path

import torch

from .library import Authority
from .models.common import BundleError
from .models.model3 import SufficiencyGate


def check_export(folder):
    folder = Path(folder)
    missing = [name for name in ("model.json", "model.safetensors") if not (folder / name).is_file()]
    if not (folder / "Tokenizer").is_dir():
        missing.append("Tokenizer")
    if missing:
        raise BundleError(f"Incomplete export in {folder}. Missing {', '.join(missing)}")
    gate = SufficiencyGate(folder, run_on=torch.device("cpu"))
    for name in ("authority_gap", "fact_gap", "include", "unsupported"):
        value = gate.thresholds.get(name)
        if type(value) not in (float, int) or not 0 <= value <= 1:
            raise BundleError(f"Invalid threshold for {name}")
    passages = [Authority(f"sample-{i}", "crpc", "section", str(i), f"Sample {i}",
                          f"Synthetic passage number {i}.", None, None, None) for i in (1, 2)]
    result = gate.assess("The parties dispute the record.", "The record supports the claim.", passages)
    json.dumps(result, allow_nan=False)
    return {"folder": str(folder), "cpu_inference": "passed", "deployed_check": gate.deployed_check,
            "advisory": not gate.reliable}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(check_export(args.folder), indent=2))
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
