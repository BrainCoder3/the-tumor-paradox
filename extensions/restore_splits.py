"""Recreate the exact supplementary native split using the locally prepared inventory."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from peer_protocol_split import (
    FOLDS,
    ROOT,
    inventory,
    preserve_bytes,
    require,
    write_manifests,
)


def restore(manifest, output):
    patients, slices, digest = inventory(manifest)
    evidence = json.loads((output / "split_summary.json").read_text(encoding="utf-8"))
    require(digest == evidence["metadata_sha256"], "Unexpected inventory.")
    codes = (ROOT / "protocol_folds.txt").read_text(encoding="ascii").strip()
    require(
        len(codes) == len(patients) and set(codes) == set("012345"),
        "Invalid fold plan.",
    )
    ordered = patients.sort_values("patient_id")["patient_id"]
    assignments = pd.Series(list(codes), index=ordered)
    split = assignments.map(lambda code: "test" if code == "0" else "development")
    folds = assignments[assignments != "0"].map(lambda code: FOLDS[int(code) - 1])
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        result = write_manifests(tmp, patients, slices, split, folds, lock_counts=True)
        require(
            result["manifest_sha256"] == evidence["manifest_sha256"],
            "Split digest mismatch.",
        )
        for name in result["manifest_sha256"]:
            preserve_bytes(output / name, (tmp / name).read_bytes())
    print("Restored three verified manifests for 186 development and 47 test patients.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "data/prepared/manifest.csv"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runs/peer_protocol/splits"
    )
    args = parser.parse_args()
    restore(args.manifest, args.output)
