"""Check the released experiments from a public checkout or a separate run archive."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "extensions"


def run(*args, cwd=ROOT):
    print(f"\n> {' '.join(str(arg) for arg in args)}", flush=True)
    subprocess.run(args, cwd=cwd, check=True, env={**os.environ, "PYTHONUTF8": "1"})


def same_aggregate(observed, published):
    """Compare parsed JSON, ignoring platform-specific newlines and whitespace."""
    if json.loads(observed.read_bytes()) != json.loads(published.read_bytes()):
        raise ValueError(f"Recomputed aggregate differs from {published.name}.")


def replay(archive, tmp):
    runs = archive / "runs"
    prepared = archive / "data/prepared"
    python = (sys.executable, "-B")
    run(*python, ROOT / "scripts/check_submission.py", "--archive", archive, "--paired")
    run(
        *python,
        EXT / "verify_results.py",
        "--prepared",
        prepared,
        "--run",
        runs / "final",
    )
    run(
        *python,
        EXT / "verify_progressive.py",
        "--prepared",
        prepared,
        "--run",
        runs / "progressive",
        "--compare",
        runs / "transfer",
    )
    same_aggregate(runs / "progressive/metrics.json", EXT / "progressive_results.json")
    run(
        *python,
        EXT / "verify_enhancements.py",
        "--archive",
        archive,
        "--output",
        tmp / "enhancements.json",
    )
    same_aggregate(tmp / "enhancements.json", runs / "enhancements/audit.json")
    run(
        *python,
        EXT / "verify_controls.py",
        "--archive",
        archive,
        "--output",
        tmp / "controls.json",
    )
    controls = json.loads((tmp / "controls.json").read_bytes())
    expected = json.loads((EXT / "controls_replay.json").read_bytes())
    # Each replay checks its own numerical tolerance. The maximum observed error
    # varies with the CPU kernels, so compare the labels, scores and identities.
    for replay in (controls, expected):
        for group in ("context", "transfer", "regularization"):
            for result in replay[group].values():
                for split in ("validation", "test"):
                    result[split].pop("max_probability_error", None)
    if controls != expected:
        raise ValueError("The control results differ from the archived run.")
    run(
        *python,
        EXT / "verify_report_73.py",
        "--archive",
        archive,
        "--output",
        tmp / "tables.json",
    )
    supplied = EXT / "report/results_73.json"
    same_aggregate(tmp / "tables.json", supplied)
    print(
        "Appendix D matches the published aggregate. SHA-256:",
        hashlib.sha256(supplied.read_bytes()).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        help="Replay with the original private experimental workspace.",
    )
    parser.add_argument(
        "--native",
        action="store_true",
        help="Also replay native checkpoints using the reference source and external cache.",
    )
    parser.add_argument(
        "--maps", type=Path, help="Optional temporary PyTorch reference heatmaps."
    )
    args = parser.parse_args()
    if args.native and not args.archive:
        parser.error("--native requires --archive.")
    if not __debug__:
        parser.error("Run without Python optimization so all checks execute.")
    if not shutil.which("node"):
        parser.error("Install Node.js 22 or newer to check the browser classifiers.")
    python = (sys.executable, "-B")
    run(*python, "-m", "unittest", "discover", "-s", "scripts", "-p", "test_*.py", "-v")
    run(*python, "scripts/smoke_check.py")
    maps = [args.maps.resolve()] if args.maps else []
    run("node", "web/engine/check.mjs", *maps)
    run("node", "web/engine/check-comparison.mjs")
    if args.archive:
        with TemporaryDirectory() as directory:
            replay(args.archive.resolve(), Path(directory))
        if args.native:
            run(
                *python,
                EXT / "verify_native_checkpoints.py",
                "--root",
                args.archive.resolve(),
            )
    print(
        "PASS  "
        + ("Archive replay and public checks" if args.archive else "Public checks only")
    )


if __name__ == "__main__":
    main()
