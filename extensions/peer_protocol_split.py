"""Reconstruct the published peer's patient-disjoint development/test and fold allocations.

Only the existing slice manifest and the reviewed splitting notebook are needed.
The historical patient/slice manifest digests establish exact identity if matched.
"""

import argparse
import ast
import hashlib
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path
from time import perf_counter

# Limit numerical library workers before importing the solver.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "upstream_reference"
NOTEBOOK = REFERENCE / "notbooks/03_dataset_splitting.ipynb"
COMMIT = "d5f78fa23fb979fa6ba0c45da445d6675b79c539"
SEED = 42
CLASSES = ("meningioma", "glioma", "pituitary tumor")
PARTITIONS_A = ("development", "test")
FOLDS = tuple(f"fold_{i}" for i in range(1, 6))
TEST_PATIENT_COUNTS = (17, 18, 12)
TEST_SLICE_COUNTS = (143, 288, 188)
FOLD_PATIENT_COUNTS = np.asarray([(13, 15, 10)] + [(13, 14, 10)] * 4)
FOLD_SLICE_COUNTS = np.asarray(
    [(116, 233, 151), (112, 227, 147), (113, 226, 148), (112, 226, 148), (112, 226, 148)]
)
PUBLISHED_HASHES = {
    "metadata": "606c8ed89cacfa38875811dba31d056bbd1c3a0a2bfeefdac646b9296361096a",
    "patient_manifest": "d2799b068c8793943c3d96b0da6fdda1a2c705a4e00df0f0d8bee7b16844c495",
    "slice_manifest": "6866c3153cc1dc122299ea04aebe6930431ff066494740375a67a253858b06bb",
    "accepted_candidate": "92bd4cd317d236e8518124730d1066b4d063d4f6486aad3ac80cf82060a71b7f",
}
SMALL_IDS = {*range(955, 958), *range(1070, 1077), *range(1203, 1208)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_bytes(frame):
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def save_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def preserve_bytes(path, payload):
    if path.exists():
        require(path.read_bytes() == payload, f"Existing Stage A evidence differs: {path}")
    else:
        path.write_bytes(payload)


def inventory(manifest):
    local = pd.read_csv(manifest, dtype={"patient_id": "string"}).sort_values("index")
    require(
        local["index"].tolist() == list(range(3064)),
        "The local manifest must contain the complete slice series.",
    )
    require(
        local["slice_id"].tolist() == list(range(1, 3065)),
        "The slice IDs differ from the reference inventory.",
    )
    require(
        local["patient_id"].notna().all() and local["patient_id"].ne("").all(),
        "The inventory has invalid patient IDs.",
    )
    local = local[["index", "slice_id", "patient_id", "label"]].copy()
    local["tumor_class"] = local["label"].map(dict(enumerate(CLASSES)))
    require(local["tumor_class"].notna().all(), "Unknown class labels.")
    require(
        local.groupby("patient_id")["label"].nunique().eq(1).all(), "Inconsistent patient labels."
    )

    def relative_path(slice_id):
        lower = 1 + 766 * ((slice_id - 1) // 766)
        return f"Data/raw/chang/brainTumorDataPublic_{lower}-{lower + 765}/{slice_id}.mat"

    local["relative_path"] = local["slice_id"].map(relative_path)
    local["height"] = np.where(local["slice_id"].isin(SMALL_IDS), 256, 512)
    local["width"] = local["height"]
    local["native_dimensions"] = local["height"].astype(str) + " × " + local["width"].astype(str)
    slices = local.sort_values("relative_path").reset_index(drop=True)
    patients = slices.groupby("patient_id", sort=True, as_index=False).agg(
        tumor_class=("tumor_class", "first"), slice_count=("relative_path", "size")
    )
    require(
        patients["tumor_class"].value_counts().reindex(CLASSES).tolist() == [82, 89, 62],
        "Patient inventory counts differ from the original report.",
    )
    require(
        slices["tumor_class"].value_counts().reindex(CLASSES).tolist() == [708, 1426, 930],
        "Slice inventory counts differ from the original report.",
    )
    require(
        slices.loc[slices["height"].eq(256), "patient_id"].unique().tolist() == ["108931"],
        "The reference's smaller-image patient has a different identity.",
    )
    metadata = slices[["relative_path", "patient_id", "tumor_class", "height", "width"]]
    digest = sha256(csv_bytes(metadata))
    require(digest == PUBLISHED_HASHES["metadata"], f"Reference metadata hash mismatch: {digest}")
    return patients, slices, digest


def exact_stage_a(patients):
    """Solve the published Stage A optimal tie problem by separable integer DP."""
    ordered = patients.sort_values("patient_id").reset_index(drop=True)
    costs = np.random.default_rng(SEED).permutation(2 * len(ordered)).reshape(-1, 2) + 1
    total_cost = int(costs[:, 0].sum())
    solution_count = 1
    test_indices = set()
    for label, (target_n, target_slices) in enumerate(zip(TEST_PATIENT_COUNTS, TEST_SLICE_COUNTS)):
        groups = defaultdict(list)
        for index in ordered.index[ordered["tumor_class"].eq(CLASSES[label])]:
            groups[int(ordered.loc[index, "slice_count"])].append(
                (index, int(costs[index, 1] - costs[index, 0]))
            )
        # For interchangeable patients, the notebook requires nondecreasing partition indices.
        # Consequently a group of identical slice counts contributes a suffix of k test patients.
        states = {(0, 0): (0, 1, ())}
        for slice_count, group in groups.items():
            options = [(0, ())]
            delta, indices = 0, []
            for index, difference in reversed(group):
                delta += difference
                indices.append(index)
                options.append((delta, tuple(indices)))
            next_states = {}
            for (count, slices), (value, multiplicity, selected) in states.items():
                for k, (difference, added) in enumerate(options):
                    key = (count + k, slices + slice_count * k)
                    if key[0] > target_n or key[1] > target_slices:
                        continue
                    score = value + difference
                    previous = next_states.get(key)
                    if previous is None or score < previous[0]:
                        next_states[key] = (score, multiplicity, selected + added)
                    elif score == previous[0]:
                        next_states[key] = (score, previous[1] + multiplicity, previous[2])
            states = next_states
        value, multiplicity, indices = states[(target_n, target_slices)]
        total_cost += value
        solution_count *= multiplicity
        test_indices.update(indices)
    require(
        total_cost == 45941 and solution_count == 1,
        f"Published Stage A tie objective is not uniquely recovered (cost={total_cost}, count={solution_count}).",
    )
    allocation = pd.Series(
        np.where(ordered.index.isin(test_indices), "test", "development"),
        index=pd.Index(ordered["patient_id"], name="patient_id"),
        name="partition",
    )
    require(
        allocation.loc["108931"] == "test",
        "The smaller-image patient must be in the original test group.",
    )
    return allocation, {
        "unique_optimal_allocations": solution_count,
        "verified_tie_objective": total_cost,
        "published_tie_objective": 45941,
        "exact_membership_proven_from_published_counts_and_unique_cost": True,
    }


def counts_stage_b(development, threads):
    """Find a reconstruction with all published fold counts and the recorded tie score."""
    ordered = development.sort_values("patient_id").reset_index(drop=True)
    x = np.arange(len(ordered) * len(FOLDS)).reshape(len(ordered), len(FOLDS))
    coefficients, rows, cols, lower, upper = [], [], [], [], []

    def add(indices, weights, a, b):
        rows.extend([len(lower)] * len(indices))
        cols.extend(indices)
        coefficients.extend(weights)
        lower.append(a)
        upper.append(b)

    for variables in x:
        add(variables, np.ones(len(FOLDS)), 1, 1)
    for label, tumor_class in enumerate(CLASSES):
        class_indices = np.flatnonzero(ordered["tumor_class"].eq(tumor_class))
        weights = ordered.loc[class_indices, "slice_count"].to_numpy(dtype=int)
        for fold in range(len(FOLDS)):
            variables = x[class_indices, fold]
            add(
                variables,
                np.ones(len(variables)),
                FOLD_PATIENT_COUNTS[fold, label],
                FOLD_PATIENT_COUNTS[fold, label],
            )
            add(variables, weights, FOLD_SLICE_COUNTS[fold, label], FOLD_SLICE_COUNTS[fold, label])
    partition_indexes = np.arange(1, len(FOLDS) + 1)
    for group in ordered.groupby(["tumor_class", "slice_count"], sort=False).indices.values():
        for earlier, later in zip(group[:-1], group[1:]):
            add(
                np.concatenate((x[earlier], x[later])),
                np.concatenate((partition_indexes, -partition_indexes)),
                -np.inf,
                0,
            )

    tie_costs = np.random.default_rng(SEED).permutation(x.size) + 1
    base_rows = len(lower)
    add(x.ravel(), tie_costs, 51403, 51403)
    options = {
        "presolve": True,
        "mip_rel_gap": 0.0,
        "disp": False,
        "threads": threads,
        "time_limit": 60.0,
    }
    logs = []
    for use_tie in (True, False):
        row_count = len(lower) if use_tie else base_rows
        selected_rows = np.asarray(rows) < row_count
        matrix = coo_array(
            (
                np.asarray(coefficients)[selected_rows],
                (np.asarray(rows)[selected_rows], np.asarray(cols)[selected_rows]),
            ),
            shape=(row_count, x.size),
        ).tocsc()
        result = milp(
            np.zeros(x.size),
            integrality=np.ones(x.size, dtype=int),
            bounds=Bounds(np.zeros(x.size), np.ones(x.size)),
            constraints=LinearConstraint(matrix, lower[:row_count], upper[:row_count]),
            options=options,
        )
        logs.append(
            {
                "required_published_tie_cost": use_tie,
                "solver_status": int(result.status),
                "message": str(result.message),
            }
        )
        if result.x is None or not np.isfinite(result.x).all():
            continue
        rounded = np.rint(result.x).astype(int).reshape(x.shape)
        require(
            np.max(np.abs(result.x - rounded.ravel())) <= 1e-6 and np.all(rounded.sum(axis=1) == 1),
            "Fold reconstruction is not binary and exclusive.",
        )
        actual_cost = int(tie_costs @ rounded.ravel())
        require(
            not use_tie or actual_cost == 51403,
            "Fold candidate violates the recorded tie objective.",
        )
        return pd.Series(
            np.array(FOLDS)[rounded.argmax(axis=1)],
            index=pd.Index(ordered["patient_id"], name="patient_id"),
            name="partition",
        ), {
            "method": "Published class-by-fold integer counts with source symmetry and optional recorded tie cost",
            "tie_cost": actual_cost,
            "published_tie_cost": 51403,
            "solver_logs": logs,
        }
    raise RuntimeError("No feasible assignment found with the published fold counts.")


def notebook_solver(threads):
    """Load the reviewed optimizer definitions without running the notebook or any export cells."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {
        "np": np,
        "pd": pd,
        "milp": milp,
        "Bounds": Bounds,
        "LinearConstraint": LinearConstraint,
        "coo_array": coo_array,
        "perf_counter": perf_counter,
        "require": require,
        "display": lambda value: print(value, flush=True),
    }
    allowed = {
        "SEED",
        "STAGE_A",
        "STAGE_B",
        "CLASS_NAMES",
        "CLASSES",
        "TIME_LIMITS_SECONDS",
        "PRIORITIES",
        "SOLVER_OPTIONS",
        "PRESERVATION_PP",
        "CHECK_ROUNDOFF_PP",
        "OBJECTIVE_CHECK_PP",
        "BINARY_TOLERANCE",
    }
    code = ast.parse("".join(notebook["cells"][1]["source"]))
    nodes = [
        node
        for node in code.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in allowed
    ]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    require(
        set(namespace).issuperset(allowed), "Expected source notebook solver constants are missing."
    )
    namespace["SOLVER_OPTIONS"] = {**namespace["SOLVER_OPTIONS"], "threads": threads}
    for cell_index in (6, 7):
        source = "".join(notebook["cells"][cell_index]["source"])
        parsed = ast.parse(source)
        require(
            all(isinstance(node, ast.FunctionDef) for node in parsed.body),
            "Unexpected executable notebook content.",
        )
        exec(compile(parsed, str(NOTEBOOK), "exec"), namespace)
    return namespace


def write_manifests(output, patients, slices, stage_a, stage_b, lock_counts):
    patient_manifest = patients[["patient_id", "tumor_class", "slice_count"]].copy()
    patient_manifest["split"] = patient_manifest["patient_id"].map(stage_a)
    patient_manifest["fold"] = patient_manifest["patient_id"].map(stage_b).astype("string")
    require(
        patient_manifest.loc[patient_manifest["split"].eq("test"), "fold"].isna().all(),
        "Test has a fold assignment.",
    )
    require(
        patient_manifest.loc[patient_manifest["split"].eq("development"), "fold"].notna().all(),
        "Development fold missing.",
    )
    require(
        patient_manifest["split"].value_counts().to_dict() == {"development": 186, "test": 47},
        "Stage A count mismatch.",
    )
    require(
        patient_manifest["fold"].value_counts().to_dict() == dict(zip(FOLDS, (38, 37, 37, 37, 37))),
        "Fold sizes mismatch.",
    )
    dev = patient_manifest.loc[patient_manifest["split"].eq("development")]
    class_counts = (
        dev.groupby(["fold", "tumor_class"]).size().unstack().reindex(index=FOLDS, columns=CLASSES)
    )
    slice_counts = (
        dev.groupby(["fold", "tumor_class"])["slice_count"]
        .sum()
        .unstack()
        .reindex(index=FOLDS, columns=CLASSES)
    )
    published_counts_match = np.array_equal(class_counts, FOLD_PATIENT_COUNTS) and np.array_equal(
        slice_counts, FOLD_SLICE_COUNTS
    )
    if lock_counts:
        require(
            published_counts_match,
            "Published fold class/slice counts must match the reconstructed candidate.",
        )
    slice_manifest = slices[
        ["relative_path", "patient_id", "tumor_class", "native_dimensions"]
    ].merge(
        patient_manifest[["patient_id", "split", "fold"]],
        on="patient_id",
        how="left",
        validate="many_to_one",
    )
    local = (
        slices[["index", "slice_id", "patient_id", "label"]]
        .merge(
            patient_manifest[["patient_id", "split", "fold"]],
            on="patient_id",
            how="left",
            validate="many_to_one",
        )
        .sort_values("index")
    )
    outputs = {
        "patient_splits.csv": csv_bytes(patient_manifest.sort_values("patient_id")),
        "slice_splits.csv": csv_bytes(slice_manifest.sort_values("relative_path")),
        "local_manifest.csv": csv_bytes(local),
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, payload in outputs.items():
        (output / name).write_bytes(payload)
    hashes = {name: sha256(payload) for name, payload in outputs.items()}
    exact = (
        hashes["patient_splits.csv"] == PUBLISHED_HASHES["patient_manifest"]
        and hashes["slice_splits.csv"] == PUBLISHED_HASHES["slice_manifest"]
    )
    return {
        "published_fold_counts_match": bool(published_counts_match),
        "exact_historical_manifest_hashes_match": exact,
        "patient_counts_by_fold_and_class": class_counts.values.tolist(),
        "slice_counts_by_fold_and_class": slice_counts.values.tolist(),
        "manifest_sha256": hashes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/prepared/manifest.csv")
    parser.add_argument("--run", type=Path, default=ROOT / "runs/peer_protocol/splits")
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument(
        "--notebook-only",
        action="store_true",
        help="Rerun the source Stage B solver after recovering exact Stage A.",
    )
    args = parser.parse_args()
    require(
        subprocess.check_output(
            ["git", "-C", str(REFERENCE), "rev-parse", "HEAD"], text=True
        ).strip()
        == COMMIT,
        "The upstream checkout is not at the pinned source commit.",
    )
    args.run.mkdir(parents=True, exist_ok=True)
    final_output = args.run / "notebook_rerun" if args.notebook_only else args.run
    require(
        not (final_output / "split_summary.json").exists(),
        f"A completed split already exists at {final_output}.",
    )
    patients, slices, metadata_hash = inventory(args.manifest)
    stage_a, stage_a_summary = exact_stage_a(patients)
    development = patients.loc[
        patients["patient_id"].isin(stage_a.index[stage_a.eq("development")])
    ]
    stage_a_output = patients[["patient_id", "tumor_class", "slice_count"]].copy()
    stage_a_output["split"] = stage_a_output["patient_id"].map(stage_a)
    stage_a_path = args.run / "stage_a_allocation.csv"
    preserve_bytes(stage_a_path, csv_bytes(stage_a_output.sort_values("patient_id")))
    stage_a_slices = slices[
        ["relative_path", "patient_id", "tumor_class", "native_dimensions"]
    ].merge(
        stage_a_output[["patient_id", "split"]], on="patient_id", how="left", validate="many_to_one"
    )
    stage_a_slices["fold"] = pd.NA
    preserve_bytes(
        args.run / "stage_a_slice_splits.csv",
        csv_bytes(stage_a_slices.sort_values("relative_path")),
    )
    stage_a_local = (
        slices[["index", "slice_id", "patient_id", "label"]]
        .merge(
            stage_a_output[["patient_id", "split"]],
            on="patient_id",
            how="left",
            validate="many_to_one",
        )
        .sort_values("index")
    )
    stage_a_local["fold"] = pd.NA
    preserve_bytes(args.run / "stage_a_local_manifest.csv", csv_bytes(stage_a_local))
    summary = {
        "upstream_commit": COMMIT,
        "notebook_sha256": sha256(NOTEBOOK.read_bytes()),
        "scipy_version": scipy.__version__,
        "reference_scipy_version": "1.18.1",
        "solver_threads": args.threads,
        "metadata_sha256": metadata_hash,
        "published_hashes": PUBLISHED_HASHES,
        "stage_a": stage_a_summary,
        "stage_a_patients": [186, 47],
        "stage_a_slices": [2445, 619],
        "stage_a_allocation_sha256": sha256(stage_a_path.read_bytes()),
    }
    if not (args.run / "stage_a_summary.json").exists():
        save_json(args.run / "stage_a_summary.json", summary)
    print(
        "Exact Stage A reconstructed, including reference metadata hash and unique recorded tie objective.",
        flush=True,
    )

    if not args.notebook_only:
        stage_b, stage_b_record = counts_stage_b(development, args.threads)
        summary["stage_b"] = stage_b_record
        summary.update(
            write_manifests(args.run, patients, slices, stage_a, stage_b, lock_counts=True)
        )
        summary["scope"] = (
            "Stage A uniquely reconstructed. Stage B uses the published aggregate counts; exact historical identity requires matching both manifest digests."
        )
        save_json(args.run / "split_summary.json", summary)
        print(
            f"Published-count fold candidate saved. Exact historical hashes match: {summary['exact_historical_manifest_hashes_match']}",
            flush=True,
        )
    else:
        source = notebook_solver(args.threads)
        stage_b, logs = source["optimized_partition"](
            development, source["STAGE_B"], "B: development folds"
        )
        summary["stage_b"] = {
            "method": "Original notebook optimizer code, original time limits, locally capped threads",
            "solver_logs": logs,
        }
        summary.update(
            write_manifests(final_output, patients, slices, stage_a, stage_b, lock_counts=False)
        )
        summary["scope"] = (
            "Source notebook optimizer rerun under the recorded local software version."
        )
        save_json(final_output / "split_summary.json", summary)
        print(
            f"Notebook Stage B rerun saved. Exact historical hashes match: {summary['exact_historical_manifest_hashes_match']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
