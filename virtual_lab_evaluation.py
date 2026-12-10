"""Rerun the approved pooled benchmark and export a separate, private evidence bundle."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from document_loader import load_dataset
from evaluation import POOL_QUERY_IDS, build_pools, pool_membership, score_pools
from evaluation_ui import collection_signature, decode_pool, pool_protocol


ROOT = Path(__file__).resolve().parent
APPROVED_SIGNATURE = "914de164cc269f823f2ead89db14a43a50e4418611eb3384cff7f3ced3ee8a95"
APPROVED_SHA256 = "4669677c26dfe0f0adcd33fd17c243f76e33b4c70af648cf5d34891c0ae73063"
DEPENDENCIES = ("streamlit", "pymupdf", "python-docx", "openpyxl", "pandas", "nltk",
                "jupyter-server-proxy")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_evaluation(assessment_path, output_dir):
    dataset = (ROOT / "dataset").resolve()
    output_dir = output_dir.resolve()
    if output_dir.is_relative_to(dataset):
        raise ValueError("Choose an output directory outside the dataset.")
    if output_dir.exists():
        raise ValueError(f"Output directory already exists: {output_dir}")
    if not output_dir.parent.is_dir():
        raise ValueError(f"Output parent directory does not exist: {output_dir.parent}")

    raw = assessment_path.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    if checksum != APPROVED_SHA256:
        raise ValueError(f"Assessment SHA-256 differs from the approved file: {checksum}")

    documents, errors = load_dataset(dataset)
    if errors or len(documents) != 65:
        raise ValueError(f"Expected 65 extracted documents and zero errors, got "
                         f"{len(documents)} documents and {len(errors)} errors.")
    signature = collection_signature(documents)
    if signature != APPROVED_SIGNATURE:
        raise ValueError(f"Collection signature differs from the approved collection: {signature}")

    approved = decode_pool(raw, signature, {d["doc_id"] for d in documents})
    protocol = approved["protocol"]
    if protocol != pool_protocol(POOL_QUERY_IDS) or len(approved["runs"]) != 80:
        raise ValueError("Expected the frozen ten-query AND protocol and all 80 ranking records.")
    judgments = approved["judgments"]
    pools = approved["pools"]
    counts = Counter(label for group in judgments.values() for label in group.values())
    if (counts != {"Relevant": 63, "Not relevant": 56}
            or judgments.keys() != pools.keys()
            or any(judgments[q].keys() != pool.keys() for q, pool in pools.items())):
        raise ValueError("Expected complete coverage of every pool with the 119 approved labels.")

    environment = platform.platform()
    python = platform.python_version()
    dependency_versions = {name: version(name) for name in DEPENDENCIES}
    commit = subprocess.check_output(
        ["git", "-c", f"safe.directory={ROOT.as_posix()}", "rev-parse", "HEAD"],
        cwd=ROOT, text=True,
    ).strip()

    print("Approved assessment and collection verified. Running E01–E08...", flush=True)
    started = datetime.now(timezone.utc)
    start = perf_counter()
    runs, performance = build_pools(
        documents, protocol["queries"], protocol["mode"], protocol["depth"],
        protocol["repetitions"],
    )
    benchmark_seconds = perf_counter() - start
    if runs != approved["runs"]:
        raise ValueError("Fresh rankings differ from the 80 frozen ranking records.")
    new_pools = pool_membership(runs)
    if new_pools != pools:
        raise ValueError("Fresh pool memberships or rank provenance differ from the approved pools.")
    summary, details = score_pools(runs, new_pools, judgments)

    metadata = {
        "started_utc": started.isoformat(),
        "environment": environment,
        "python": python,
        "dependencies": dependency_versions,
        "git_commit": commit,
        "collection_signature": signature,
        "approved_assessment_sha256": checksum,
        "documents": len(documents),
        "ranking_records_matched": len(runs),
        "pool_membership_and_provenance_matched": True,
        "judgments": dict(counts),
        "benchmark_seconds": benchmark_seconds,
    }
    fresh = dict(approved, runs=runs, pools=new_pools, performance=performance,
                 environment=environment, python=python, run_metadata=metadata)
    fresh_json = json.dumps(fresh, indent=2)
    decode_pool(fresh_json, signature, {d["doc_id"] for d in documents})

    by_config = {row["configuration"]: row for row in summary}
    morphology = [dict(by_config[row["configuration"]], vocabulary=row["vocabulary"],
                       postings=row["postings"])
                  for row in performance if row["configuration"] in {"E04", "E05", "E06"}]
    output_dir.mkdir()
    write_csv(output_dir / "pooled_effectiveness.csv", summary)
    write_csv(output_dir / "pooled_query_results.csv", details)
    write_csv(output_dir / "performance_measurements.csv", performance)
    write_csv(output_dir / "morphology_comparison.csv", morphology)
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "validated_lab_assessment.json").write_text(
        fresh_json + "\n", encoding="utf-8"
    )
    print(f"Verified 80 fresh rankings, exact pool provenance and 119 judgments. "
          f"Results written to {output_dir}. Keep validated_lab_assessment.json private.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assessment", required=True, type=Path,
                        help="Path to the unchanged approved pooled_evaluation.json")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="New directory for separate CSV, metadata and private JSON files")
    args = parser.parse_args()
    try:
        run_evaluation(args.assessment, args.output_dir)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Evaluation stopped: {exc}\n")


if __name__ == "__main__":
    main()
