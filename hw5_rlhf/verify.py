"""Recompute the official BFCL summaries from the saved predictions."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


BENCHMARK_SHA = "b257ffe2c539897123706ed2211f9ad0e68b8f8fbad7b523ba5a3fcca2a457b2"
EVALUATOR_SHA = "62411a6f1bd790bd54f27fb09e567075b5b27510d126ebe145e72b8319abc7b6"
BASE_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
GROUPS = {
    "simple": ("simple",),
    "multiple": ("multiple", "live_multiple"),
    "parallel": ("parallel",),
    "parallel_multiple": ("parallel_multiple",),
    "irrelevance": ("irrelevance", "live_irrelevance"),
}
VARIANTS = ("base", "grpo_exact", "grpo_shaped", "dr_grpo_shaped")


def load_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def require_hash(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}: {actual}")


def verify_variant(results, benchmark, variant):
    directory = results / variant
    metrics = json.loads((directory / "metrics.json").read_text())
    predictions = load_rows(directory / "predictions.jsonl")
    flags = defaultdict(list)
    for example, row in zip(benchmark, predictions, strict=True):
        if (example["id"], example["category"]) != (row["id"], row["category"]):
            raise ValueError(f"{variant}: unexpected prediction ID or category at {example['id']}")
        valid = row["check"]["valid"]
        if not isinstance(valid, bool):
            raise TypeError(f"{variant}: expected a boolean score at {example['id']}")
        flags[row["category"]].append(valid)

    categories = {
        key: {"correct": sum(values), "total": len(values), "accuracy": mean(values)}
        for key, values in flags.items()
    }
    groups = {
        key: mean(categories[category]["accuracy"] for category in members)
        for key, members in GROUPS.items()
    }
    checks = (
        metrics["benchmark_sha256"] == BENCHMARK_SHA,
        metrics["base_revision"] == BASE_REVISION,
        metrics["decoding"] == {
            "temperature": 0, "max_new_tokens": 1024, "enable_thinking": False, "seed": 42
        },
        metrics["categories"] == categories,
        metrics["groups"] == groups,
        math.isclose(metrics["overall"], mean(groups.values()), rel_tol=0, abs_tol=1e-12),
    )
    if not all(checks):
        raise ValueError(f"{variant}: recorded metrics do not match the verified protocol")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    args = parser.parse_args()
    benchmark_path = args.official / "bfcl.jsonl"
    require_hash(benchmark_path, BENCHMARK_SHA)
    require_hash(args.official / "evaluate.py", EVALUATOR_SHA)
    benchmark = load_rows(benchmark_path)
    if len(benchmark) != 350 or len({row["id"] for row in benchmark}) != 350:
        raise ValueError("Expected 350 unique BFCL examples")
    for variant in args.variants:
        metrics = verify_variant(args.results, benchmark, variant)
        print(f"{variant:16} {metrics['overall']:.2%} ({len(benchmark)} predictions verified)")


if __name__ == "__main__":
    main()
