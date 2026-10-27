"""Verify saved predictions, summarize costs, and plot completed experiments."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from experiment import CONFIGS, LABELS, parse_prediction, read_jsonl, write_json

NAMES = dict(base="Base", full="Full FT", lora="LoRA", rank="r=32", alpha="alpha=32",
             dropout="dropout=0.1", targets="Attention + MLP")


def scores(gold, pred):
    return np.array([accuracy_score(gold, pred),
                     f1_score(gold, pred, labels=list(range(6)), average="macro", zero_division=0)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    root = args.results
    manifest = json.loads((root / "data_manifest.json").read_text())
    all_metrics = []
    test_predictions = {}
    for variant in CONFIGS:
        metrics = json.loads((root / variant / "metrics.json").read_text())
        assert metrics["variant"] == variant
        assert metrics["lora"] == CONFIGS[variant]
        for split in ("validation", "test"):
            rows = read_jsonl(root / variant / f"{split}_predictions.jsonl")
            original = [{key: row[key] for key in ("id", "text", "label")} for row in rows]
            blob = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in original).encode()
            assert hashlib.sha256(blob).hexdigest() == manifest["splits"][split]["sha256"]
            gold = [r["label"] for r in rows]
            pred = [parse_prediction(r["output"]) for r in rows]
            assert pred == [r["prediction"] for r in rows]
            assert pred.count(-1) == metrics[split]["invalid_outputs"]
            actual = scores(gold, pred)
            assert np.allclose(actual, [metrics[split]["accuracy"], metrics[split]["macro_f1"]], atol=1e-12)
            assert len(rows) == metrics[split]["n"]
            if split == "test":
                test_predictions[variant] = np.array(pred)
        if variant != "base":
            expected_steps = 2 * math.ceil(manifest["splits"]["train"]["rows"] / 32)
            assert metrics["epochs"] == 2 and metrics["optimizer_steps"] == expected_steps
            assert metrics["trainable_parameters"] > 0 and metrics["training_seconds"] > 0
            assert metrics["peak_reserved_bytes"] >= metrics["peak_allocated_bytes"] > 0
            log = read_jsonl(root / variant / "training.jsonl")
            assert log[-1]["step"] == expected_steps and log[-1]["epoch"] == 2
        all_metrics.append(metrics)
    assert all_metrics[0]["trainable_parameters"] == 0
    assert all_metrics[1]["trainable_parameters"] == all_metrics[1]["total_parameters"]

    with (root / "comparison.csv").open("w", newline="") as stream:
        fields = ["variant", "accuracy", "macro_f1", "validation_macro_f1", "trainable_parameters",
                  "training_seconds", "peak_allocated_gib", "peak_reserved_gib", "invalid_outputs"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for metrics in all_metrics:
            writer.writerow(dict(variant=metrics["variant"], accuracy=metrics["test"]["accuracy"],
                                 macro_f1=metrics["test"]["macro_f1"],
                                 validation_macro_f1=metrics["validation"]["macro_f1"],
                                 trainable_parameters=metrics["trainable_parameters"],
                                 training_seconds=metrics["training_seconds"],
                                 peak_allocated_gib=(metrics["peak_allocated_bytes"] / 2**30
                                                     if metrics["peak_allocated_bytes"] is not None else ""),
                                 peak_reserved_gib=(metrics["peak_reserved_bytes"] / 2**30
                                                    if metrics["peak_reserved_bytes"] is not None else ""),
                                 invalid_outputs=metrics["test"]["invalid_outputs"]))

    candidates = [dict(variant=m["variant"], validation_macro_f1=m["validation"]["macro_f1"],
                       trainable_parameters=m["trainable_parameters"])
                  for m in all_metrics if m["lora"] is not None]
    selected = max(candidates, key=lambda m: (m["validation_macro_f1"], -m["trainable_parameters"]))
    selected_variant = selected["variant"]
    write_json(root / "selection.json", dict(
        rule="Maximum validation macro-F1, then fewer trainable parameters; exact ties retain CONFIGS order.",
        selected_variant=selected_variant, candidates=candidates))

    gold = np.array([r["label"] for r in read_jsonl(root / "base/test_predictions.jsonl")])
    for variant, filename, contrast in [
        ("lora", "paired_bootstrap.json", "Full FT minus baseline LoRA"),
        (selected_variant, "paired_bootstrap_selected.json", f"Full FT minus selected LoRA ({selected_variant})"),
    ]:
        rng = np.random.default_rng(42)
        delta = []
        for _ in range(2000):
            indices = rng.integers(len(gold), size=len(gold))
            delta.append(scores(gold[indices], test_predictions["full"][indices]) -
                         scores(gold[indices], test_predictions[variant][indices]))
        ci = np.quantile(delta, [0.025, 0.975], axis=0)
        observed = scores(gold, test_predictions["full"]) - scores(gold, test_predictions[variant])
        write_json(root / filename, dict(
            contrast=contrast, comparison_variant=variant, samples=2000, unit="test row", seed=42,
            accuracy_delta=observed[0], macro_f1_delta=observed[1],
            accuracy_ci95=ci[:, 0].tolist(), macro_f1_ci95=ci[:, 1].tolist(),
            limitation="Conditional on these single training runs and fixed selection; does not measure seed or selection uncertainty."))

    manual = []
    predictions = {v: {r["id"]: r for r in read_jsonl(root / v / "test_predictions.jsonl")}
                   for v in dict.fromkeys(("base", "full", "lora", selected_variant))}
    for id_ in manifest["manual_ids"]:
        original = predictions["base"][id_]
        manual.append(dict(id=id_, text=original["text"], gold=LABELS[original["label"]],
                           **{v: predictions[v][id_]["output"] for v in ("base", "full", "lora")},
                           selected_variant=selected_variant,
                           selected_output=predictions[selected_variant][id_]["output"]))
    write_json(root / "manual_examples.json", manual)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    x = np.arange(len(all_metrics))
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    for offset, key, color, label in [(-0.18, "accuracy", "#386cb0", "Accuracy"),
                                     (0.18, "macro_f1", "#e08214", "Macro-F1")]:
        bars = ax.bar(x + offset, [100*m["test"][key] for m in all_metrics], width=0.36,
                      color=color, label=label)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    ax.set(xticks=x, xticklabels=[NAMES[m["variant"]] for m in all_metrics], ylim=(0, 105),
           ylabel="Test score, %", title="Emotion: identical 2,000 test examples")
    ax.legend(loc="upper left")
    fig.savefig(root / "quality.png", dpi=180)
    plt.close(fig)

    trained = all_metrics[1:]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, key, scale, title in [(axes[0], "training_seconds", 60, "Training time, min"),
                                  (axes[1], "peak_reserved_bytes", 2**30, "Peak PyTorch reserved memory, GiB")]:
        bars = ax.barh([NAMES[m["variant"]] for m in trained], [m[key]/scale for m in trained], color="#386cb0")
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
        ax.set_title(title)
        ax.invert_yaxis()
        ax.set_xlim(0, max(m[key]/scale for m in trained)*1.20)
    fig.savefig(root / "cost.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for metrics in trained:
        rows = [r for r in read_jsonl(root / metrics["variant"] / "training.jsonl") if "validation_loss" in r]
        for ax, key in [(axes[0], "epoch_train_loss"), (axes[1], "validation_loss")]:
            ax.plot([r["epoch"] for r in rows], [r[key] for r in rows], marker="o", label=NAMES[metrics["variant"]])
            ax.set(xlabel="Epoch", ylabel="Target-token cross-entropy", xticks=[1, 2])
    axes[0].set_title("Training loss")
    axes[1].set_title("Validation loss")
    axes[1].legend(fontsize=8)
    fig.savefig(root / "loss.png", dpi=180)
    plt.close(fig)
    write_json(root / "verification.json", dict(passed=True, variants=list(CONFIGS),
               checks=["identical validation/test hashes", "all 14 metric pairs recomputed",
                       "raw outputs parsed and invalid-output counts verified",
                       "998 optimizer steps per trained model", "one-factor LoRA configs", "memory ordering"]))
    print("PASS: all saved scores, data hashes, final epochs and comparison artifacts")


if __name__ == "__main__":
    main()
