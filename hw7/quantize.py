"""Calibrate and export the HW7 Qwen3 quantization checkpoints."""

import gc
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory


WIKITEXT_ID = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-2-raw-v1"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
MAX_CALIBRATION_TOKENS = 2048
TARGETS = ["Linear"]
IGNORE = ["lm_head"]
GPTQ_PARAMETERS = {"block_size": 128, "dampening_frac": 0.01}
GPTQ_W4 = {
    "method": "GPTQ",
    "calibration": "massive",
    "weight_bits": 4,
    "activation_bits": 16,
    "group_size": 128,
    "symmetric": True,
    "actorder": "static",
    **GPTQ_PARAMETERS,
}
QUANTIZATION_RUNS = {
    "gptq_massive_g128": GPTQ_W4,
    "gptq_wikitext_g128": {**GPTQ_W4, "calibration": "wikitext"},
    "gptq_massive_g64": {**GPTQ_W4, "group_size": 64},
    "awq_massive_g128": {
        "method": "AWQ",
        "calibration": "massive",
        "weight_bits": 4,
        "activation_bits": 16,
        "group_size": 128,
        "symmetric": True,
        "duo_scaling": True,
    },
    "smoothquant_massive_w8a8": {
        "method": "SmoothQuant + GPTQ",
        "calibration": "massive",
        "weight_bits": 8,
        "activation_bits": 8,
        "group_size": None,
        "symmetric": True,
        "smoothing_strength": 0.8,
        **GPTQ_PARAMETERS,
    },
}


def _calibration_rows(source, train_data, seed, count):
    if source == "massive":
        if count > len(train_data):
            raise ValueError(f"Requested {count} examples from {len(train_data)} MASSIVE rows")
        selected = train_data.shuffle(seed=seed).select(range(count))
        return [(str(row["id"]), row["text"]) for row in selected]

    from datasets import load_dataset

    wiki = load_dataset(WIKITEXT_ID, WIKITEXT_CONFIG, split="train", revision=WIKITEXT_REVISION)
    indices = list(range(len(wiki)))
    random.Random(seed).shuffle(indices)
    rows = []
    for index in indices:
        text = wiki[index]["text"].strip()
        if 1 <= len(text) <= 800 and not text.startswith("="):
            rows.append((str(index), text))
            if len(rows) == count:
                return rows
    raise ValueError(f"Only {len(rows)} eligible WikiText lines for {count} samples")


def _recipe(config):
    from llmcompressor.modifiers.awq import AWQModifier
    from llmcompressor.modifiers.quantization import GPTQModifier
    from llmcompressor.modifiers.smoothquant import SmoothQuantModifier

    if config["method"] == "SmoothQuant + GPTQ":
        return [
            SmoothQuantModifier(smoothing_strength=config["smoothing_strength"]),
            GPTQModifier(targets=TARGETS, ignore=IGNORE, scheme="W8A8", **GPTQ_PARAMETERS),
        ]

    settings = {
        "ignore": IGNORE,
        "config_groups": {
            "weights": {
                "targets": TARGETS,
                "weights": {
                    "num_bits": config["weight_bits"],
                    "type": "int",
                    "strategy": "group",
                    "group_size": config["group_size"],
                    "symmetric": config["symmetric"],
                },
            },
        },
    }
    if config["method"] == "AWQ":
        return [AWQModifier(**settings, duo_scaling=config["duo_scaling"])]
    return [GPTQModifier(**settings, actorder=config["actorder"], **GPTQ_PARAMETERS)]


def _checkpoint_bytes(path):
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    quantization = config.get("quantization_config", {})
    if quantization.get("quantization_status") != "compressed":
        raise ValueError(f"Expected compressed-tensors status 'compressed' at {path}")

    index = path / "model.safetensors.index.json"
    if index.is_file():
        files = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    else:
        files = {"model.safetensors"}
    sizes = [(path / name).stat().st_size for name in files]
    if not sizes or min(sizes) <= 0:
        raise ValueError(f"Missing or empty checkpoint shards in {path}")
    return sum(sizes)


def quantize(model_path, tokenizer, train_data, encode_prompt, artifact_root, device, seed,
             run_name, calibration_samples=128) -> Path:
    """Run one recipe and return a reloadable checkpoint with its calibration manifest."""
    import torch
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.core import create_session
    from transformers import AutoModelForCausalLM, set_seed

    if calibration_samples < 1:
        raise ValueError("calibration_samples must be positive")
    if torch.device(device) != torch.device("cuda:0"):
        raise ValueError("Expose the selected GPU via CUDA_VISIBLE_DEVICES and use cuda:0")

    config = QUANTIZATION_RUNS[run_name]
    source = config["calibration"]
    rows = _calibration_rows(source, train_data, seed, calibration_samples)
    inputs = [encode_prompt(tokenizer, text) for _, text in rows]
    lengths = [len(ids) for ids in inputs]
    if min(lengths) < 1 or max(lengths) > MAX_CALIBRATION_TOKENS:
        raise ValueError(f"Unexpected calibration token range {min(lengths)}–{max(lengths)}")

    base_config = (Path(model_path) / "config.json").read_bytes()
    manifest = {
        "run": run_name,
        **config,
        "seed": seed,
        "target_modules": TARGETS,
        "ignore_modules": IGNORE,
        "base_config_sha256": hashlib.sha256(base_config).hexdigest(),
        "calibration_split": "train",
        "calibration_tokenization": "same chat prompt as inference, no padding or labels",
        "calibration_max_tokens": MAX_CALIBRATION_TOKENS,
        "calibration_samples": len(rows),
        "calibration_ids": [row_id for row_id, _ in rows],
        "calibration_lengths": lengths,
        "calibration_tokens_sha256": hashlib.sha256(
            json.dumps(inputs, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    if source == "wikitext":
        manifest["dataset"] = {"id": WIKITEXT_ID, "config": WIKITEXT_CONFIG,
                               "revision": WIKITEXT_REVISION, "filter": "1–800 chars, no headings"}

    root = Path(artifact_root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / run_name
    if destination.exists():
        saved = json.loads((destination / "calibration.json").read_text(encoding="utf-8"))
        if saved != {**manifest, "weight_bytes": _checkpoint_bytes(destination)}:
            raise ValueError(f"Existing checkpoint uses different calibration inputs or settings: {destination}")
        return destination

    dataset = Dataset.from_dict({"input_ids": inputs, "attention_mask": [[1] * n for n in lengths]})
    set_seed(seed)
    with TemporaryDirectory(dir=root, prefix=f".{run_name}.") as directory:
        staged = Path(directory) / run_name
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map=device,
        ).eval()
        try:
            with create_session():
                oneshot(
                    model=model,
                    processor=tokenizer,
                    dataset=dataset,
                    recipe=_recipe(config),
                    num_calibration_samples=len(dataset),
                    shuffle_calibration_samples=False,
                    max_seq_length=MAX_CALIBRATION_TOKENS,
                    pad_to_max_length=False,
                    tie_word_embeddings=model.config.tie_word_embeddings,
                    output_dir=str(staged),
                    save_compressed=True,
                    log_dir=None,
                )
            manifest["weight_bytes"] = _checkpoint_bytes(staged)
            (staged / "calibration.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
            )
            staged.rename(destination)
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
    return destination
