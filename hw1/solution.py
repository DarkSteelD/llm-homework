"""HW1: tokenize all Russian Wikipedia, then pretrain Qwen3 for 15 minutes."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    Qwen3Config,
    Qwen3ForCausalLM,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    default_data_collator,
    set_seed,
)


MAX_TRAINING_TIME_SECONDS = 60 * 15
MAX_LENGTH = 512
INPUT_IDS = "input_ids"
ATTENTION_MASK = "attention_mask"
LABELS = "labels"
TOKENIZER_NAME = "ai-forever/rugpt3small_based_on_gpt2"
TOKENIZER_REVISION = "a9307e696cd3c5b7f953ff4cb19d76a4d81821d5"
DATASET_REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
DATA_DIR = Path("data/hw1")
NUM_SHARDS = 32
VALIDATION_SIZE = 5000

TRAINING_CONFIG = {
    "output_dir": "runs/qwen3-baseline",
    "optim": "adamw_torch_fused",
    "num_train_epochs": 1,
    "per_device_train_batch_size": 16,
    "per_device_eval_batch_size": 8,
    "gradient_accumulation_steps": 1,
    "learning_rate": 3e-4,
    "lr_scheduler_type": "constant_with_warmup",
    "weight_decay": 0.01,
    "warmup_steps": 200,
    "logging_steps": 10,
    "save_strategy": "no",
    "eval_strategy": "no",
    "bf16": True,
    "tf32": True,
    "gradient_checkpointing": False,
    "dataloader_num_workers": 4,
    "torch_compile": False,
    "prediction_loss_only": True,
    "report_to": "none",
    "seed": 42,
    "data_seed": 42,
}


class TimeoutCallback(TrainerCallback):
    """Stop at the first optimizer step ending after 900 seconds."""

    def __init__(self, timeout_seconds):
        self.timeout_seconds = timeout_seconds
        self.start_time = None
        self.elapsed_seconds = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        if self.start_time is not None:
            self.elapsed_seconds = time.time() - self.start_time
            if self.elapsed_seconds > self.timeout_seconds:
                control.should_training_stop = True
                # Evaluation and saving happen once, explicitly after trainer.train().
                print(f"Training stopped after {self.elapsed_seconds:.2f} seconds", flush=True)
        return control


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, revision=TOKENIZER_REVISION)
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def tokenize_function(examples, tokenizer):
    encoded = tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_attention_mask=True,
    )
    # pad_token == eos_token: only the mask distinguishes padding from real EOS.
    encoded[LABELS] = [
        [token if keep else -100 for token, keep in zip(ids, mask)]
        for ids, mask in zip(encoded[INPUT_IDS], encoded[ATTENTION_MASK])
    ]
    return encoded


def save_as_parquets(ds, output_dir=DATA_DIR, num_shards=NUM_SHARDS):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if list(output_dir.glob("*.parquet")):
        raise FileExistsError(f"Refusing to replace Parquet shards in {output_dir}")
    files = []
    for index in range(num_shards):
        shard = ds.shard(num_shards=num_shards, index=index, contiguous=True)
        path = output_dir / f"{index:05d}.parquet"
        shard.to_parquet(str(path))
        files.append({"name": path.name, "rows": len(shard), "sha256": sha256_file(path)})
    return files


def prepare_dataset(data_dir):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=False)
    tokenizer = prepare_tokenizer()
    dataset = load_dataset(
        "wikimedia/wikipedia", "20231101.ru", split="train", revision=DATASET_REVISION
    )
    if len(dataset) <= VALIDATION_SIZE:
        raise ValueError("The full Wikipedia dataset must contain more than 5000 rows")
    tokenized = dataset.map(
        tokenize_function,
        batched=True,
        num_proc=min(8, os.cpu_count() or 1),
        fn_kwargs={"tokenizer": tokenizer},
        remove_columns=dataset.column_names,
        desc="Tokenizing the complete 20231101.ru Wikipedia",
    )
    if len(tokenized) != len(dataset):
        raise ValueError("Tokenization changed the number of Wikipedia articles")
    tokenizer.save_pretrained(data_dir / "tokenizer")
    files = save_as_parquets(tokenized, data_dir)
    counts = {"train": {"input_tokens": 0, "target_tokens": 0},
              "validation": {"input_tokens": 0, "target_tokens": 0}}
    row_index = 0
    for batch in tokenized.select_columns([ATTENTION_MASK]).iter(batch_size=1024):
        for mask in batch[ATTENTION_MASK]:
            split = "validation" if row_index < VALIDATION_SIZE else "train"
            counts[split]["input_tokens"] += sum(mask)
            counts[split]["target_tokens"] += sum(mask[1:])
            row_index += 1
    manifest = {
        "dataset": "wikimedia/wikipedia",
        "dataset_config": "20231101.ru",
        "dataset_revision": DATASET_REVISION,
        "source_fingerprint": dataset._fingerprint,
        "tokenized_fingerprint": tokenized._fingerprint,
        "tokenizer": TOKENIZER_NAME,
        "tokenizer_revision": TOKENIZER_REVISION,
        "max_length": MAX_LENGTH,
        "num_shards": NUM_SHARDS,
        "validation_size": VALIDATION_SIZE,
        "total_rows": len(tokenized),
        "train_rows": len(tokenized) - VALIDATION_SIZE,
        "validation_rows": VALIDATION_SIZE,
        "tokens": counts,
        "files": files,
        "tokenizer_files": [
            {"name": path.name, "sha256": sha256_file(path)}
            for path in sorted((data_dir / "tokenizer").iterdir()) if path.is_file()
        ],
    }
    write_json(data_dir / "manifest.json", manifest)
    return manifest


def verify_manifest(data_dir):
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text())
    required = {
        "dataset": "wikimedia/wikipedia", "dataset_config": "20231101.ru",
        "dataset_revision": DATASET_REVISION, "tokenizer": TOKENIZER_NAME,
        "tokenizer_revision": TOKENIZER_REVISION, "max_length": MAX_LENGTH,
        "num_shards": NUM_SHARDS, "validation_size": VALIDATION_SIZE,
    }
    for key, value in required.items():
        if manifest.get(key) != value:
            raise ValueError(f"Prepared data has an incompatible {key}")
    names = [f"{index:05d}.parquet" for index in range(NUM_SHARDS)]
    actual_names = sorted(path.name for path in data_dir.glob("*.parquet") if path.is_file())
    if actual_names != names or [entry["name"] for entry in manifest["files"]] != names:
        raise ValueError("Expected exactly 32 ordered Parquet shards")
    if sum(entry["rows"] for entry in manifest["files"]) != manifest["total_rows"]:
        raise ValueError("Manifest shard row counts do not add up")
    for subdirectory, entries in [("", manifest["files"]), ("tokenizer", manifest["tokenizer_files"])]:
        for entry in entries:
            if sha256_file(data_dir / subdirectory / entry["name"]) != entry["sha256"]:
                raise ValueError(f"Prepared file changed: {entry['name']}")
    return manifest


def load_tokenized_dataset(data_dir=DATA_DIR):
    files = sorted(str(path) for path in Path(data_dir).glob("*.parquet") if path.is_file())
    if not files:
        raise FileNotFoundError(f"No Parquet shards found in {data_dir}")
    return load_dataset("parquet", data_files=files, split="train")


def split_dataset(dataset, validation_size=VALIDATION_SIZE):
    if len(dataset) <= validation_size:
        raise ValueError("Dataset must contain both training and validation rows")
    train_dataset = dataset.select(range(validation_size, len(dataset)))
    eval_dataset = dataset.select(range(validation_size))
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(eval_dataset)}")
    return train_dataset, eval_dataset


def create_model(tokenizer, attention_implementation="flash_attention_2"):
    # Architecture copied verbatim from the starter; weights are initialized from scratch.
    MODEL_CONFIG = {
        'hidden_size': 2048,
        'num_hidden_layers': 12,
        'num_attention_heads': 16,
        'num_key_value_heads': 8,
        'intermediate_size': 8192,
        'head_dim': 128,
        'hidden_act': 'silu',
        'initializer_range': 0.02,
        'scale_attn_weights': True,
        'use_cache': True,
    }
    config = Qwen3Config(
        vocab_size=tokenizer.vocab_size,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        **MODEL_CONFIG,
    )
    model = Qwen3ForCausalLM._from_config(
        config, attn_implementation=attention_implementation, torch_dtype=torch.bfloat16
    )
    print(f"Model pad token id: {model.config.pad_token_id}")
    print(f"Total params: {sum(p.numel() for p in model.parameters()):,}")
    return model


def train_model(data_dir, output_dir, attention_implementation, learning_rate):
    wall_start = time.perf_counter()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Training requires exactly one visible A100 80GB GPU; set CUDA_VISIBLE_DEVICES")
    properties = torch.cuda.get_device_properties(0)
    if "A100" not in properties.name or properties.total_memory < 75 * 2**30:
        raise RuntimeError(f"Expected A100 80GB, found {properties}")
    manifest = verify_manifest(data_dir)
    tokenizer = AutoTokenizer.from_pretrained(Path(data_dir) / "tokenizer", local_files_only=True)
    dataset = load_tokenized_dataset(data_dir)
    if len(dataset) != manifest["total_rows"]:
        raise ValueError("Loaded Parquet row count differs from the manifest")
    train_dataset, eval_dataset = split_dataset(dataset)
    actual_training_config = dict(
        TRAINING_CONFIG, output_dir=str(output.resolve()), learning_rate=learning_rate
    )
    training_args = TrainingArguments(**actual_training_config)
    set_seed(training_args.seed)
    model = create_model(tokenizer, attention_implementation)
    timeout = TimeoutCallback(timeout_seconds=MAX_TRAINING_TIME_SECONDS)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=default_data_collator,
        processing_class=tokenizer,
        callbacks=[timeout],
    )
    versions = {}
    for name in ["torch", "transformers", "datasets", "accelerate", "flash-attn"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    write_json(output / "actual_config.json", {
        "training_arguments": training_args.to_dict(),
        "model_config": model.config.to_dict(),
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "attention_implementation": model.config._attn_implementation,
        "max_training_time_seconds": MAX_TRAINING_TIME_SECONDS,
        "seed": training_args.seed,
        "data_manifest_sha256": sha256_file(Path(data_dir) / "manifest.json"),
        "data_manifest": manifest,
        "source_sha256": sha256_file(__file__),
        "versions": versions,
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": {"name": properties.name, "uuid": str(properties.uuid),
                "memory_bytes": properties.total_memory},
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    })
    training_start = time.perf_counter()
    try:
        train_result = trainer.train()
    finally:
        trainer.save_state()
    torch.cuda.synchronize()
    training_elapsed = time.perf_counter() - training_start
    print("Running final evaluation on all 5000 held-out articles...", flush=True)
    eval_results = trainer.evaluate()
    if not math.isfinite(eval_results["eval_loss"]):
        raise FloatingPointError("Final eval_loss is not finite")
    trainer.save_model(str(output / "model"))
    tokenizer.save_pretrained(output / "model")
    trainer.save_state()
    summary = {
        "train": train_result.metrics,
        "evaluation": eval_results,
        "perplexity": math.exp(eval_results["eval_loss"]) if eval_results["eval_loss"] < 700 else None,
        "training_elapsed_seconds": training_elapsed,
        "callback_elapsed_seconds": timeout.elapsed_seconds,
        "optimizer_steps": trainer.state.global_step,
        "train_rows": len(train_dataset),
        "validation_rows": len(eval_dataset),
        "wall_seconds_through_model_save": time.perf_counter() - wall_start,
    }
    write_json(output / "summary.json", summary)
    set_seed(training_args.seed)
    model.eval()
    generations = []
    for prompt in ["Москва — это", "В 1961 году", "Машинное обучение позволяет"]:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated = model.generate(
                **inputs, max_new_tokens=96, do_sample=True, temperature=0.8, top_p=0.95,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
        continuation = generated[0, inputs[INPUT_IDS].shape[1]:]
        generations.append({"prompt": prompt, "continuation": tokenizer.decode(continuation, skip_special_tokens=True)})
    write_json(output / "generations.json", {"seed": training_args.seed, "max_new_tokens": 96,
        "temperature": 0.8, "top_p": 0.95, "examples": generations})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(json.dumps(generations, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true", help="Tokenize the full dataset without creating a model")
    mode.add_argument("--train", action="store_true", help="Train for 900 seconds, then evaluate, save and generate")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path(TRAINING_CONFIG["output_dir"]))
    parser.add_argument("--learning-rate", type=float, default=TRAINING_CONFIG["learning_rate"])
    parser.add_argument("--attention-implementation", choices=["flash_attention_2", "sdpa"], default="flash_attention_2")
    args = parser.parse_args()
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    if not args.prepare_only and args.output_dir.exists():
        raise FileExistsError(f"Choose a new --output-dir; {args.output_dir} already exists")
    if not (args.data_dir / "manifest.json").exists():
        prepare_dataset(args.data_dir)
    if args.prepare_only:
        manifest = verify_manifest(args.data_dir)
        print(f"Prepared {manifest['total_rows']} rows in {args.data_dir.resolve()}", flush=True)
        return
    train_model(args.data_dir, args.output_dir, args.attention_implementation, args.learning_rate)


if __name__ == "__main__":
    main()
