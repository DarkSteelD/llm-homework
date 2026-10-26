"""Fixed-budget Full FT and one-factor LoRA comparisons on Emotion."""

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
DATASET = "dair-ai/emotion"
DATA_REV = "cab853a1dbdf4c42c2b3ef2173804746df8825fe"
LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
SEED = 42
EPOCHS = 2
MICRO_BATCH = 8
ACCUMULATION = 4
MAX_LENGTH = 256
SYSTEM = (
    "Classify the emotion expressed in the text. Reply with exactly one label: "
    "sadness, joy, love, anger, fear, or surprise. Do not explain your answer."
)
LORA = dict(r=8, lora_alpha=16, lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"])
CONFIGS = {
    "base": None,
    "full": None,
    "lora": LORA,
    "rank": {**LORA, "r": 32},
    "alpha": {**LORA, "lora_alpha": 32},
    "dropout": {**LORA, "lora_dropout": 0.1},
    "targets": {**LORA, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj",
                                           "gate_proj", "up_proj", "down_proj"]},
}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def normalized(text):
    return " ".join(text.lower().split())


def clean_splits(raw):
    """Preserve the official test; remove train/validation text leakage."""
    cleaned = {"test": raw["test"]}
    seen = {normalized(row["text"]) for row in raw["test"]}
    removed = {}
    for split in ("validation", "train"):
        cleaned[split] = []
        for row in raw[split]:
            key = normalized(row["text"])
            if key not in seen:
                cleaned[split].append(row)
                seen.add(key)
        removed[split] = len(raw[split]) - len(cleaned[split])
    return cleaned, removed


def messages(text):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


def encode_example(tokenizer, row):
    prompt = tokenizer.apply_chat_template(messages(row["text"]), tokenize=True,
                                           add_generation_prompt=True)
    complete = tokenizer.apply_chat_template(
        messages(row["text"]) + [{"role": "assistant", "content": LABELS[row["label"]]}],
        tokenize=True, add_generation_prompt=False)
    assert complete[:len(prompt)] == prompt, "Chat template is not prefix-preserving"
    assert len(complete) <= MAX_LENGTH, (row["id"], len(complete))
    labels = [-100] * len(prompt) + complete[len(prompt):]
    assert sum(value != -100 for value in labels) > 0
    return {"input_ids": complete, "labels": labels}


def parse_prediction(text):
    text = text.strip().lower()
    return LABELS.index(text) if text in LABELS else -1


def prepare(output):
    from datasets import load_dataset
    from transformers import AutoTokenizer

    data = load_dataset(DATASET, "split", revision=DATA_REV)
    raw = {split: [{"id": f"{split}_{i}", "text": row["text"], "label": row["label"]}
                   for i, row in enumerate(data[split])] for split in ("train", "validation", "test")}
    cleaned, removed = clean_splits(raw)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
    cache = output / "data"
    cache.mkdir()
    manifest = {"dataset": DATASET, "revision": DATA_REV, "config": "split",
                "model": MODEL, "model_revision": MODEL_REV,
                "normalization": "lowercase and collapse whitespace",
                "deduplication": "test unchanged; validation then train exclude previously seen texts",
                "removed": removed, "splits": {}, "training_examples": cleaned["train"][:6]}
    for split, rows in cleaned.items():
        path = cache / f"{split}.jsonl"
        write_jsonl(path, rows)
        encoded = [encode_example(tokenizer, row) for row in rows]
        write_jsonl(cache / f"{split}_tokens.jsonl", encoded)
        manifest["splits"][split] = dict(
            original_rows=len(raw[split]), rows=len(rows),
            unique_texts=len({normalized(row["text"]) for row in rows}),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            counts={LABELS[k]: v for k, v in sorted(Counter(row["label"] for row in rows).items())},
            max_tokens=max(len(row["input_ids"]) for row in encoded),
            target_tokens=sum(sum(x != -100 for x in row["labels"]) for row in encoded),
        )
    # Six fixed rows cover every class before inspecting any model output.
    manifest["manual_ids"] = [next(row["id"] for row in cleaned["test"] if row["label"] == label)
                              for label in range(len(LABELS))]
    manifest["manual_ids"] += [cleaned["test"][i]["id"] for i in (100, 500)
                               if cleaned["test"][i]["id"] not in manifest["manual_ids"]]
    write_json(output / "data_manifest.json", manifest)
    print("DATA", json.dumps(manifest, ensure_ascii=False), flush=True)


def collate(rows, pad_id):
    import torch

    length = math.ceil(max(len(row["input_ids"]) for row in rows) / 8) * 8
    inputs, labels, masks = [], [], []
    for row in rows:
        padding = length - len(row["input_ids"])
        inputs.append(row["input_ids"] + [pad_id] * padding)
        labels.append(row["labels"] + [-100] * padding)
        masks.append([1] * len(row["input_ids"]) + [0] * padding)
    return {key: torch.tensor(value, dtype=torch.long, device="cuda")
            for key, value in dict(input_ids=inputs, labels=labels, attention_mask=masks).items()}


def evaluate(model, tokenizer, rows, destination):
    import torch
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

    model.eval()
    tokenizer.padding_side = "left"
    predictions = []
    started = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(rows), 32):
            group = rows[start:start + 32]
            prompts = [tokenizer.apply_chat_template(messages(row["text"]), tokenize=False,
                                                     add_generation_prompt=True) for row in group]
            batch = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
            outputs = model.generate(**batch, max_new_tokens=8, do_sample=False, temperature=None,
                                     top_p=None, top_k=None, use_cache=True,
                                     pad_token_id=tokenizer.pad_token_id,
                                     eos_token_id=tokenizer.eos_token_id)
            texts = tokenizer.batch_decode(outputs[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
            predictions.extend({**row, "output": text, "prediction": parse_prediction(text)}
                               for row, text in zip(group, texts))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    write_jsonl(destination, predictions)
    gold = [row["label"] for row in predictions]
    pred = [row["prediction"] for row in predictions]
    return dict(accuracy=accuracy_score(gold, pred),
                macro_f1=f1_score(gold, pred, labels=list(range(6)), average="macro", zero_division=0),
                per_class_f1=f1_score(gold, pred, labels=list(range(6)), average=None, zero_division=0).tolist(),
                confusion_matrix=confusion_matrix(gold, pred, labels=[-1] + list(range(6))).tolist(),
                invalid_outputs=pred.count(-1), n=len(rows), evaluation_seconds=elapsed)


def train(model, tokenizer, rows, validation, learning_rate, log_path):
    import torch
    from transformers import get_linear_schedule_with_warmup

    params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": [p for p in params if p.ndim >= 2], "weight_decay": 0.01},
              {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=learning_rate, betas=(0.9, 0.999), eps=1e-8)
    steps_per_epoch = math.ceil(len(rows) / (MICRO_BATCH * ACCUMULATION))
    total_steps = EPOCHS * steps_per_epoch
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(0.05 * total_steps), total_steps)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    elapsed = 0.0
    peak_allocated = peak_reserved = 0
    step = 0
    with log_path.open("x") as log:
        def record(item):
            log.write(json.dumps(item) + "\n")
            log.flush()
            print("TRAIN", json.dumps(item), flush=True)

        for epoch in range(EPOCHS):
            order = list(range(len(rows)))
            random.Random(SEED + epoch).shuffle(order)
            model.train()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.perf_counter()
            losses, token_count = 0.0, 0
            for start in range(0, len(order), MICRO_BATCH * ACCUMULATION):
                indices = order[start:start + MICRO_BATCH * ACCUMULATION]
                target_count = sum(sum(token != -100 for token in rows[i]["labels"][1:]) for i in indices)
                optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0
                for micro in range(0, len(indices), MICRO_BATCH):
                    batch = collate([rows[i] for i in indices[micro:micro + MICRO_BATCH]], tokenizer.pad_token_id)
                    count = int((batch["labels"][:, 1:] != -100).sum().item())
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = model(**batch, use_cache=False).loss
                    assert torch.isfinite(loss), f"Nonfinite training loss at step {step}"
                    (loss * (count / target_count)).backward()
                    step_loss += float(loss.detach()) * count
                    del loss, batch
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                step += 1
                losses += step_loss
                token_count += target_count
                if step == 1 or step % 20 == 0 or step == total_steps:
                    record(dict(step=step, epoch=epoch + len(indices) / len(rows) + start / len(rows),
                                train_loss=step_loss / target_count, lr=scheduler.get_last_lr()[0]))
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - started
            peak_allocated = max(peak_allocated, torch.cuda.max_memory_allocated())
            peak_reserved = max(peak_reserved, torch.cuda.max_memory_reserved())
            optimizer.zero_grad(set_to_none=True)
            model.eval()
            val_sum, val_count = 0.0, 0
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for start in range(0, len(validation), MICRO_BATCH):
                    batch = collate(validation[start:start + MICRO_BATCH], tokenizer.pad_token_id)
                    count = int((batch["labels"][:, 1:] != -100).sum().item())
                    loss = model(**batch, use_cache=False).loss
                    val_sum += float(loss) * count
                    val_count += count
                    del loss, batch
            record(dict(step=step, epoch=epoch + 1, epoch_train_loss=losses / token_count,
                        validation_loss=val_sum / val_count, training_seconds=elapsed,
                        peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved))
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    return dict(optimizer_steps=step, epochs=EPOCHS, training_seconds=elapsed,
                peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved,
                final_validation_loss=val_sum / val_count)


def run_variant(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from peft import LoraConfig, get_peft_model

    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_seed(SEED)
    output = args.output / args.variant
    output.mkdir()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
    dtype = torch.float32 if args.variant == "full" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REV, torch_dtype=dtype,
                                                attn_implementation="sdpa").to("cuda")
    config = CONFIGS[args.variant]
    if config is not None:
        model = get_peft_model(model, LoraConfig(**config, task_type="CAUSAL_LM", bias="none"))
        assert all("lora_" in name for name, p in model.named_parameters() if p.requires_grad)
    elif args.variant == "full":
        assert all(p.requires_grad for p in model.parameters())
    else:
        model.requires_grad_(False)
    learning_rate = 2e-5 if args.variant == "full" else 2e-4
    metrics = dict(variant=args.variant, model=MODEL, model_revision=MODEL_REV, seed=SEED,
                   lora=config, learning_rate=learning_rate if args.variant != "base" else None,
                   micro_batch=MICRO_BATCH, accumulation=ACCUMULATION, max_length=MAX_LENGTH,
                   trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                   total_parameters=sum(p.numel() for p in model.parameters()),
                   parameter_dtypes=dict(Counter(str(p.dtype) for p in model.parameters())),
                   gpu=torch.cuda.get_device_name(),
                   versions={name: importlib.metadata.version(name) for name in
                             ("torch", "transformers", "peft", "datasets", "huggingface-hub", "accelerate")})
    set_seed(SEED)
    if args.variant != "base":
        metrics.update(train(model, tokenizer, read_jsonl(args.output / "data/train_tokens.jsonl"),
                             read_jsonl(args.output / "data/validation_tokens.jsonl"),
                             learning_rate, output / "training.jsonl"))
        weights = args.weights_dir / args.variant
        model.save_pretrained(weights, safe_serialization=True)
        tokenizer.save_pretrained(weights)
    else:
        metrics.update(optimizer_steps=0, epochs=0, training_seconds=0,
                       peak_allocated_bytes=None, peak_reserved_bytes=None)
    for split in ("validation", "test"):
        metrics[split] = evaluate(model, tokenizer, read_jsonl(args.output / f"data/{split}.jsonl"),
                                  output / f"{split}_predictions.jsonl")
    write_json(output / "metrics.json", metrics)
    print("RESULT", json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--variant", choices=CONFIGS)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.weights_dir = args.weights_dir.resolve()
    if args.variant:
        run_variant(args)
        return
    args.output.mkdir(exist_ok=True, parents=True)
    assert not (args.output / "data_manifest.json").exists(), "Use a new output directory"
    prepare(args.output)
    if args.prepare_only:
        return
    for variant in CONFIGS:
        subprocess.run([sys.executable, "-u", __file__, "--variant", variant,
                        "--output", str(args.output), "--weights-dir", str(args.weights_dir)], check=True)
    results = [json.loads((args.output / variant / "metrics.json").read_text()) for variant in CONFIGS]
    assert len(results) == 7 and len({row["test"]["n"] for row in results}) == 1
    write_json(args.output / "metrics.json", results)


if __name__ == "__main__":
    main()
