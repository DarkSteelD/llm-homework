"""Run one GRPO experiment and export a merged Qwen checkpoint for the course evaluator."""

import argparse
import hashlib
import json
import math
import os
import time
from importlib.metadata import version
from pathlib import Path


CONFIG = Path(__file__).with_name("configs.json")
ROW_FIELDS = {"id", "dialogue_id", "prompt", "tools_json", "gold_json"}


def read_rows(path):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if not rows or any(not ROW_FIELDS <= row.keys() or not isinstance(row["prompt"], str) for row in rows):
        raise ValueError(f"Invalid or empty prepared dataset: {path}")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate example IDs: {path}")
    return rows, hashlib.sha256(raw).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def run(args, config):
    import torch
    from datasets import Dataset
    from huggingface_hub import snapshot_download
    from peft import LoraConfig
    from transformers import AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    from reward import make_reward

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Launch one process per experiment, with one CUDA device visible")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires a CUDA device with BF16 support")

    train_rows, train_sha = read_rows(args.data_dir / "train.jsonl")
    validation_rows, validation_sha = read_rows(args.data_dir / "validation.jsonl")
    if {row["dialogue_id"] for row in train_rows} & {row["dialogue_id"] for row in validation_rows}:
        raise ValueError("Train and validation contain turns from the same dialogue")
    validation_rows = validation_rows[:config["validation_examples"]]

    variant = config["variants"][args.variant]
    reward_mode = variant["reward"]
    train_config = dict(config["training"], loss_type=variant["loss_type"], scale_rewards=variant["scale_rewards"])
    if args.max_steps is not None:
        train_config["max_steps"] = args.max_steps
        train_config["warmup_steps"] = min(train_config["warmup_steps"], args.max_steps - 1)
    train_config["use_vllm"] = args.vllm
    if args.vllm:
        train_config.update(vllm_mode="colocate", vllm_gpu_memory_utilization=0.3, vllm_max_model_length=4096)
    reward_weights = [1.0] if reward_mode == "exact" else [1.0, 0.0]
    train_config["reward_weights"] = reward_weights

    if args.export.exists():
        raise FileExistsError(args.export)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "config.json", {
        "variant": args.variant,
        "reward": reward_mode,
        "checkpoint_selection": "last optimizer step fixed before evaluation",
        "model": config["model"],
        "model_revision": config["model_revision"],
        "training": train_config,
        "lora": config["lora"],
        "train_examples": len(train_rows),
        "train_sha256": train_sha,
        "validation_sha256": validation_sha,
        "validation_ids": [row["id"] for row in validation_rows],
        "gpu": torch.cuda.get_device_name(),
        "versions": {name: version(name) for name in ("torch", "transformers", "trl", "peft", "datasets", "accelerate")},
    })

    snapshot = snapshot_download(
        config["model"],
        revision=config["model_revision"],
        allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt", "*.model"],
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot, padding_side="left")
    # TRL tokenizes string prompts with tokenizer defaults. Verify that the already rendered
    # Qwen template is not prefixed by another special token.
    sample_prompt = train_rows[0]["prompt"]
    if tokenizer(sample_prompt).input_ids != tokenizer(sample_prompt, add_special_tokens=False).input_ids:
        raise RuntimeError("Tokenizer adds special tokens to the rendered prompt")

    exact = make_reward(tokenizer, "exact", train_config["max_completion_length"])
    exact.__name__ = "exact_reward"
    rewards = [exact]
    if reward_mode == "shaped":
        shaped = make_reward(tokenizer, "shaped", train_config["max_completion_length"])
        shaped.__name__ = "shaped_reward"
        rewards.insert(0, shaped)

    class WriteLog(TrainerCallback):
        def on_log(self, trainer_args, state, control, logs=None, **kwargs):
            if state.is_world_process_zero and logs:
                values = {key: value if not isinstance(value, float) or math.isfinite(value) else None
                          for key, value in logs.items()}
                with (args.output / "training.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"step": state.global_step, **values}, allow_nan=False) + "\n")

    trainer = GRPOTrainer(
        model=snapshot,
        args=GRPOConfig(
            output_dir=str(args.output),
            model_init_kwargs={"dtype": "bfloat16", "attn_implementation": "sdpa"},
            **train_config,
        ),
        processing_class=tokenizer,
        peft_config=LoraConfig(**config["lora"]),
        reward_funcs=rewards,
        train_dataset=Dataset.from_list(train_rows),
        eval_dataset=Dataset.from_list(validation_rows),
        callbacks=[WriteLog()],
    )
    model = trainer.accelerator.unwrap_model(trainer.model)
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    if not trainable or any("lora_" not in name for name, param in model.named_parameters() if param.requires_grad):
        raise RuntimeError("Expected only LoRA parameters to be trainable")
    started = time.monotonic()
    train_result = trainer.train()
    if trainer.state.global_step != train_config["max_steps"]:
        raise RuntimeError("Trainer stopped before the configured checkpoint")
    validation = trainer.evaluate()
    trainer.save_model(args.output / "adapter")

    # Keep the original multimodal checkpoint structure. The official evaluator loads its
    # language-model path with the separately pinned tokenizer.
    torch.cuda.synchronize()
    model = model.merge_and_unload(safe_merge=True)
    temporary_export = args.export.with_name(f".{args.export.name}.partial")
    temporary_export.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(temporary_export, safe_serialization=True)
    tokenizer.save_pretrained(temporary_export)
    temporary_export.rename(args.export)
    summary = {
        "steps": trainer.state.global_step,
        "trainable_parameters": trainable,
        "wall_time_seconds": time.monotonic() - started,
        "train": train_result.metrics,
        "validation": validation,
    }
    write_json(args.output / "training_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--variant", required=True, choices=config["variants"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--export", required=True, type=Path)
    parser.add_argument("--max-steps", type=int, help="Override the configured training budget")
    parser.add_argument("--vllm", action="store_true", help="Use a colocated vLLM rollout engine")
    args = parser.parse_args()
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    run(args, config)


if __name__ == "__main__":
    main()
