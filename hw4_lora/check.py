"""CPU checks for split isolation, parsing, one-factor configs and completion masks."""
from experiment import (clean_splits, parse_prediction, LABELS, CONFIGS, LORA, encode_example,
                        MODEL, MODEL_REV)


def check():
    raw = {
        "test": [{"text": "A test", "label": 0, "id": "test_0"}],
        "validation": [{"text": " a TEST ", "label": 1}, {"text": "valid", "label": 2}],
        "train": [{"text": "VALID", "label": 2}, {"text": "train", "label": 1},
                  {"text": " train ", "label": 1}, {"text": "A test", "label": 0}],
    }
    cleaned, removed = clean_splits(raw)
    assert cleaned["test"] == raw["test"]
    assert [x["text"] for x in cleaned["validation"]] == ["valid"]
    assert [x["text"] for x in cleaned["train"]] == ["train"]
    assert removed == {"validation": 1, "train": 3}
    for i, label in enumerate(LABELS):
        assert parse_prediction("  " + label.upper() + "\n") == i
    assert parse_prediction("The answer is joy") == -1
    for variant, key in [("rank", "r"), ("alpha", "lora_alpha"),
                         ("dropout", "lora_dropout"), ("targets", "target_modules")]:
        assert [k for k in LORA if CONFIGS[variant][k] != LORA[k]] == [key]
    print("PASS: split leakage, strict output parser, four one-factor interventions")


if __name__ == "__main__":
    import sys
    check()
    if "--tokenizer" in sys.argv:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
        for label in range(6):
            encoded = encode_example(tokenizer, dict(text="I feel happy today.", label=label, id="check"))
            target = [x for x in encoded["labels"] if x != -100]
            assert tokenizer.eos_token_id in target
            assert tokenizer.decode(target, skip_special_tokens=True).strip() == LABELS[label]
            assert encoded["labels"][0] == -100
        print("PASS: six completion-only masks and EOS on the pinned Qwen tokenizer")
