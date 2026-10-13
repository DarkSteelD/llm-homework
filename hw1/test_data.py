"""Dependency-free CPU checks: python test_data.py (no model or downloads)."""

import ast
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent


class FakeDataset:
    def __init__(self, rows):
        self.rows = list(rows)

    def __len__(self):
        return len(self.rows)

    def select(self, indices):
        return FakeDataset(self.rows[index] for index in indices)

    def shard(self, num_shards, index, contiguous=False):
        if not contiguous:
            raise AssertionError("Modulo sharding would change the validation set")
        size, extra = divmod(len(self), num_shards)
        start = size * index + min(index, extra)
        end = start + size + (index < extra)
        return FakeDataset(self.rows[start:end])

    def to_parquet(self, path):
        # JSON stands in for Parquet IO; the code under test must preserve row order.
        Path(path).write_text(json.dumps(self.rows))


def fake_load_dataset(name, data_files, split):
    assert name == "parquet" and split == "train"
    assert data_files == sorted(data_files)
    return FakeDataset(row for path in data_files for row in json.loads(Path(path).read_text()))


def load_solution_without_ml_libraries():
    transformers = types.ModuleType("transformers")
    for name in ["AutoTokenizer", "Qwen3Config", "Qwen3ForCausalLM", "Trainer",
                 "TrainingArguments", "default_data_collator", "set_seed"]:
        setattr(transformers, name, None)
    transformers.TrainerCallback = object
    datasets = types.ModuleType("datasets")
    datasets.load_dataset = fake_load_dataset
    modules = {"torch": types.ModuleType("torch"), "datasets": datasets, "transformers": transformers}
    spec = importlib.util.spec_from_file_location("hw1_solution", ROOT / "solution.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


solution = load_solution_without_ml_libraries()


class DataChecks(unittest.TestCase):
    def test_invalid_learning_rate_is_rejected_before_data_preparation(self):
        for value in ["0", "-1", "nan", "inf"]:
            with self.subTest(value=value), patch.object(sys, "argv", [
                "solution.py", "--train", "--learning-rate", value
            ]), patch.object(solution, "prepare_dataset") as prepare, contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    solution.main()
                self.assertEqual(error.exception.code, 2)
                prepare.assert_not_called()

    def test_fixed_length_and_eos_is_not_padding(self):
        def tokenizer(texts, **kwargs):
            self.assertEqual(texts, ["short", "long"])
            self.assertEqual(kwargs, {"truncation": True, "padding": "max_length",
                                     "max_length": 512, "return_attention_mask": True})
            return {"input_ids": [[11, 99] + [99] * 510, list(range(512))],
                    "attention_mask": [[1, 1] + [0] * 510, [1] * 512]}
        tokens = solution.tokenize_function({"text": ["short", "long"]}, tokenizer)
        self.assertEqual(tokens["labels"][0], [11, 99] + [-100] * 510)
        self.assertEqual(tokens["labels"][1], list(range(512)))
        self.assertTrue(all(len(row) == 512 for row in tokens["labels"]))
        self.assertEqual(tokens["input_ids"][0][2], 99)

    def test_32_shards_sorted_reload_and_first_5000_validation(self):
        original = FakeDataset(range(5017))
        with tempfile.TemporaryDirectory() as directory:
            manifest = solution.save_as_parquets(original, directory)
            self.assertEqual(len(manifest), 32)
            self.assertEqual(sum(entry["rows"] for entry in manifest), len(original))
            Path(directory, "ignore.txt").write_text("not a shard")
            Path(directory, "ignore.parquet").mkdir()
            loaded = solution.load_tokenized_dataset(directory)
            self.assertEqual(loaded.rows, original.rows)
            train, validation = solution.split_dataset(loaded)
            self.assertEqual(validation.rows, list(range(5000)))
            self.assertEqual(train.rows, list(range(5000, 5017)))
            first_hash = solution.sha256_file(Path(directory, "00000.parquet"))
            with self.assertRaises(FileExistsError):
                solution.save_as_parquets(original, directory)
            self.assertEqual(solution.sha256_file(Path(directory, "00000.parquet")), first_hash)

    def test_empty_data_and_bad_split_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                solution.load_tokenized_dataset(directory)
        with self.assertRaises(ValueError):
            solution.split_dataset(FakeDataset(range(5000)))

    def test_model_config_and_time_budget_match_assignment(self):
        def model_config(path):
            tree = ast.parse(path.read_text())
            function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "create_model")
            assignment = next(node for node in function.body if isinstance(node, ast.Assign)
                              and any(isinstance(target, ast.Name) and target.id == "MODEL_CONFIG" for target in node.targets))
            return ast.literal_eval(assignment.value)
        expected_architecture = {
            "hidden_size": 2048, "num_hidden_layers": 12, "num_attention_heads": 16,
            "num_key_value_heads": 8, "intermediate_size": 8192, "head_dim": 128,
            "hidden_act": "silu", "initializer_range": 0.02,
            "scale_attn_weights": True, "use_cache": True,
        }
        self.assertEqual(model_config(ROOT / "solution.py"), expected_architecture)
        self.assertEqual(solution.MAX_TRAINING_TIME_SECONDS, 900)
        self.assertEqual(solution.MAX_LENGTH, 512)
        self.assertEqual(solution.VALIDATION_SIZE, 5000)

    def test_timeout_does_not_run_duplicate_evaluation_or_save(self):
        callback = solution.TimeoutCallback(900)
        control = types.SimpleNamespace(should_training_stop=False, should_evaluate=False, should_save=False)
        with patch.object(solution.time, "time", side_effect=[1000, 1899, 1901]):
            callback.on_train_begin(None, None, control)
            callback.on_step_end(None, None, control)
            self.assertFalse(control.should_training_stop)
            callback.on_step_end(None, None, control)
        self.assertTrue(control.should_training_stop)
        self.assertFalse(control.should_evaluate)
        self.assertFalse(control.should_save)


if __name__ == "__main__":
    unittest.main()
