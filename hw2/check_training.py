"""CPU-only invariants: python hw2/check_training.py; no ML imports or downloads."""

import __future__
import ast
import hashlib
import json
from pathlib import Path
from typing import Any


def main():
    source = Path(__file__).with_name("train.py")
    tree = ast.parse(source.read_text())
    protected_names = {
        "prepare_data", "CausalCollator", "BenchmarkTrainer", "Benchmark", "evaluate",
        "MODEL_CONFIG", "TRAINING_CONFIG",
    }
    protected = {}
    definitions = []
    for node in tree.body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        if name in protected_names:
            protected[name] = ast.dump(node, include_attributes=False)
        if name in {"MODEL_CONFIG", "TRAINING_CONFIG", "RECIPES", "experiment_config"}:
            definitions.append(node)
    entrypoint = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    for node in entrypoint.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in {"config", "model"}:
                protected["main." + node.targets[0].id] = ast.dump(node, include_attributes=False)
    # SHA256 of these AST nodes in the original supplied starter, independent of whitespace.
    digest = hashlib.sha256(json.dumps(protected, sort_keys=True).encode()).hexdigest()
    assert digest == "7770405b739d8d385b2bb3f1e2b0180bec275e713a286ac3eba68fd33b91ae34", "Starter invariants changed"

    namespace = {"Any": Any, "Path": Path}
    code = compile(ast.Module(body=definitions, type_ignores=[]), str(source), "exec",
                   flags=__future__.annotations.compiler_flag)
    exec(code, namespace)
    baseline = namespace["TRAINING_CONFIG"]
    recipe_config = namespace["experiment_config"]
    attention, resolved = recipe_config("baseline")
    assert attention == "sdpa" and resolved == baseline
    assert len(namespace["RECIPES"]) == 9
    permitted_changes = {"output_dir", "per_device_train_batch_size", "gradient_accumulation_steps",
                         "packing", "padding_free", "use_liger_kernel"}
    for recipe in namespace["RECIPES"]:
        attention, resolved = recipe_config(recipe, Path("results") / recipe)
        changed = {key for key in baseline if baseline[key] != resolved[key]}
        assert changed <= permitted_changes, (recipe, changed)
        assert resolved["per_device_train_batch_size"] * resolved["gradient_accumulation_steps"] == 64
        assert resolved["output_dir"] == str(Path("results") / recipe)
        if resolved["packing"] or resolved["padding_free"]:
            assert attention == "flash_attention_2", "Packing/padding-free requires document-aware FlashAttention"
    assert recipe_config("batch64")[1]["gradient_accumulation_steps"] == 1
    assert recipe_config("fa2-padding-free")[1]["padding_free"]
    assert not recipe_config("fa2-padding-free")[1]["packing"]
    assert recipe_config("fa2-packing-liger-batch64")[1]["per_device_train_batch_size"] == 64
    assert recipe_config("fa2-packing-liger-batch64")[1]["use_liger_kernel"]
    assert recipe_config("liger")[1]["use_liger_kernel"]
    assert recipe_config("fa2-packing")[1]["packing"]
    assert recipe_config("fa2-packing-liger")[1]["packing"]
    assert recipe_config("fa2-packing-liger")[1]["use_liger_kernel"]
    assert baseline["per_device_train_batch_size"] == 32 and not baseline["packing"]
    print("OK: starter metrics/data/model/config unchanged; all recipes preserve training invariants")


if __name__ == "__main__":
    main()
