"""Compile only: python hw2/run_aviflow.py (Aviflow SDK environment required)."""

from aviflow import Artifact, Input, Output, pipeline, remote
from kfp import kubernetes


@remote(cpus=8, gpus=1, memory_mb=65536, shared_memory_mb=16384,
        enable_caching=False,
        runtime_env={"base_image": "registry.k.avito.ru/avito/python:3.11.10-deb"})
def benchmark(source_code: str, source_sha256: str, runtime_pins: str,
              expected_data: str, results: Output[Artifact]) -> str:
    import hashlib
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys
    import tarfile
    import tempfile
    import time
    import traceback

    scratch = Path(tempfile.mkdtemp(prefix="hw2-aviflow-"))
    bundle = scratch / "results"
    bundle.mkdir()
    (bundle / "logs").mkdir()
    (bundle / "runs").mkdir()
    recipes = ["baseline", "fa2-padding-free", "fa2-packing-liger-batch64", "batch16",
               "fa2", "liger", "fa2-packing", "fa2-packing-liger"]
    audit = dict(all_eight_succeeded=False, source_commit="0d715a380539a4b3a1d4924cff392c54b715f639",
                 source_sha256=source_sha256, recipes=recipes, runs=[])
    env = dict(os.environ, TMPDIR=str(scratch / "tmp"), HF_HOME=str(scratch / "hf"),
               XDG_CACHE_HOME=str(scratch / "cache"), PYTHONUNBUFFERED="1",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PIP_INDEX_URL="https://pypi.org/simple", PIP_NO_INPUT="1")
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    for directory in (env["TMPDIR"], env["HF_HOME"], env["XDG_CACHE_HOME"]):
        Path(directory).mkdir()
    recorded_env = {key: env[key] for key in ("TMPDIR", "HF_HOME", "XDG_CACHE_HOME", "PYTHONUNBUFFERED",
                    "TOKENIZERS_PARALLELISM", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "CUDA_VISIBLE_DEVICES")}
    try:
        source_code, runtime_pins = json.loads(source_code), json.loads(runtime_pins)
        assert sys.version_info[:2] == (3, 11), sys.version
        assert hashlib.sha256(source_code.encode()).hexdigest() == source_sha256
        assert source_sha256 == "93879788b9fbd1bac4990cab7b0d638895c2402f18ebfda910d39182b413d7e1"
        source = bundle / "train.py"
        source.write_text(source_code)
        (bundle / "requirements.txt").write_text(runtime_pins)
        (bundle / "expected_data.json").write_text(expected_data)
        python = scratch / "venv/bin/python"
        print("SETUP: fresh Python 3.11 environment and exact runtime pins", flush=True)
        with (bundle / "logs/setup.log").open("x") as log:
            subprocess.run([sys.executable, "-m", "venv", str(scratch / "venv")], env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
            subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check",
                            "--no-cache-dir", "-r", str(bundle / "requirements.txt")], env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
            subprocess.run([str(python), "-m", "pip", "check"], env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        # This process exits before training, releasing its CUDA preflight context.
        preparation = r'''
from array import array
import hashlib, importlib.metadata, importlib.util, json, os
from pathlib import Path
import struct, sys
import torch
from flash_attn import flash_attn_func
from datasets import load_from_disk

bundle, data = map(Path, sys.argv[1:])
expected = json.loads((bundle / "expected_data.json").read_text())
pins = {}
for line in (bundle / "requirements.txt").read_text().splitlines():
    line = line.strip()
    if not line or line.startswith(("#", "--")):
        continue
    if " @ " in line:
        name, url = line.split(" @ ", 1)
        assert name == "flash-attn" and url == "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/flash_attn-2.7.3+cu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
        version = "2.7.3"
    else:
        name, version = line.split("==")
    assert name not in pins
    pins[name] = version
assert len(pins) == 61
versions = {name: importlib.metadata.version(name) for name in pins}
assert versions == pins, {name: (pins[name], versions[name]) for name in pins if pins[name] != versions[name]}
assert sys.version_info[:2] == (3, 11)
assert torch.__version__ == "2.6.0+cu124" and torch.version.cuda == "12.4"
assert torch._C._GLIBCXX_USE_CXX11_ABI is False
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
gpu = torch.cuda.get_device_properties(0)
assert "A100" in gpu.name and gpu.total_memory >= 79 * 2**30
hardware = dict(name=gpu.name, uuid=str(gpu.uuid), memory_bytes=gpu.total_memory)
q = torch.randn(1, 4, 2, 128, device="cuda", dtype=torch.bfloat16)
attention = flash_attn_func(q, q, q, causal=True)
torch.cuda.synchronize()
assert attention.shape == q.shape and torch.isfinite(attention).all().item()
(bundle / "runtime.json").write_text(json.dumps(dict(python=sys.version, versions=versions,
    cuda=torch.version.cuda, cxx11_abi=torch._C._GLIBCXX_USE_CXX11_ABI, gpu=hardware), indent=2))
spec = importlib.util.spec_from_file_location("hw2_train", bundle / "train.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
data.mkdir(parents=True, exist_ok=False)
module.DATA = data
module.prepare_data()
dataset = load_from_disk(str(data / "dataset"))
columns = ["input_ids", "article_id", "paragraph_index"]
observed = {}
for name, split in dataset.items():
    assert split.column_names == columns
    hashes = {key: hashlib.sha256() for key in columns + ["combined_rows"]}
    rows = tokens = 0
    for batch in split.iter(batch_size=1024):
        for ids, article, paragraph in zip(batch["input_ids"], batch["article_id"], batch["paragraph_index"], strict=True):
            packed = array("I", ids)
            assert packed.itemsize == 4 and isinstance(article, str) and isinstance(paragraph, int)
            if sys.byteorder != "little":
                packed.byteswap()
            a = struct.pack("<I", len(ids)) + packed.tobytes()
            encoded = article.encode("utf-8")
            b = struct.pack("<I", len(encoded)) + encoded
            c = struct.pack("<q", paragraph)
            for key, record in zip(columns + ["combined_rows"], [a, b, c, a + b + c]):
                hashes[key].update(record)
            rows += 1
            tokens += len(ids)
    actual = dict(rows=rows, fingerprint=split._fingerprint, features=split.features.to_dict(),
                  columns=split.column_names, input_tokens=tokens,
                  sha256={key: value.hexdigest() for key, value in hashes.items()})
    observed[name] = actual
    for key, value in actual.items():
        assert value == expected["splits"][name][key], (name, key, value, expected["splits"][name][key])
assert set(observed) == set(expected["splits"])
tokenizer = {p.name: dict(bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
             for p in sorted((data / "tokenizer").iterdir()) if p.is_file()}
assert tokenizer == expected["tokenizer_files"], "Tokenizer bytes changed"
(bundle / "prepared_data.json").write_text(json.dumps(dict(splits=observed, tokenizer_files=tokenizer,
    verified=True), indent=2))
print("PASS: exact runtime, A100, all columns/order, counts/fingerprints and tokenizer files", flush=True)
'''
        (bundle / "prepare_and_verify.py").write_text(preparation)
        data = scratch / "data/hw2"
        print("PREPARATION: pinned Wikipedia/tokenizer, exact content verification", flush=True)
        with (bundle / "logs/preparation.log").open("x") as log:
            subprocess.run([str(python), "-u", str(bundle / "prepare_and_verify.py"), str(bundle), str(data)],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        hardware = json.loads((bundle / "runtime.json").read_text())["gpu"]
        uuid = "GPU-" + hardware["uuid"].removeprefix("GPU-")
        audit.update(gpu=hardware, data_verified=True, runtime_verified=True)
        baseline = None
        for recipe in recipes:
            output = bundle / "runs" / recipe
            log_path = bundle / "logs" / (recipe + ".log")
            assert not output.exists() and not log_path.exists()
            guard = subprocess.run(["nvidia-smi", "-i", uuid, "--query-compute-apps=pid",
                                    "--format=csv,noheader,nounits"], text=True, capture_output=True, check=True)
            assert not guard.stdout.strip(), "Assigned GPU has another compute process: " + guard.stdout
            command = [str(python), "-u", str(source), "--experiment", recipe, "--seconds", "300",
                       "--data-dir", str(data), "--output-dir", str(output)]
            started = time.time()
            with log_path.open("x") as log:
                process = subprocess.Popen(command, env=env, cwd=scratch, stdout=log, stderr=subprocess.STDOUT)
                print("START", recipe, "PID", process.pid, "LOG", log_path, flush=True)
                code = process.wait()
            output.mkdir(parents=True, exist_ok=True)
            execution = dict(command=command, source_commit=audit["source_commit"], source_sha256=source_sha256,
                             environment=recorded_env, pid=process.pid, start_unix=started, end_unix=time.time(),
                             exit_code=code, gpu=hardware)
            (output / "execution.json").write_text(json.dumps(execution, indent=2))
            (output / "exit_code.txt").write_text(str(code) + "\n")
            item = dict(recipe=recipe, exit_code=code, succeeded=False)
            try:
                assert code == 0, "Training process failed"
                summary = json.loads((output / "summary.json").read_text())
                actual = json.loads((output / "actual_config.json").read_text())
                steps = json.loads((output / "benchmark_steps.json").read_text())
                trainer = json.loads((output / "trainer_state.json").read_text())
                assert summary["train_seconds"] >= 300 and actual["train_seconds"] == 300
                assert summary["optimizer_steps"] == len(steps) == trainer["global_step"]
                assert summary["validation_target_tokens"] == 50694
                assert actual["gpu"] == hardware
                expected = json.loads(expected_data)
                assert actual["dataset"] == {name: {key: value[key] for key in ("rows", "fingerprint")}
                                             for name, value in expected["splits"].items()}
                fixed = dict(actual["training_arguments"])
                for key in ("output_dir", "logging_dir", "per_device_train_batch_size", "gradient_accumulation_steps",
                            "packing", "padding_free", "use_liger_kernel"):
                    fixed.pop(key)
                signature = dict(arguments=fixed, model=actual["model_config"], versions=actual["versions"], gpu=actual["gpu"])
                if baseline is None:
                    assert recipe == "baseline"
                    baseline = signature
                assert signature == baseline, "Fixed training conditions changed"
                item.update(succeeded=True, summary=summary)
            except Exception as error:
                item["error"] = repr(error)
            audit["runs"].append(item)
            print("END", json.dumps(item), flush=True)
        audit["all_eight_succeeded"] = len(audit["runs"]) == 8 and all(run["succeeded"] for run in audit["runs"])
    except Exception:
        audit["error"] = traceback.format_exc()
        print(audit["error"], flush=True)
    finally:
        (bundle / "audit.json").write_text(json.dumps(audit, indent=2))
        destination = Path(results.path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            with tarfile.open(fileobj=stream, mode="w:gz") as archive:
                archive.add(bundle, arcname="results")
    return json.dumps(dict(all_eight_succeeded=audit["all_eight_succeeded"], completed=len(audit["runs"])))


@remote(cpus=1, memory_mb=1024, enable_caching=False,
        runtime_env={"base_image": "registry.k.avito.ru/avito/python:3.11.10-deb"})
def validate(results: Input[Artifact]):
    import json
    import math
    import tarfile

    with tarfile.open(results.path, "r:gz") as archive:
        def read(path):
            return json.load(archive.extractfile("results/" + path))

        audit = read("audit.json")
        assert audit["all_eight_succeeded"], audit
        assert len(audit["runs"]) == 8
        required = ["baseline", "fa2-padding-free", "fa2-packing-liger-batch64", "batch16",
                    "fa2", "liger", "fa2-packing", "fa2-packing-liger"]
        assert audit["recipes"] == [run["recipe"] for run in audit["runs"]] == required
        uuids = set()
        for run in audit["runs"]:
            prefix = "runs/" + run["recipe"] + "/"
            execution, actual, summary = [read(prefix + name + ".json")
                                          for name in ("execution", "actual_config", "summary")]
            steps, state = read(prefix + "benchmark_steps.json"), read(prefix + "trainer_state.json")
            assert run["succeeded"] and run["exit_code"] == execution["exit_code"] == 0
            assert summary["train_seconds"] >= 300 and actual["train_seconds"] == 300
            assert actual["experiment"] == run["recipe"]
            assert len(steps) == summary["optimizer_steps"] == state["global_step"]
            assert math.isclose(summary["train_seconds"], steps[-1]["elapsed_seconds"], rel_tol=1e-12)
            assert summary["target_tokens"] == sum(step["target_tokens"] for step in steps)
            measured = steps[10:]
            assert measured and summary["validation_target_tokens"] == 50694
            speed = sum(step["target_tokens"] for step in measured) / sum(step["step_seconds"] for step in measured)
            assert math.isfinite(speed) and math.isclose(summary["tokens_per_second"], speed, rel_tol=1e-12)
            assert math.isfinite(summary["validation_loss"])
            assert actual["gpu"] == execution["gpu"] == audit["gpu"]
            assert execution["source_sha256"] == audit["source_sha256"]
            uuids.add(actual["gpu"]["uuid"])
        assert len(uuids) == 1
    print("PASS: eight successful 300s runs, one GPU UUID, raw benchmark metrics verified")


@pipeline(enable_caching=False)
def experiment(source_code: str, source_sha256: str, runtime_pins: str, expected_data: str):
    task = benchmark(source_code=source_code, source_sha256=source_sha256,
                     runtime_pins=runtime_pins, expected_data=expected_data)
    kubernetes.add_node_selector(task, "flavor.node.aviflow.io/type", "a100-80gb")
    validate(results=task.outputs["results"])


if __name__ == "__main__":
    import hashlib
    import json
    from pathlib import Path
    import subprocess

    root = Path(__file__).resolve().parents[1]
    commit = "0d715a380539a4b3a1d4924cff392c54b715f639"
    source = subprocess.check_output(["git", "show", commit + ":hw2/train.py"], cwd=root).decode()
    digest = hashlib.sha256(source.encode()).hexdigest()
    assert digest == "93879788b9fbd1bac4990cab7b0d638895c2402f18ebfda910d39182b413d7e1"
    expected = root / "hw2/results/aviflow-300/expected_data.json"
    manifest = json.loads(expected.read_text())
    assert manifest["source_commit"] == commit and manifest["source_sha256"] == digest
    output = expected.with_name("pipeline.yaml")
    assert not output.exists(), "Compiled pipeline already exists; preserve it for review"
    # KFP's header comments require defaults without literal newlines.
    experiment.compile(path=str(output), parameters=dict(source_code=json.dumps(source), source_sha256=digest,
                       runtime_pins=json.dumps((root / "hw2/aviflow-requirements.txt").read_text()),
                       expected_data=json.dumps(manifest, separators=(",", ":"))))
    print(output)
