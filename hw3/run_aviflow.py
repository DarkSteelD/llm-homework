"""Compile only; submission is a separate, explicit Aviflow operation."""

from aviflow import Artifact, Input, Output, pipeline, remote
from kfp import dsl, kubernetes


@remote(cpus=1, memory_mb=1024, enable_caching=False,
        runtime_env={"base_image": "registry.k.avito.ru/avito/python:3.11.10-deb"})
def prepare(existing_inputs: Input[Artifact], payload: str, manifest_json: str,
            inputs: Output[Artifact], torch_wheel: Output[Artifact]):
    import base64
    import gzip
    import hashlib
    import json
    from pathlib import Path
    import urllib.request

    blob = base64.b64decode(payload, validate=True)
    manifest = json.loads(manifest_json)
    files = json.loads(gzip.decompress(blob))
    previous_blob = Path(existing_inputs.path).read_bytes()
    assert hashlib.sha256(previous_blob).hexdigest() == manifest["input_artifact_sha256"]
    existing = json.loads(gzip.decompress(previous_blob))
    assert set(files) == {name for name in manifest["files"] if not name.endswith(".jsonl")}
    for name, info in manifest["official_data"]["files"].items():
        content = existing["hw3/data/" + name].encode()
        assert len(content) == info["bytes"] and hashlib.sha256(content).hexdigest() == info["sha256"], name
        files["hw3/data/" + name] = content.decode()
    assert set(files) == set(manifest["files"])
    for name, content in files.items():
        assert name.startswith("hw3/") and ".." not in Path(name).parts
        assert hashlib.sha256(content.encode()).hexdigest() == manifest["files"][name]["sha256"], name
        if name.endswith(".jsonl"):
            rows = [json.loads(line) for line in content.splitlines()]
            assert len(rows) == manifest["files"][name]["rows"]
    destination = Path(inputs.path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(gzip.compress(json.dumps(files, ensure_ascii=False).encode(), mtime=0))
    print("PASS: immutable source and official train/validation/test bytes", manifest["source_commit"], flush=True)
    wheel = manifest["torch_wheel"]
    destination = Path(torch_wheel.path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with urllib.request.urlopen(wheel["url"], timeout=60) as response, destination.open("xb") as stream:
        while chunk := response.read(1024 * 1024):
            digest.update(chunk)
            stream.write(chunk)
    assert digest.hexdigest() == wheel["sha256"], "Official Torch wheel hash mismatch"
    print("PASS: official Torch 2.6.0+cu124 wheel persisted", digest.hexdigest(), flush=True)


@remote(cpus=8, gpus=1, memory_mb=65536, shared_memory_mb=16384,
        enable_caching=False,
        runtime_env={"base_image": "registry.k.avito.ru/avito/python:3.11.10-deb"})
def train(inputs: Input[Artifact], torch_wheel: Input[Artifact], manifest_json: str,
          results: Output[Artifact], weights: Output[Artifact]):
    import gzip
    import hashlib
    import importlib.metadata
    import json
    import os
    from pathlib import Path
    import subprocess
    import shutil
    import sys
    import tarfile
    import tempfile
    import time
    import traceback

    scratch = Path(tempfile.mkdtemp(prefix="hw3-aviflow-"))
    work = scratch / "work"
    work.mkdir()
    manifest = json.loads(manifest_json)
    audit = dict(succeeded=False, source_commit=manifest["source_commit"], started_unix=time.time())
    env = dict(os.environ, HF_HOME=str(scratch / "hf"), XDG_CACHE_HOME=str(scratch / "cache"),
               TMPDIR=str(scratch / "tmp"), PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MPLBACKEND="module://matplotlib_inline.backend_inline",
               PIP_INDEX_URL="https://pypi.org/simple", PIP_EXTRA_INDEX_URL="",
               PIP_CONFIG_FILE=os.devnull, PIP_NO_INPUT="1")
    for key in ("HF_HOME", "XDG_CACHE_HOME", "TMPDIR"):
        Path(env[key]).mkdir()

    def run(command, log_name):
        with (work / log_name).open("x") as log:
            process = subprocess.Popen(command, cwd=work / "hw3", env=env, text=True,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            assert process.wait() == 0, f"Failed: {command}; see {log_name}"

    try:
        assert sys.version_info[:2] == (3, 11), sys.version
        try:
            base_torch = importlib.metadata.version("torch")
        except importlib.metadata.PackageNotFoundError:
            base_torch = None
        print("BASE_RUNTIME", json.dumps(dict(python=sys.version, torch=base_torch)), flush=True)
        files = json.loads(gzip.decompress(Path(inputs.path).read_bytes()))
        assert set(files) == set(manifest["files"])
        for name, content in files.items():
            assert name.startswith("hw3/") and ".." not in Path(name).parts
            assert hashlib.sha256(content.encode()).hexdigest() == manifest["files"][name]["sha256"], name
            path = work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        (work / "manifest.json").write_text(manifest_json)
        wheel_info = manifest["torch_wheel"]
        wheel = work / "hw3" / wheel_info["filename"]
        shutil.copyfile(torch_wheel.path, wheel)
        digest = hashlib.sha256()
        with wheel.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        assert digest.hexdigest() == wheel_info["sha256"]
        python = str(scratch / "venv/bin/python")
        print("SETUP: isolated HW3 environment", flush=True)
        run([sys.executable, "-m", "venv", str(scratch / "venv")], "venv.log")
        run([python, "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir",
             "--retries", "1", "--timeout", "20", str(wheel)], "torch-setup.log")
        wheel.unlink()
        run([python, "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir",
             "--retries", "1", "--timeout", "20", "-r", "aviflow-requirements.txt"], "setup.log")
        run([python, "-m", "pip", "check"], "pip-check.log")
        run([python, "-m", "pip", "freeze"], "pip-freeze.txt")
        run([python, "-m", "ipykernel", "install", "--sys-prefix", "--name", "python3"], "kernel.log")
        run([python, "check.py", "--tokenizer"], "checks.log")
        print("EXECUTION: complete notebook, full SFT 3 epochs, fixed official splits", flush=True)
        run([python, "-u", "execute.py"], "execution.log")
        audit["succeeded"] = True
    except Exception:
        audit["error"] = traceback.format_exc()
        print(audit["error"], flush=True)
    finally:
        audit["ended_unix"] = time.time()
        (work / "audit.json").write_text(json.dumps(audit, indent=2))
        # Separate weights keep the reviewable notebook/log artifact small.
        model = work / "hw3/outputs/full_sft"
        for artifact, root, exclude in ((results, work, {"data", "full_sft"}), (weights, model, set())):
            destination = Path(artifact.path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(destination, "w:gz") as archive:
                if root.exists():
                    for path in sorted(root.rglob("*")):
                        if path.is_file() and path.suffix != ".whl" and not (set(path.relative_to(root).parts) & exclude):
                            archive.add(path, arcname=str(path.relative_to(root)), recursive=False)
                else:
                    archive.add(work / "audit.json", arcname="audit.json")


@remote(cpus=1, memory_mb=1024, enable_caching=False,
        runtime_env={"base_image": "registry.k.avito.ru/avito/python:3.11.10-deb"})
def validate(results: Input[Artifact], weights: Input[Artifact]):
    import csv
    import io
    import json
    import math
    import tarfile

    with tarfile.open(results.path, "r:gz") as archive:
        def read(name):
            return archive.extractfile(name).read().decode()

        audit = json.loads(read("audit.json"))
        assert audit["succeeded"], audit
        notebook = json.loads(read("hw3/sft_function_calling_hw.ipynb"))
        code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code" and cell["source"]]
        assert all(cell["execution_count"] is not None for cell in code)
        assert not any(output["output_type"] == "error" for cell in code for output in cell["outputs"])
        scores = list(csv.DictReader(io.StringIO(read("hw3/outputs/eval_results.csv"))))
        assert {(row["model"], row["lang"]) for row in scores} == {("base", "en"), ("base", "ru"), ("sft", "en"), ("sft", "ru")}
        for row in scores:
            for key in ("tool_set_accuracy", "exact_match"):
                value = float(row[key])
                assert math.isfinite(value) and 0 <= value <= 1
        print("PASS: all notebook cells executed; base/SFT metrics", scores, flush=True)
    with tarfile.open(weights.path, "r:gz") as archive:
        names = archive.getnames()
        state = json.load(archive.extractfile("trainer_state.json"))
        assert state["global_step"] > 0 and math.isclose(state["epoch"], 3)
        assert "config.json" in names and any(name.endswith(".safetensors") for name in names)
        assert not any("adapter" in name for name in names)
        print("PASS: full-model weights and trainer state persisted", state["global_step"], flush=True)


@pipeline(enable_caching=False)
def experiment(payload: str, manifest_json: str):
    existing = dsl.importer(
        artifact_uri="s3://linguistics-new/experiment/f71e2d27-6da8-493a-8072-c6367dec55d2/prepare/2ed25d8f-4c95-416b-8759-32616fbfef15/inputs",
        artifact_class=Artifact, reimport=False)
    staged = prepare(existing_inputs=existing.output, payload=payload, manifest_json=manifest_json)
    # shortcut: one-off staging node; remove this pin after external access or native upload is available.
    kubernetes.add_node_affinity(staged, match_fields=[dict(key="metadata.name", operator="In",
        values=["avi-ad-strange-arc-cpu-mlpl-ad-pod1-26ckc-frcv7"])])
    task = train(inputs=staged.outputs["inputs"], torch_wheel=staged.outputs["torch_wheel"], manifest_json=manifest_json)
    kubernetes.add_node_selector(task, "flavor.node.aviflow.io/type", "a100-80gb")
    validate(results=task.outputs["results"], weights=task.outputs["weights"])


if __name__ == "__main__":
    import base64
    import gzip
    import hashlib
    import json
    from pathlib import Path
    import subprocess

    root = Path(__file__).resolve().parents[1]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    source_names = ["sft_function_calling_hw.ipynb", "smart_home.py", "chat_ui.py", "check.py",
                    "execute.py", "requirements.txt", "aviflow-requirements.txt"]
    files = {"hw3/" + name: subprocess.check_output(["git", "show", commit + ":hw3/" + name], cwd=root).decode()
             for name in source_names}
    # Completed notebook outputs belong in results, outside the container arguments.
    notebook_name = "hw3/sft_function_calling_hw.ipynb"
    notebook = json.loads(files[notebook_name])
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell.update(outputs=[], execution_count=None)
    notebook["metadata"].pop("widgets", None)
    files[notebook_name] = json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"
    official = json.loads((root / "hw3/data_manifest.json").read_text())
    for name, expected in official["files"].items():
        content = (root / "source/hw3-data" / name).read_bytes()
        assert hashlib.sha256(content).hexdigest() == expected["sha256"], name
        files["hw3/data/" + name] = content.decode()
    manifest = dict(source_commit=commit, official_data=official, files={}, torch_wheel=dict(
        filename="torch-2.6.0+cu124-cp311-cp311-linux_x86_64.whl",
        url="https://download-r2.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp311-cp311-linux_x86_64.whl",
        sha256="d4c3e9a8d31a7c0fcbb9da17c31a1917e1fac26c566a4cfbd8c9568ad7cade79"))
    manifest["input_artifact_uri"] = "s3://linguistics-new/experiment/f71e2d27-6da8-493a-8072-c6367dec55d2/prepare/2ed25d8f-4c95-416b-8759-32616fbfef15/inputs"
    manifest["input_artifact_sha256"] = "ba42fa088700efc5a1720aec8ef138a266ab1d8f9fbff57bd812c4c021707d5d"
    for name, content in files.items():
        info = dict(bytes=len(content.encode()), sha256=hashlib.sha256(content.encode()).hexdigest())
        if name.endswith(".jsonl"):
            info["rows"] = len(content.splitlines())
        manifest["files"][name] = info
    output = root / "hw3/results" / ("aviflow-" + commit[:7])
    output.mkdir(parents=True, exist_ok=False)
    source = {name: content for name, content in files.items() if not name.endswith(".jsonl")}
    payload = base64.b64encode(gzip.compress(json.dumps(source, ensure_ascii=False).encode(), mtime=0)).decode()
    assert len(payload) < 40000, "Keep input data in artifacts, outside container arguments"
    manifest_json = json.dumps(manifest, separators=(",", ":"), ensure_ascii=False)
    package = output / "pipeline.yaml"
    experiment.compile(path=str(package), parameters=dict(payload=payload, manifest_json=manifest_json))
    (output / "compile_manifest.json").write_text(json.dumps(dict(
        **manifest, pipeline_sha256=hashlib.sha256(package.read_bytes()).hexdigest(),
        namespace="students", queue="default", gpu="a100-80gb", payload_bytes=len(payload)), indent=2))
    print(package)
