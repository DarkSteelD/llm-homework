"""Compile one A100 experiment; submission is a separate Aviflow operation."""

from aviflow import Artifact, Input, Output, pipeline, remote
from kfp import dsl, kubernetes


@remote(cpus=4, memory_mb=16384, enable_caching=False,
        runtime_env={"base_image": "registry.k.avito.ru/avito/python:3.11.10-deb"})
def prepare(manifest_json: str, cache: Output[Artifact]):
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys
    import tarfile
    import tempfile

    manifest = json.loads(manifest_json)
    scratch = Path(tempfile.mkdtemp(prefix="hw4-prepare-"))
    hf = Path("/tmp/hw4-hf")
    hf.mkdir(exist_ok=False)
    env = dict(os.environ, HF_HOME=str(hf), HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
               HF_HUB_DISABLE_XET="1", HF_HUB_ETAG_TIMEOUT="30", HF_HUB_DOWNLOAD_TIMEOUT="120",
               PIP_INDEX_URL="https://pypi.org/simple", PIP_EXTRA_INDEX_URL="",
               PIP_CONFIG_FILE=os.devnull, PIP_NO_INPUT="1", PYTHONUNBUFFERED="1")
    python = str(scratch / "venv/bin/python")
    subprocess.run([sys.executable, "-m", "venv", str(scratch / "venv")], check=True, env=env)
    subprocess.run([python, "-m", "pip", "install", "--disable-pip-version-check",
                    "--retries", "2", "--timeout", "45", "huggingface_hub==0.34.4",
                    "datasets==3.6.0"], check=True, env=env)
    code = '''
import json, sys
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import snapshot_download
m = json.loads(sys.argv[1])
model = snapshot_download(m["model_id"], revision=m["model_revision"], max_workers=4,
    allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "tokenizer.model"])
assert any(Path(model).glob("*.safetensors"))
data = load_dataset(m["dataset_id"], "split", revision=m["dataset_revision"])
counts = {name: len(split) for name, split in data.items()}
assert counts == {"train": 16000, "validation": 2000, "test": 2000}, counts
print("PREFETCH_OK", json.dumps(dict(model=model, counts=counts)), flush=True)
'''
    subprocess.run([python, "-c", code, manifest_json], check=True, env=env)
    (hf / "prefetch_manifest.json").write_text(manifest_json)
    destination = Path(cache.path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Model tensors are already dense binary data; no compression keeps CPU staging short.
    with tarfile.open(destination, "w") as archive:
        archive.add(hf, arcname="hf")
    print("CACHE_ARTIFACT_BYTES", destination.stat().st_size, flush=True)


@remote(cpus=8, gpus=1, memory_mb=65536, shared_memory_mb=16384,
        enable_caching=False,
        runtime_env={"base_image": "registry.k.avito.ru/avito/python:3.11.10-deb"})
def experiment(cache: Input[Artifact], torch_wheel: Input[Artifact], payload: str,
               manifest_json: str, results: Output[Artifact], weights: Output[Artifact]):
    import base64
    import gzip
    import hashlib
    import json
    import os
    from pathlib import Path
    import shutil
    import subprocess
    import sys
    import tarfile
    import tempfile
    import time
    import traceback

    scratch = Path(tempfile.mkdtemp(prefix="hw4-experiment-"))
    work = scratch / "work"
    work.mkdir()
    manifest = json.loads(manifest_json)
    audit = dict(succeeded=False, source_commit=manifest["source_commit"], started_unix=time.time())
    env = dict(os.environ, HF_HOME="/tmp/hw4-hf", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               HF_HUB_DISABLE_IMPLICIT_TOKEN="1", PYTHONUNBUFFERED="1",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="1",
               MPLBACKEND="Agg", PIP_INDEX_URL="https://pypi.org/simple", PIP_EXTRA_INDEX_URL="",
               PIP_CONFIG_FILE=os.devnull, PIP_NO_INPUT="1", TMPDIR=str(scratch / "tmp"))
    Path(env["TMPDIR"]).mkdir()

    def run(command, log_name):
        with (work / log_name).open("x") as log:
            process = subprocess.Popen(command, cwd=work, env=env, text=True,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            assert process.wait() == 0, f"Command failed; see {log_name}"

    try:
        assert sys.version_info[:2] == (3, 11), sys.version
        files = json.loads(gzip.decompress(base64.b64decode(payload, validate=True)))
        assert set(files) == set(manifest["files"])
        for name, content in files.items():
            assert Path(name).name == name and name not in {"", ".", ".."}
            assert hashlib.sha256(content.encode()).hexdigest() == manifest["files"][name]["sha256"], name
            (work / name).write_text(content)
        (work / "source_manifest.json").write_text(manifest_json)
        with tarfile.open(cache.path, "r:") as archive:
            archive.extractall(scratch, filter="data")
        assert not Path(env["HF_HOME"]).exists()
        shutil.move(str(scratch / "hf"), env["HF_HOME"])
        assert json.loads((Path(env["HF_HOME"]) / "prefetch_manifest.json").read_text()) == manifest
        wheel = work / manifest["torch_wheel"]["filename"]
        shutil.copyfile(torch_wheel.path, wheel)
        with wheel.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == manifest["torch_wheel"]["sha256"]
        python = str(scratch / "venv/bin/python")
        run([sys.executable, "-m", "venv", str(scratch / "venv")], "venv.log")
        run([python, "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir",
             "--retries", "2", "--timeout", "45", str(wheel)], "torch-setup.log")
        wheel.unlink()
        run([python, "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir",
             "--retries", "2", "--timeout", "45", "-r", "requirements.txt"], "setup.log")
        run([python, "-m", "pip", "check"], "pip-check.log")
        run([python, "-m", "pip", "freeze"], "pip-freeze.txt")
        run([python, "-c", "import torch; assert torch.cuda.device_count()==1; "
             "p=torch.cuda.get_device_properties(0); assert 'A100' in p.name and p.total_memory>79*2**30; "
             "print(p, torch.__version__, torch.version.cuda, flush=True)"], "gpu-preflight.log")
        run([python, "check.py", "--tokenizer"], "checks.log")
        run([python, "-u", "experiment.py", "--output", "results", "--weights-dir", "weights"], "execution.log")
        audit["succeeded"] = True
    except Exception:
        audit["error"] = traceback.format_exc()
        print(audit["error"], flush=True)
    finally:
        audit["ended_unix"] = time.time()
        (work / "audit.json").write_text(json.dumps(audit, indent=2))
        for artifact, root, mode in ((results, work, "w:gz"), (weights, work / "weights", "w")):
            destination = Path(artifact.path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(destination, mode) as archive:
                if root.exists():
                    for path in sorted(root.rglob("*")):
                        relative = path.relative_to(root)
                        if root == work and (set(relative.parts) & {"weights", "data", "__pycache__"}):
                            continue
                        if path.is_file() and path.suffix != ".whl":
                            archive.add(path, arcname=str(relative), recursive=False)
                else:
                    archive.add(work / "audit.json", arcname="audit.json")
            print("OUTPUT_ARTIFACT", artifact.path, destination.stat().st_size, flush=True)


@remote(cpus=1, memory_mb=1024, enable_caching=False,
        runtime_env={"base_image": "registry.k.avito.ru/avito/python:3.11.10-deb"})
def validate(results: Input[Artifact]):
    import json
    import tarfile

    with tarfile.open(results.path, "r:gz") as archive:
        audit = json.load(archive.extractfile("audit.json"))
        assert audit["succeeded"], audit
        metrics = [name for name in archive.getnames() if name.endswith("/metrics.json")]
        assert len(metrics) >= 7, metrics
        for name in metrics:
            assert json.load(archive.extractfile(name)), name
        assert "results/data_manifest.json" in archive.getnames()
        print("PASS: completed experiment with seven metric files and common dataset manifest", flush=True)


@pipeline(enable_caching=False)
def homework(payload: str, manifest_json: str):
    wheel = dsl.importer(artifact_uri="s3://linguistics-new/experiment/f8561448-8ec2-4313-b6e9-0322e688fe1d/prepare/9a0a6309-2fac-4376-ada0-ccfa7b5c15ee/torch_wheel",
                         artifact_class=Artifact, reimport=False)
    cache = prepare(manifest_json=manifest_json)
    task = experiment(cache=cache.output, torch_wheel=wheel.output, payload=payload, manifest_json=manifest_json)
    kubernetes.add_node_selector(task, "flavor.node.aviflow.io/type", "a100-80gb")
    validate(results=task.outputs["results"])


if __name__ == "__main__":
    import base64
    import gzip
    import hashlib
    import importlib.metadata
    import json
    from pathlib import Path
    import subprocess

    root = Path(__file__).resolve().parents[1]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    files = {}
    for name in ("experiment.py", "check.py", "requirements.txt", "run_aviflow.py"):
        committed = subprocess.check_output(["git", "show", f"{commit}:hw4_lora/{name}"], cwd=root)
        assert committed == (root / "hw4_lora" / name).read_bytes(), f"Commit {name} before compiling"
        files[name] = committed.decode()
    manifest = dict(source_commit=commit, model_id="Qwen/Qwen2.5-1.5B-Instruct",
                    model_revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306", dataset_id="dair-ai/emotion",
                    dataset_revision="cab853a1dbdf4c42c2b3ef2173804746df8825fe",
                    files={name: dict(bytes=len(content.encode()), sha256=hashlib.sha256(content.encode()).hexdigest())
                           for name, content in files.items()},
                    torch_wheel=dict(filename="torch-2.6.0+cu124-cp311-cp311-linux_x86_64.whl",
                                     sha256="d4c3e9a8d31a7c0fcbb9da17c31a1917e1fac26c566a4cfbd8c9568ad7cade79"))
    payload = base64.b64encode(gzip.compress(json.dumps(files, ensure_ascii=False).encode(), mtime=0)).decode()
    assert len(payload) < 40000, "Keep data and models in artifacts, outside container arguments"
    output = root / "hw4_lora/results" / ("aviflow-" + commit[:7])
    output.mkdir(parents=True, exist_ok=False)
    package = output / "pipeline.yaml"
    homework.compile(path=str(package), parameters=dict(payload=payload, manifest_json=json.dumps(manifest)))
    (output / "compile_manifest.json").write_text(json.dumps(dict(
        **manifest, pipeline_sha256=hashlib.sha256(package.read_bytes()).hexdigest(),
        namespace="students", queue="default", gpu="a100-80gb", payload_bytes=len(payload),
        compiler_versions={name: importlib.metadata.version(name) for name in ("aviflow", "kfp", "kfp-kubernetes")}), indent=2))
    print(package)
