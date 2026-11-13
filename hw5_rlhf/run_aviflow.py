"""Compile the HW5 experiment from an immutable, checksummed worktree snapshot."""

from aviflow import Artifact, Input, Output, pipeline, remote
from kfp import kubernetes


IMAGE = (
    "registry.k.avito.ru/dockerhub-replica/vllm/vllm-openai:v0.22.0-cu129"
    "@sha256:14f7be59bea024f60a7cb7076ce5666d7c72751354a3db22cb713af28cffa2cf"
)


@remote(cpus=1, memory_mb=1024, enable_caching=False)
def stage_benchmark(first: str, second: str, staged: Output[Artifact]):
    from pathlib import Path

    destination = Path(staged.path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(first + second, encoding="ascii")


@remote(
    cpus=8,
    gpus=1,
    memory_mb=65536,
    shared_memory_mb=16384,
    enable_caching=False,
    runtime_env={"base_image": IMAGE},
)
def experiment(
    source_payload: str,
    benchmark_first: Input[Artifact],
    benchmark_second: Input[Artifact],
    manifest_json: str,
    result_archive: Output[Artifact],
):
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

    manifest = json.loads(manifest_json)
    work = Path(tempfile.mkdtemp(prefix="hw5-rlhf-"))
    logs = work / "logs"
    logs.mkdir()
    (work / "source_manifest.json").write_text(manifest_json + "\n", encoding="utf-8")
    cache = work / "cache"
    cache.mkdir()
    env = dict(
        os.environ,
        HF_HOME=str(cache),
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_XET="1",
        HF_HUB_DOWNLOAD_TIMEOUT="120",
        VLLM_CACHE_ROOT=str(cache / "vllm"),
        TRITON_CACHE_DIR=str(cache / "triton"),
        PYTHONUNBUFFERED="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        TORCH_CUDA_ARCH_LIST="8.0",
        NVIDIA_REQUIRE_CUDA="cuda>=12.0",
        UV_NO_CONFIG="1",
        UV_DEFAULT_INDEX="https://pypi.org/simple",
    )
    audit = {"succeeded": False, "started_unix": time.time(), "stage": "verify_source"}

    def run(command, stage):
        audit["stage"] = stage
        print("START", stage, flush=True)
        with (logs / f"{stage}.log").open("x", encoding="utf-8") as stream:
            process = subprocess.Popen(
                command, cwd=work, env=env, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, errors="replace",
            )
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
                stream.flush()
            if process.wait() != 0:
                raise subprocess.CalledProcessError(process.returncode, command)
        print("COMPLETE", stage, flush=True)

    def python(stage, script, *arguments):
        run([sys.executable, "-u", script, *arguments], stage)

    try:
        payload = json.loads(gzip.decompress(base64.b64decode(source_payload, validate=True)))
        sources = {name: base64.b64decode(encoded, validate=True) for name, encoded in payload.items()}
        benchmark_payload = "".join(
            Path(artifact.path).read_text(encoding="ascii")
            for artifact in (benchmark_first, benchmark_second)
        )
        sources["bfcl.jsonl"] = gzip.decompress(base64.b64decode(benchmark_payload, validate=True))
        if sources.keys() != manifest["files"].keys():
            raise ValueError("Source payload filenames differ from the manifest")
        for name, content in sources.items():
            if not name or Path(name).name != name or name in {".", ".."}:
                raise ValueError(f"Invalid source filename: {name!r}")
            actual = {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
            if actual != manifest["files"][name]:
                raise ValueError(f"Source bytes differ from the manifest: {name}")
            (work / name).write_bytes(content)

        if sys.version_info < (3, 12):
            raise RuntimeError(f"The official evaluator requires Python 3.12+: {sys.version}")
        dockerfile = sources["Dockerfile"].decode("utf-8").replace("\\\n", "")
        build_commands = [line[4:] for line in dockerfile.splitlines() if line.startswith("RUN ")]
        if len(build_commands) != 3 or build_commands[0] != "apt-get purge -y cuda-compat-12-9":
            raise ValueError("Unexpected build commands in the official Dockerfile")
        for step, command in enumerate(build_commands, start=1):
            run(["bash", "-euo", "pipefail", "-c", command], f"dockerfile-{step}")
        run(["uv", "pip", "freeze", "--system"], "runtime-versions")
        python(
            "gpu-preflight", "-c",
            "import torch; import vllm; import trl; "
            "assert torch.cuda.device_count() == 1; "
            "p = torch.cuda.get_device_properties(0); "
            "assert 'A100' in p.name and p.total_memory > 79 * 2**30; "
            "print(p, torch.__version__, torch.version.cuda, vllm.__version__, trl.__version__)",
        )
        python("prepare", "prepare.py", "--output", "data/prepared", "--seed", "42",
               "--max-prompt-tokens", "1536")
        python("evaluate-base", "evaluate.py", "--output", "results/base")

        for variant in manifest["variants"]:
            output = f"results/{variant}"
            checkpoint = f"checkpoints/{variant}"
            python(
                f"train-{variant}", "train.py", "--data-dir", "data/prepared", "--variant", variant,
                "--output", output, "--export", checkpoint, "--max-steps", str(manifest["max_steps"]),
            )
            python(f"evaluate-{variant}", "evaluate.py", checkpoint, "--output", output)
            shutil.rmtree(work / checkpoint)

        python("verify", "verify.py", "--official", ".", "--results", "results")
        audit.update(succeeded=True, stage="complete")
    except Exception:
        audit["error"] = traceback.format_exc()
        print(audit["error"], flush=True)
    finally:
        audit["finished_unix"] = time.time()
        (work / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        destination = Path(result_archive.path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        paths = [work / "audit.json", work / "source_manifest.json"]
        for directory in (logs, work / "results"):
            paths.extend(path for path in directory.rglob("*") if path.is_file())
        paths.extend(path for path in (work / "data/prepared").glob("*.json") if path.is_file())
        with tarfile.open(destination, "w:gz") as archive:
            for path in sorted(paths):
                relative = path.relative_to(work)
                if path.suffix in {".safetensors", ".pt", ".pth", ".bin"} or "adapter" in path.name:
                    continue
                archive.add(path, arcname=str(relative), recursive=False)
        print("RESULT_ARCHIVE", destination, destination.stat().st_size, flush=True)


@remote(cpus=1, memory_mb=1024, enable_caching=False)
def validate(result_archive: Input[Artifact]):
    import json
    import tarfile

    with tarfile.open(result_archive.path, "r:gz") as archive:
        audit = json.load(archive.extractfile("audit.json"))
        if not audit["succeeded"]:
            raise RuntimeError(f"HW5 stopped at {audit['stage']}: {audit.get('error')}")
        manifest = json.load(archive.extractfile("source_manifest.json"))
        for variant in ["base", *manifest["variants"]]:
            metrics = json.load(archive.extractfile(f"results/{variant}/metrics.json"))
            if not 0 <= metrics["overall"] <= 1:
                raise ValueError(f"Invalid official score for {variant}: {metrics['overall']}")
            if sum(1 for _ in archive.extractfile(f"results/{variant}/predictions.jsonl")) != 350:
                raise ValueError(f"Expected 350 predictions for {variant}")
        print("PASS: all four runs completed the 350-example official evaluation", flush=True)


@pipeline(enable_caching=False)
def homework(
    source_payload: str,
    benchmark_part_1: str,
    benchmark_part_2: str,
    benchmark_part_3: str,
    benchmark_part_4: str,
    manifest_json: str,
):
    first = stage_benchmark(first=benchmark_part_1, second=benchmark_part_2)
    second = stage_benchmark(first=benchmark_part_3, second=benchmark_part_4)
    task = experiment(
        source_payload=source_payload,
        benchmark_first=first.outputs["staged"],
        benchmark_second=second.outputs["staged"],
        manifest_json=manifest_json,
    )
    kubernetes.add_node_selector(task, "flavor.node.aviflow.io/type", "a100-80gb")
    task.set_env_variable("NVIDIA_REQUIRE_CUDA", "cuda>=12.0")
    validate(result_archive=task.outputs["result_archive"])


def main():
    import argparse
    import base64
    import gzip
    import hashlib
    import importlib.metadata
    import json
    from pathlib import Path
    import subprocess

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-steps", type=int, default=48)
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")

    homework_dir = Path(__file__).resolve().parent
    root = homework_dir.parent
    official = root / "source/hw5"
    sources = {
        name: (homework_dir / name).read_bytes()
        for name in ("configs.json", "prepare.py", "reward.py", "train.py", "verify.py", "run_aviflow.py")
    }
    sources.update({name: (official / name).read_bytes() for name in ("Dockerfile", "evaluate.py", "bfcl.jsonl")})
    config = json.loads(sources["configs.json"])
    manifest = {
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "files": {
            name: {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
            for name, content in sources.items()
        },
        "image": IMAGE,
        "model": config["model"],
        "model_revision": config["model_revision"],
        "variants": list(config["variants"]),
        "max_steps": args.max_steps,
    }
    benchmark = sources.pop("bfcl.jsonl")
    encoded_sources = {name: base64.b64encode(content).decode() for name, content in sources.items()}
    source_payload = base64.b64encode(gzip.compress(json.dumps(encoded_sources).encode(), mtime=0)).decode()
    benchmark_payload = base64.b64encode(gzip.compress(benchmark, mtime=0)).decode()
    part_size = (len(benchmark_payload) + 3) // 4
    parts = [benchmark_payload[start:start + part_size] for start in range(0, len(benchmark_payload), part_size)]
    if len(parts) != 4 or max(len(source_payload), len(parts[0] + parts[1]), len(parts[2] + parts[3])) >= 96000:
        raise ValueError("Each KFP executor must receive less than 96,000 bytes of source or benchmark data")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    package = output / "pipeline.yaml"
    parameters = {"source_payload": source_payload, "manifest_json": json.dumps(manifest)}
    parameters.update({f"benchmark_part_{index}": part for index, part in enumerate(parts, start=1)})
    homework.compile(path=str(package), parameters=parameters)
    compile_manifest = dict(
        manifest,
        pipeline_sha256=hashlib.sha256(package.read_bytes()).hexdigest(),
        namespace="students",
        queue="default",
        gpu="a100-80gb",
        parameter_bytes={name: len(value) for name, value in parameters.items()},
        compiler_versions={name: importlib.metadata.version(name) for name in ("aviflow", "kfp", "kfp-kubernetes")},
    )
    (output / "compile_manifest.json").write_text(json.dumps(compile_manifest, indent=2) + "\n", encoding="utf-8")
    print(package)


if __name__ == "__main__":
    main()
