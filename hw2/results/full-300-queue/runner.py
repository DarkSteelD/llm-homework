"""One-off sequential HW2 queue. No retries, GPU switching, or process killing."""
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import time

ROOT = Path("/home/dzkhomidov/llm-homework")
COMMIT = "0d715a380539a4b3a1d4924cff392c54b715f639"
SOURCE = ROOT / "code" / COMMIT / "hw2/train.py"
SOURCE_SHA256 = "93879788b9fbd1bac4990cab7b0d638895c2402f18ebfda910d39182b413d7e1"
GPU = "GPU-2c8d4008-6550-3a05-50ff-be6e909057e4"
RECIPES = ["fa2-padding-free", "fa2-packing-liger-batch64", "batch16", "fa2", "liger", "fa2-packing"]
QUEUE = "hw2-all300-0d715a3"
STATUS = ROOT / "logs" / (QUEUE + ".queue.json")
EXIT = ROOT / "logs" / (QUEUE + ".queue.exit")
ENVIRONMENT = dict(TMPDIR=str(ROOT / "tmp"), HF_HOME=str(ROOT / "cache/huggingface"),
                   XDG_CACHE_HOME=str(ROOT / "cache"), PYTHONUNBUFFERED="1",
                   TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES=GPU)
state = dict(queue_pid=os.getpid(), source_commit=COMMIT, source_sha256=SOURCE_SHA256,
             gpu_uuid=GPU, seconds_per_job=300, phase="starting", active=None,
             completed=[], waited_seconds=0, max_wait_seconds=7200,
             stable_free_seconds=60, poll_seconds=30, idle_memory_allowance_mib=1024)
waited = 0.0

def save(phase, **fields):
    state.update(phase=phase, updated_unix=time.time(), **fields)
    temporary = STATUS.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(STATUS)

def gpu_status():
    apps = subprocess.run(["nvidia-smi", "-i", GPU,
                           "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                           "--format=csv,noheader"], text=True, capture_output=True, check=True)
    memory = subprocess.run(["nvidia-smi", "-i", GPU,
                             "--query-gpu=memory.free,memory.total",
                             "--format=csv,noheader,nounits"],
                            text=True, capture_output=True, check=True)
    free, total = [int(value.strip()) for value in memory.stdout.strip().split(",")]
    rows = [line.strip() for line in apps.stdout.splitlines() if line.strip()]
    pids = [int(line.split(",")[1].strip()) for line in rows]
    return dict(observed_unix=time.time(), compute_apps=rows, pids=pids,
                free_mib=free, total_mib=total,
                idle=not rows and free >= total - 1024)

def wait_until_free(recipe):
    global waited
    stable_since = None
    gate_start = time.monotonic()
    previous = None
    while True:
        observation = gpu_status()
        now = time.monotonic()
        if observation["idle"]:
            stable_since = now if stable_since is None else stable_since
        else:
            stable_since = None
        stable = 0 if stable_since is None else now - stable_since
        phase = "waiting_stable_free" if observation["idle"] else "waiting_gpu"
        save(phase, pending_recipe=recipe, gpu_observation=observation,
             stable_seconds=stable, waited_seconds=waited + now - gate_start)
        if phase != previous:
            print(phase.upper(), recipe, json.dumps(observation), flush=True)
            previous = phase
        if waited + now - gate_start >= 7200:
            raise TimeoutError("Two-hour total GPU-wait budget exhausted; no further jobs started")
        if stable >= 60:
            # Fresh last guard, immediately before the caller creates its Popen.
            final = gpu_status()
            if final["idle"]:
                waited += time.monotonic() - gate_start
                return final
            stable_since = None
        time.sleep(30)

def paths(recipe):
    name = "hw2-" + recipe + "-300-0d715a3"
    if recipe == "fa2-padding-free":
        name += "-retry1"
    return name, ROOT / "runs" / name, ROOT / "logs" / (name + ".log"), ROOT / "logs" / (name + ".exit")

def main():
    assert not EXIT.exists(), "Queue already terminal"
    assert (ROOT / "data/hw2/dataset").is_dir() and (ROOT / "data/hw2/tokenizer").is_dir(), "Cached HW2 data missing"
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_SHA256, "Immutable source changed"
    for recipe in RECIPES:
        _, output, log, marker = paths(recipe)
        assert not any(path.exists() for path in (output, log, marker)), "A requested run path already exists"
    for recipe in RECIPES:
        name, output, log, marker = paths(recipe)
        assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_SHA256
        assert not any(path.exists() for path in (output, log, marker))
        command = [str(ROOT / ".venv/bin/python"), "-u", str(SOURCE), "--experiment", recipe,
                   "--seconds", "300", "--data-dir", str(ROOT / "data/hw2"), "--output-dir", str(output)]
        guard = wait_until_free(recipe)
        environment = dict(os.environ, **ENVIRONMENT)
        started = time.time()
        collision = None
        with log.open("x") as stream:
            process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            active = dict(recipe=recipe, pid=process.pid, output_dir=str(output), log=str(log),
                          start_unix=started, command=command)
            save("running", active=active, pending_recipe=None, waited_seconds=waited,
                 gpu_observation=guard)
            print("START", json.dumps(active), flush=True)
            while True:
                try:
                    code = process.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    observation = gpu_status()
                    foreign = [pid for pid in observation["pids"] if pid != process.pid]
                    if foreign and collision is None:
                        collision = dict(kind="resource_collision", foreign_pids=foreign,
                                         observation=observation)
                        save("hold_collision_waiting_child_exit", collision=collision,
                             gpu_observation=observation)
                        print("HOLD_RESOURCE_COLLISION", json.dumps(collision), flush=True)
        # The OOM traceback can reveal a collision between polling observations.
        foreign_trace_pids = sorted(set(int(pid) for pid in re.findall(r"Process (\d+) has", log.read_text(errors="replace"))) - {process.pid})
        if foreign_trace_pids and collision is None:
            collision = dict(kind="resource_collision", foreign_pids=foreign_trace_pids,
                             evidence="CUDA OOM traceback")
        marker.write_text(str(code) + "\n")
        output.mkdir(parents=True, exist_ok=True)
        execution = dict(command=command, source_commit=COMMIT, source_sha256=SOURCE_SHA256,
                         exit_code=code, start_unix=started, end_unix=time.time(),
                         environment=ENVIRONMENT, gpu_guard=guard, training_pid=process.pid,
                         classification="resource_collision" if collision else ("success" if code == 0 else "recipe_failure"),
                         collision=collision)
        with (output / "execution.json").open("x") as stream:
            json.dump(execution, stream, indent=2)
        item = dict(recipe=recipe, pid=process.pid, exit_code=code, output_dir=str(output),
                    log=str(log), classification=execution["classification"])
        state["completed"].append(item)
        print("END", json.dumps(item), flush=True)
        save("hold_resource_collision" if collision else "between_jobs", active=None)
        if collision:
            return 43
    save("complete", active=None)
    return 0

if __name__ == "__main__":
    queue_code = 1
    try:
        queue_code = main()
    except Exception as error:
        save("error", error=repr(error))
        print("QUEUE_ERROR", repr(error), flush=True)
    finally:
        with EXIT.open("x") as stream:
            stream.write(str(queue_code) + "\n")
    raise SystemExit(queue_code)

