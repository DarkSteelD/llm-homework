"""Execute the complete homework notebook, preserving outputs even on failure."""

import importlib.metadata
import json
from pathlib import Path
import sys
import time

import nbformat
from nbclient import NotebookClient
import torch


ROOT = Path(__file__).resolve().parent


class LoggedClient(NotebookClient):
    def process_message(self, msg, *args, **kwargs):
        content = msg.get("content", {})
        if msg["msg_type"] == "stream":
            print(content.get("text", ""), end="", flush=True)
        elif msg["msg_type"] in {"display_data", "execute_result", "update_display_data"}:
            plain = content.get("data", {}).get("text/plain")
            if plain:
                print(plain, flush=True)
        return super().process_message(msg, *args, **kwargs)


def main():
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    gpu = torch.cuda.get_device_properties(0)
    assert "A100" in gpu.name and gpu.total_memory >= 79 * 2**30
    runtime = dict(python=sys.version, cuda=torch.version.cuda,
                   gpu=dict(name=gpu.name, uuid=str(gpu.uuid), memory_bytes=gpu.total_memory),
                   versions={name: importlib.metadata.version(name) for name in
                             ("torch", "transformers", "trl", "datasets", "accelerate", "nbclient", "ipykernel")})
    (ROOT / "runtime.json").write_text(json.dumps(runtime, indent=2))
    print("RUNTIME", json.dumps(runtime), flush=True)
    source = ROOT / "sft_function_calling_hw.ipynb"
    notebook = nbformat.read(source, as_version=4)
    started = time.time()

    def before(cell, cell_index):
        if cell.cell_type == "code":
            print(f"CELL {cell_index} START elapsed={time.time() - started:.1f}s", flush=True)

    def after(cell, cell_index, execute_reply):
        nbformat.write(notebook, source)
        print(f"CELL {cell_index} END status={execute_reply['content']['status']} "
              f"elapsed={time.time() - started:.1f}s", flush=True)

    try:
        LoggedClient(notebook, kernel_name="python3", timeout=1800, startup_timeout=120,
                     force_raise_errors=True, resources={"metadata": {"path": str(ROOT)}},
                     on_cell_execute=before, on_cell_executed=after).execute()
    finally:
        nbformat.write(notebook, source)


if __name__ == "__main__":
    main()
