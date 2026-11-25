"""Execute the course notebook's experiment stages headlessly."""

import argparse
import json
from pathlib import Path


STAGES = ("data", "baseline", "quantization", "teacher", "distillation", "summary")
NOTEBOOK = Path(__file__).with_name("homework_compression_student.ipynb")


def run(stages, artifacts, batch_size, teacher_batch_size):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {
        "__name__": "__main__",
        "ARTIFACTS": artifacts.resolve(),
        "GENERATE_BATCH_SIZE": batch_size,
        "TEACHER_BATCH_SIZE": teacher_batch_size,
    }
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        tags = set(cell["metadata"].get("tags", ()))
        if tags.intersection(stages) or "setup" in tags:
            print(f"Notebook cell {index} · {', '.join(sorted(tags))}", flush=True)
            source = "".join(cell["source"])
            exec(compile(source, f"{NOTEBOOK}:cell-{index}", "exec"), namespace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    parser.add_argument("--artifacts", type=Path, default=NOTEBOOK.parent / "artifacts_compression_hw")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--teacher-batch-size", type=int, default=24)
    args = parser.parse_args()
    if min(args.batch_size, args.teacher_batch_size) < 1:
        parser.error("batch sizes must be positive")
    run(args.stages, args.artifacts, args.batch_size, args.teacher_batch_size)


if __name__ == "__main__":
    main()
