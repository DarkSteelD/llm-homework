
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
