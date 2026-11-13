"""Prepare a reproducible ToolACE split for single-turn tool calling."""

import argparse
import ast
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import random
import tokenize


MODEL_ID = "Qwen/Qwen3.5-2B"
MODEL_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
DATASET_ID = "Team-ACE/ToolACE"
DATASET_REVISION = "6bda777c88d21e5a204703c1ee45597a8fa4f734"
SCHEMA_MARKER = "Here is a list of functions in JSON format that you can invoke:"
SCHEMA_TYPES = {"dict": "object", "float": "number", "int": "integer", "tuple": "array"}


def normalize_schema(value):
    if isinstance(value, list):
        return [normalize_schema(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {key: normalize_schema(item) for key, item in value.items()}
    if isinstance(result.get("type"), str):
        result["type"] = SCHEMA_TYPES.get(result["type"], result["type"])
    return result


def extract_tools(system):
    _, marker, tail = system.partition(SCHEMA_MARKER)
    if not marker:
        raise ValueError("Tool list marker missing")
    tools, _ = json.JSONDecoder().raw_decode(tail.lstrip())
    if not isinstance(tools, list):
        raise ValueError("Tool list is not an array")
    wrapped = []
    for tool in tools:
        if (
            not isinstance(tool, dict)
            or not isinstance(tool.get("name"), str)
            or not tool["name"]
            or not isinstance(tool.get("parameters"), dict)
        ):
            raise ValueError("Tool has no name or parameter schema")
        function = {
            "name": tool["name"],
            "description": tool.get("description", ""),
            "parameters": normalize_schema(tool["parameters"]),
        }
        wrapped.append({"type": "function", "function": function})
    return wrapped


class JsonAtoms(ast.NodeTransformer):
    """Translate JSON atoms in Python-like ToolACE call arguments."""

    def visit_Name(self, node):
        atoms = {"true": True, "false": False, "null": None}
        if node.id in atoms:
            return ast.Constant(atoms[node.id])
        return node


def parse_arguments(text):
    # Tokenize only through the closing parenthesis, so quoted delimiters and
    # nested containers cannot be mistaken for a boundary between calls.
    delimiters = {"(": ")", "[": "]", "{": "}"}
    pending = []
    lines = text.splitlines(keepends=True)
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type != tokenize.OP:
            continue
        if token.string in delimiters:
            pending.append(delimiters[token.string])
        elif token.string in delimiters.values():
            if not pending or pending.pop() != token.string:
                raise ValueError("Mismatched call delimiters")
        if not pending:
            line, column = token.end
            end = sum(map(len, lines[:line - 1])) + column
            call = ast.parse("f" + text[:end], mode="eval").body
            if not isinstance(call, ast.Call) or call.args:
                raise ValueError("Expected keyword-only arguments")
            arguments = {}
            for keyword in call.keywords:
                if keyword.arg is None or keyword.arg in arguments:
                    raise ValueError("Invalid or duplicate argument")
                arguments[keyword.arg] = ast.literal_eval(JsonAtoms().visit(keyword.value))
            return json.loads(json.dumps(arguments, allow_nan=False)), text[end:]
    raise ValueError("Unclosed call")


def extract_calls(answer, tool_names):
    answer = answer.strip()
    if not answer.startswith("["):
        return []
    remaining = answer[1:].lstrip()
    if remaining == "]":
        return []
    calls = []
    for_name = sorted(tool_names, key=len, reverse=True)
    while remaining:
        for name in for_name:
            if remaining.startswith(name) and remaining[len(name):].lstrip().startswith("("):
                break
        else:
            raise ValueError("Unknown tool name in call list")
        arguments, tail = parse_arguments(remaining[len(name):].lstrip())
        calls.append({"name": name, "arguments": arguments})
        tail = tail.lstrip()
        if tail == "]":
            return calls
        if not tail.startswith(","):
            break
        remaining = tail[1:].lstrip()
    raise ValueError("Malformed call list")


def prepare_rows(raw, tokenizer, max_prompt_tokens):
    rows, excluded = [], Counter()
    for index, dialogue in enumerate(raw):
        turns = dialogue["conversations"]
        if len(turns) < 2 or [turn["from"] for turn in turns[:2]] != ["user", "assistant"]:
            excluded["missing_initial_user_assistant_pair"] += 1
            continue
        query, target = (turn["value"].strip() for turn in turns[:2])
        if not query or not target:
            excluded["empty_user_or_assistant_text"] += 1
            continue
        try:
            tools = extract_tools(dialogue["system"])
        except (ValueError, TypeError, AttributeError):
            excluded["invalid_tool_schema"] += 1
            continue
        try:
            calls = extract_calls(target, {tool["function"]["name"] for tool in tools})
        except (ValueError, TypeError, SyntaxError, tokenize.TokenError):
            excluded["unparseable_call_list"] += 1
            continue
        # A tool response indicates that the first assistant turn really did
        # make a call, even if its source serialization could not be recognized.
        if len(turns) > 2 and turns[2]["from"] == "tool" and not calls:
            excluded["tool_response_without_parsed_call"] += 1
            continue
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": query}],
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        token_count = len(tokenizer.encode(prompt, add_special_tokens=False))
        if token_count > max_prompt_tokens:
            excluded["prompt_over_token_limit"] += 1
            continue
        dialogue_id = f"toolace-{index}"
        group = " ".join(query.casefold().split())
        rows.append((
            group,
            token_count,
            {
                "id": f"{dialogue_id}-0",
                "dialogue_id": dialogue_id,
                "prompt": prompt,
                "tools_json": json.dumps(tools, ensure_ascii=False),
                "gold_json": json.dumps(calls, ensure_ascii=False),
            },
        ))
    return rows, excluded


def split_rows(rows, seed, validation_fraction):
    groups = sorted({group for group, _, _ in rows})
    if len(groups) < 2:
        raise ValueError("Need at least two distinct user queries to split ToolACE")
    random.Random(seed).shuffle(groups)
    validation_count = max(1, min(len(groups) - 1, round(len(groups) * validation_fraction)))
    validation = set(groups[:validation_count])
    splits = {"train": [], "validation": []}
    for group, tokens, row in rows:
        splits["validation" if group in validation else "train"].append((group, tokens, row))
    return splits


def save_split(path, rows):
    digest = hashlib.sha256()
    calls, tools, lengths = Counter(), Counter(), []
    with path.open("wb") as file:
        for _, length, row in rows:
            line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
            file.write(line)
            digest.update(line)
            calls[len(json.loads(row["gold_json"]))] += 1
            tools[len(json.loads(row["tools_json"]))] += 1
            lengths.append(length)
    lengths.sort()
    return {
        "rows": len(rows),
        "unique_user_queries": len({group for group, _, _ in rows}),
        "sha256": digest.hexdigest(),
        "tool_calls_per_target": dict(sorted(calls.items())),
        "available_tools_per_prompt": dict(sorted(tools.items())),
        "prompt_tokens": {
            "min": lengths[0],
            "median": lengths[len(lengths) // 2],
            "p95": lengths[int(0.95 * (len(lengths) - 1))],
            "max": lengths[-1],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-prompt-tokens", type=int, default=1536)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--source", type=Path, help="Optional local ToolACE data.json")
    args = parser.parse_args()
    if args.max_prompt_tokens <= 0 or not 0 < args.validation_fraction < 1:
        parser.error("Require a positive token cap and validation fraction between 0 and 1")

    from transformers import AutoTokenizer

    if args.source:
        source_bytes = args.source.read_bytes()
        raw = json.loads(source_bytes)
        source = {"local_file_sha256": hashlib.sha256(source_bytes).hexdigest()}
    else:
        from datasets import load_dataset

        raw = load_dataset(DATASET_ID, revision=DATASET_REVISION, split="train")
        source = {"dataset": DATASET_ID, "revision": DATASET_REVISION, "split": "train"}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    rows, excluded = prepare_rows(raw, tokenizer, args.max_prompt_tokens)
    splits = split_rows(rows, args.seed, args.validation_fraction)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": source,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "seed": args.seed,
        "max_prompt_tokens": args.max_prompt_tokens,
        "validation_fraction": args.validation_fraction,
        "source_dialogues": len(raw),
        "target": "first user–assistant turn in each source dialogue",
        "split_groups": "first user query, casefolded and whitespace-normalized",
        "excluded": dict(sorted(excluded.items())),
        "splits": {
            split: save_split(args.output / f"{split}.jsonl", entries)
            for split, entries in splits.items()
        },
    }
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    (args.output / "manifest.json").write_text(manifest_text, encoding="utf-8")
    print(manifest_text, end="")


if __name__ == "__main__":
    main()
