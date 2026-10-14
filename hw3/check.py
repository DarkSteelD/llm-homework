"""CPU checks; --tokenizer additionally downloads the pinned tokenizer and checks real loss masks."""

import argparse
import ast
import copy
import hashlib
import json
import re
from pathlib import Path

from smart_home import SMART_HOME_TOOLS, SYSTEM_PROMPT, SmartHome


ROOT = Path(__file__).resolve().parent


def tool_call(name, **arguments):
    return "<tool_call>" + json.dumps({"name": name, "arguments": arguments}) + "</tool_call>"


def main(use_tokenizer=False):
    notebook = json.loads((ROOT / "sft_function_calling_hw.ipynb").read_text())
    # Official handout hashes keep these checks usable without a second notebook copy.
    assert hashlib.sha256((ROOT / "smart_home.py").read_bytes()).hexdigest() == "48639c7238b3214a7e16e60daeb90018b3bac183b9e71ee83dec9871d60fbcc4"
    protected_cells = {
        20: "cf063f6f961ca46319f178aff27bcef92ac3cf1b840122c23897c12b2e54b00b",
        27: "d38ecff60572a0a32b15c90bb8edea80725f13a660646b832740f7c1663614bf",
        33: "b1f5f68d25834930bf1522d55d9be1f7017121a72b68bd62094590162a59007f",
    }
    for index, expected in protected_cells.items():
        assert hashlib.sha256("".join(notebook["cells"][index]["source"]).encode()).hexdigest() == expected, index
    code = "\n\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
    tree = ast.parse(code)
    assert not any(isinstance(node, ast.Name) and node.id == "NotImplementedError" for node in ast.walk(tree))
    template = "".join(notebook["cells"][19]["source"])
    assert re.search(r"\{%[-]?\s*generation\s*[-]?%\}", template)
    assert re.search(r"\{%[-]?\s*endgeneration\s*[-]?%\}", template)
    config = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Name) and node.func.id == "SFTConfig")
    options = {item.arg: item.value for item in config.keywords}
    assert ast.literal_eval(options["assistant_only_loss"]) is True
    assert ast.literal_eval(options["num_train_epochs"]) == 3
    assert ast.literal_eval(options["bf16"]) is True
    assert any(isinstance(node, ast.Attribute) and node.attr == "requires_grad" for node in ast.walk(tree))
    assert not any(isinstance(node, ast.Name) and node.id in {"LoraConfig", "get_peft_model", "PeftModel"}
                   for node in ast.walk(tree))
    trainer_calls = {node.func.attr for node in ast.walk(tree) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                     and node.func.value.id == "trainer"}
    assert {"train", "save_model"} <= trainer_calls
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"parse_tool_calls", "canonical", "run_agent"}]
    assert len(functions) == 3
    namespace = {
        "json": json, "re": re, "SMART_HOME_TOOLS": SMART_HOME_TOOLS, "SYSTEM_PROMPT": SYSTEM_PROMPT,
        "TOOL_CALL_PATTERN": re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL),
        "ARGUMENT_DEFAULTS": {tool["function"]["name"]: {
            name: spec["default"] for name, spec in tool["function"]["parameters"]["properties"].items()
            if "default" in spec} for tool in SMART_HOME_TOOLS},
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), "notebook_agent", "exec"), namespace)

    def run(responses, home=None, messages=None, max_steps=4):
        home = home if home is not None else SmartHome()
        if messages is None:
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Test request"}]
        replies, seen = iter(responses), []

        def generate(model, tokenizer, history, tools, **kwargs):
            assert tools == SMART_HOME_TOOLS
            seen.append(copy.deepcopy(history))
            return next(replies)

        namespace["generate"] = generate
        namespace["run_agent"](None, None, home, messages, max_steps=max_steps)
        return home, messages, seen

    parse, canonical = namespace["parse_tool_calls"], namespace["canonical"]
    implicit = parse(tool_call("add_to_shopping_list", item="milk"))
    explicit = parse(tool_call("add_to_shopping_list", item="milk", quantity=1))
    assert canonical(implicit) == canonical(explicit)
    assert parse("<tool_call>{broken}</tool_call>") is None
    assert parse('<tool_call>{"name":"turn_light","arguments":[]}</tool_call>') is None
    assert parse("<tool_call>{}") is None

    parallel = tool_call("turn_light", room="kitchen", state="on") + tool_call("set_temperature", room="kitchen", value=23)
    home, messages, seen = run([parallel, "Done."])
    assert home.rooms["kitchen"] == {"light": "on", "temperature": 23}
    assert [message["role"] for message in messages] == ["system", "user", "assistant", "tool", "tool", "assistant"]
    calls = messages[2]["tool_calls"]
    assert all(call["type"] == "function" for call in calls)
    assert canonical([call["function"] for call in calls]) == canonical(parse(parallel))
    assert json.loads(seen[1][-2]["content"])["light"] == "on"
    assert json.loads(seen[1][-1]["content"])["temperature"] == 23
    assert messages[-1]["content"] == "Done."

    home = SmartHome()
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Make it two degrees warmer in the bedroom."}]
    for temperature in (23, 25):
        if temperature == 25:
            messages.append({"role": "user", "content": "Two more degrees."})
        home, messages, seen = run([
            tool_call("get_room_state", room="bedroom"),
            tool_call("set_temperature", room="bedroom", value=temperature), "Done.",
        ], home, messages)
        assert json.loads(seen[1][-1]["content"])["temperature"] == temperature - 2
        assert home.rooms["bedroom"]["temperature"] == temperature

    for prompt, response in [("Open the garage.", "I cannot open the garage."), ("Thanks!", "You're welcome!"),
                             ("Turn on the kitchen light.", parallel + "<tool_call>{broken}</tool_call>")]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
        home, messages, seen = run([response], messages=messages)
        assert home.snapshot() == SmartHome().snapshot()
        assert len(seen) == 1 and not any(message["role"] == "tool" for message in messages)
        assert messages[-1]["role"] == "assistant" and not messages[-1].get("tool_calls")

    home, messages, seen = run([
        tool_call("turn_light", room="garage", state="on"),
        tool_call("turn_light", room="kitchen", state="on"), "Recovered.",
    ])
    assert "error" in json.loads(seen[1][-1]["content"])
    assert json.loads(seen[2][-1]["content"])["light"] == "on"
    assert home.rooms["kitchen"]["light"] == "on" and messages[-1]["content"] == "Recovered."

    home, messages, seen = run([tool_call("get_room_state", room="kitchen")] * 5, max_steps=2)
    assert len(seen) == 2 and sum(message["role"] == "tool" for message in messages) == 2
    home, messages, seen = run([], max_steps=0)
    assert not seen and len(messages) == 2 and home.snapshot() == SmartHome().snapshot()
    print("OK: agent calls/history, relative changes, invalid replies, error recovery and step limit")
    print("OK: unchanged simulator/evaluator/scenarios, completed notebook and full SFT setup")
    if use_tokenizer:
        check_tokenizer(notebook)


def check_tokenizer(notebook):
    from transformers import AutoTokenizer

    setup = ast.parse("".join(notebook["cells"][2]["source"]))
    constants = {node.targets[0].id: ast.literal_eval(node.value) for node in setup.body
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                 and node.targets[0].id in {"MODEL_NAME", "MODEL_REVISION"}}
    tokenizer = AutoTokenizer.from_pretrained(constants["MODEL_NAME"], revision=constants["MODEL_REVISION"])
    native = tokenizer.chat_template
    exec(compile("".join(notebook["cells"][19]["source"]), "notebook_mask", "exec"), {"tokenizer": tokenizer})

    def call(name, **arguments):
        return {"type": "function", "function": {"name": name, "arguments": arguments}}

    def assistant(content="", calls=()):
        return {"role": "assistant", "content": content, "tool_calls": list(calls)}

    def result(**state):
        return {"role": "tool", "content": json.dumps(state)}

    user = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "USER_INPUT: turn on the kitchen light."}]
    light = call("turn_light", room="kitchen", state="on")
    read = call("get_room_state", room="bedroom")
    warm = call("set_temperature", room="bedroom", value=23)
    warmer = call("set_temperature", room="bedroom", value=25)
    cases = [
        user, user + [assistant("Hello!")], user + [assistant(calls=[light])],
        user + [assistant("Switching the light on.", [light])],
        user + [assistant(calls=[light, warm]), result(light="on"), result(temperature=23), assistant("Done.")],
        [user[0], {"role": "user", "content": "Make it two degrees warmer in the bedroom."}] + [assistant(calls=[read]), result(temperature=21), assistant(calls=[warm]),
                result(temperature=23), assistant("Two degrees warmer."), {"role": "user", "content": "Two more degrees."},
                assistant(calls=[read]), result(temperature=23), assistant(calls=[warmer]), result(temperature=25), assistant("Done.")],
    ]
    for index, messages in enumerate(cases):
        kwargs = {"tools": SMART_HOME_TOOLS, "add_generation_prompt": False}
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
        assert rendered == tokenizer.apply_chat_template(messages, tokenize=False, chat_template=native, **kwargs), index
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True, return_assistant_tokens_mask=True, **kwargs)
        assert encoded["input_ids"] == tokenizer.apply_chat_template(messages, tokenize=True, chat_template=native, **kwargs), index
        offsets = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        mask = encoded["assistant_masks"]
        assert len(offsets) == len(mask) == len(encoded["input_ids"])
        spans = [(match.end(1), match.end(1) + 1, match.end(2), match.end()) for match in
                 re.finditer(r"(<\|im_start\|>assistant)(\n.*?<\|im_end\|>)(\n?)", rendered, re.DOTALL)]
        for (start, end), flag in zip(offsets, mask):
            if any(start < body_end and end > body_start for _, body_start, body_end, _ in spans):
                assert flag, (index, "assistant body/EOS missing", rendered[start:end])
            if flag:
                assert any(start < allowed_end and end > allowed_start for allowed_start, _, _, allowed_end in spans), (index, "input/header included", rendered[start:end])
        assert bool(sum(mask)) == bool(spans), index
        ids = [token for token, flag in zip(encoded["input_ids"], mask) if flag]
        trained = tokenizer.decode(ids, skip_special_tokens=False)
        assert all(tag not in trained for tag in ("<|im_start|>", "<tools>", "<tool_response>")), index
        if any(message.get("tool_calls") for message in messages):
            decoded = tokenizer.decode(ids, skip_special_tokens=True)
            assert "<tool_call>" in decoded and "</tool_call>" in decoded, index
    print("OK: six real-tokenizer cases preserve native rendering/token IDs and assistant-only body/EOS masks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", action="store_true", help="Check masks with the pinned real tokenizer; no model weights or GPU")
    main(parser.parse_args().tokenizer)
