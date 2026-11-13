"""Verifiable rewards for Qwen XML tool calls on ToolACE."""

from collections import Counter
import json


TOOL_TAGS = (
    ("<tool_call>", "</tool_call>"),
    ("<function=", "</function>"),
    ("<parameter=", "</parameter>"),
)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def multiset_f1(predicted, expected):
    overlap = sum((predicted & expected).values())
    total = predicted.total() + expected.total()
    return 2 * overlap / total if total else 1.0


def score_calls(calls, gold, mode):
    """None marks invalid markup, an empty answer, or a truncated generation."""
    if mode not in {"exact", "shaped"}:
        raise ValueError(f"Unknown reward mode: {mode}")
    if calls is None:
        return 0.0 if mode == "exact" else -0.5
    exact = Counter(map(canonical, calls)) == Counter(map(canonical, gold))
    if mode == "exact" or exact:
        return float(exact)
    if not calls or not gold:
        return -0.5

    def names(items):
        return Counter(call["name"] for call in items)

    def arguments(items):
        return Counter(
            (call["name"], key, canonical(value))
            for call in items
            for key, value in call["arguments"].items()
        )

    name_score = multiset_f1(names(calls), names(gold))
    predicted_arguments, expected_arguments = arguments(calls), arguments(gold)
    argument_score = (
        multiset_f1(predicted_arguments, expected_arguments)
        if predicted_arguments or expected_arguments
        else name_score
    )
    return 0.25 * name_score + 0.50 * argument_score


def parse_calls(text, parser, request):
    if not text.strip() or any(text.count(start) != text.count(end) for start, end in TOOL_TAGS):
        return None
    parsed = parser.extract_tool_calls(text, request)
    if (
        len(parsed.tool_calls) != text.count("<tool_call>")
        or len(parsed.tool_calls) != text.count("<function=")
        or (not parsed.tool_calls and any(tag in text for tag in ("<tool", "<function", "<parameter")))
    ):
        return None
    return [
        {"name": call.function.name, "arguments": json.loads(call.function.arguments)}
        for call in parsed.tool_calls
    ]


def make_reward(tokenizer, mode, max_completion_length):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser

    parser = Qwen3CoderToolParser(tokenizer)
    vocabulary = tokenizer.get_vocab()
    stop_ids = {
        tokenizer.eos_token_id,
        vocabulary.get("<|im_end|>"),
        vocabulary.get("<|endoftext|>"),
    } - {None}

    def reward(completions, tools_json, gold_json, completion_ids, **kwargs):
        rewards = []
        for text, tools, gold, ids in zip(completions, tools_json, gold_json, completion_ids, strict=True):
            if ids and ids[-1] in stop_ids:
                text = tokenizer.decode(ids[:-1], skip_special_tokens=False)
            elif ids and len(ids) < max_completion_length:
                text = tokenizer.decode(ids, skip_special_tokens=False)
            else:
                rewards.append(score_calls(None, [], mode))
                continue
            request_data = {
                "model": "Qwen/Qwen3.5-2B",
                "messages": [{"role": "user", "content": ""}],
            }
            tool_definitions = json.loads(tools)
            if tool_definitions:
                request_data["tools"] = tool_definitions
            request = ChatCompletionRequest.model_validate(request_data)
            parser.tools = request.tools
            rewards.append(score_calls(parse_calls(text, parser, request), json.loads(gold), mode))
        return rewards

    reward.__name__ = mode
    return reward
