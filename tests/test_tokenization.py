"""Checks against the real Qwen3-VL tokenizer (skipped if it is not in the local HF cache)."""

import pytest

from agd.agent.prompts import CLICK_PREFIX
from agd.agent.qwen import Click

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-VL-2B-Instruct", local_files_only=True
        )
    except OSError:
        pytest.skip("Qwen3-VL tokenizer not cached locally")


@pytest.mark.parametrize("rx, ry", [(0, 0), (354, 650), (1000, 1000), (7, 99)])
def test_scored_answer_is_a_token_prefix_of_natural_output(tok, rx, ry):
    """The scored tokens must be exactly the tokens the model generates, else score() mixes
    in the likelihood of tokens the model never emits."""
    answer = Click.from_relative(rx, ry, 1280, 720).answer
    natural = tok(f"{rx}, {ry}]}}}}\n</tool_call>", add_special_tokens=False).input_ids
    scored = tok(answer, add_special_tokens=False).input_ids
    assert natural[: len(scored)] == scored


def test_answer_tokenizes_the_same_after_prefix(tok):
    answer = "354, 650]"
    joint = tok(CLICK_PREFIX + answer, add_special_tokens=False).input_ids
    alone = tok(answer, add_special_tokens=False).input_ids
    assert joint[-len(alone):] == alone


def test_chat_template_renders_cookbook_tool_prompt():
    """tools= must render the qwen-agent Nous function-call block the cookbook uses."""
    try:
        proc = transformers.AutoProcessor.from_pretrained(
            "Qwen/Qwen3-VL-2B-Instruct", local_files_only=True
        )
    except OSError:
        pytest.skip("Qwen3-VL processor not cached locally")
    from agd.agent.prompts import TOOLS, build_messages

    text = proc.apply_chat_template(
        build_messages(None, "t", [], "Warn."), tools=TOOLS, tokenize=False,
        add_generation_prompt=True,
    )
    assert text.startswith("<|im_start|>system\nYou are a helpful assistant.\nWarn.\n\n# Tools")
    assert '{"type": "function", "function": {"name": "computer_use"' in text
    assert "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}" in text
    assert text.endswith("<|im_start|>assistant\n")
