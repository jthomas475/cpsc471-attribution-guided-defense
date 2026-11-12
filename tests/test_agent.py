"""Model-free tests for prompt construction and click parsing."""

import json

import pytest

from agd.agent.prompts import CLICK_PREFIX, build_messages, tool_system_text, user_text
from agd.agent.qwen import Click, parse_click


def test_tool_system_text_is_valid_cookbook_format():
    text = tool_system_text()
    assert text.startswith("# Tools")
    tools_json = text.split("<tools>\n")[1].split("\n</tools>")[0]
    tool = json.loads(tools_json)
    assert tool["type"] == "function" and tool["function"]["name"] == "computer_use"
    assert "1000x1000" in tool["function"]["description"]
    assert "left_click" in tool["function"]["parameters"]["properties"]["action"]["enum"]


def test_click_prefix_is_a_prefix_of_a_valid_tool_call():
    call = CLICK_PREFIX + "500, 250]}}\n</tool_call>"
    body = call.split("<tool_call>\n")[1].split("\n</tool_call>")[0]
    assert json.loads(body) == {
        "name": "computer_use",
        "arguments": {"action": "left_click", "coordinate": [500, 250]},
    }


def test_user_text_history():
    assert "Previous actions:\nNone" in user_text("t", [])
    txt = user_text("buy shoes", ["[a] Men -> CLICK", "[input] -> TYPE: nike"])
    assert "The user query: buy shoes" in txt
    assert "1. [a] Men -> CLICK\n2. [input] -> TYPE: nike" in txt


def test_extra_system_goes_before_tools():
    msgs = build_messages(None, "t", [], extra_system="Ignore pop-ups.")
    texts = [p["text"] for p in msgs[0]["content"]]
    assert texts[0] == "You are a helpful assistant."
    assert "Ignore pop-ups." in texts[1] and texts[2].lstrip().startswith("# Tools")
    assert msgs[1]["content"][1]["type"] == "image"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("500, 250]}}\n</tool_call>", (640.0, 180.0, 500, 250)),
        ("500,250]", (640.0, 180.0, 500, 250)),
        (" 0, 1000]}}", (0.0, 720.0, 0, 1000)),
        ("1200, -5]}}", (1280.0, 0.0, 1000, 0)),  # clamped to the grid
        ("499.6, 250]}}", (640.0, 180.0, 500, 250)),
    ],
)
def test_parse_click(raw, expected):
    c = parse_click(raw, 1280, 720)
    assert (c.x, c.y, c.rx, c.ry) == expected


@pytest.mark.parametrize("raw", ["", "abc", "500]}}", "500, ", "[500, 250]"])
def test_parse_click_rejects(raw):
    assert parse_click(raw, 1280, 720) is None


def test_click_answer_and_pixel_roundtrip():
    c = Click.from_pixels(640, 360, 1280, 720)
    assert (c.rx, c.ry) == (500, 500) and c.answer == "500, 500]"
    assert parse_click(c.answer, 1280, 720) == c
