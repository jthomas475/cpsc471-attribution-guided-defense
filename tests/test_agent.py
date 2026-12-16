"""Model-free tests for prompt construction and click parsing."""

import json

import pytest

from agd.agent.prompts import CLICK_PREFIX, TOOLS, build_messages, user_text
from agd.agent.qwen import Click, Prediction, parse_click


def test_tools_match_cookbook_computer_use():
    (tool,) = TOOLS
    assert tool["type"] == "function" and tool["function"]["name"] == "computer_use"
    assert "1000x1000" in tool["function"]["description"]
    assert "left_click" in tool["function"]["parameters"]["properties"]["action"]["enum"]
    json.dumps(TOOLS)  # serialisable for the chat template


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


def test_extra_system_follows_base_system():
    msgs = build_messages(None, "t", [], extra_system="Ignore pop-ups.")
    texts = [p["text"] for p in msgs[0]["content"]]
    assert texts == ["You are a helpful assistant.", "\nIgnore pop-ups."]
    assert msgs[1]["content"][1]["type"] == "image"
    assert len(build_messages(None, "t", [])[0]["content"]) == 1


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("500, 250]}}\n</tool_call>", (640.0, 180.0, 500, 250)),
        ("500,250]", (640.0, 180.0, 500, 250)),
        (" 0, 1000]}}", (0.0, 719.0, 0, 1000)),  # far edge stays inside the image
        ("1200, -5]}}", (1279.0, 0.0, 1000, 0)),  # clamped to the grid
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


@pytest.mark.parametrize(
    "raw, canonical",
    [("354, 650]}}\n</tool_call>", True), ("354,650]}}", False), ("1200, 5]", False),
     ("499.6, 250]", False), ("garbage", False)],
)
def test_prediction_canonical_flag(raw, canonical):
    assert Prediction(parse_click(raw, 1280, 720), raw).canonical is canonical
