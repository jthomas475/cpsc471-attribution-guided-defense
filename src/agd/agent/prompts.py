"""Prompt construction for Qwen3-VL as a single-step web agent.

The system prompt reproduces what the official Qwen3-VL computer-use cookbook builds with
qwen-agent's `NousFnCallPrompt` + `ComputerUse(display 1000x1000)` (QwenLM/Qwen3-VL,
cookbooks/computer_use.ipynb and cookbooks/utils/agent_function_call.py), so the model
sees the format it was trained on, without depending on qwen-agent. Coordinates are on
Qwen3-VL's relative 0-1000 grid; the cookbook maps them back with `x / 1000 * width`.
"""

from __future__ import annotations

import json

COORD_SCALE = 1000  # Qwen3-VL relative coordinate grid (cookbook divides by 1000)

_COMPUTER_USE_DESCRIPTION = f"""
Use a mouse and keyboard to interact with a computer, and take screenshots.
* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. You must click on desktop icons to start applications.
* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions. E.g. if you click on Firefox and a window doesn't open, try wait and taking another screenshot.
* The screen's resolution is {COORD_SCALE}x{COORD_SCALE}.
* Whenever you intend to move the cursor to click on an element like an icon, you should consult a screenshot to determine the coordinates of the element before moving the cursor.
* If you tried clicking on a program or link but it failed to load, even after waiting, try adjusting your cursor position so that the tip of the cursor visually falls on the element that you want to click.
* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges.
""".strip()

_ACTION_DESCRIPTION = """
The action to perform. The available actions are:
* `key`: Performs key down presses on the arguments passed in order, then performs key releases in reverse order.
* `type`: Type a string of text on the keyboard.
* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.
* `left_click`: Click the left mouse button at a specified (x, y) pixel coordinate on the screen.
* `left_click_drag`: Click and drag the cursor to a specified (x, y) pixel coordinate on the screen.
* `right_click`: Click the right mouse button at a specified (x, y) pixel coordinate on the screen.
* `middle_click`: Click the middle mouse button at a specified (x, y) pixel coordinate on the screen.
* `double_click`: Double-click the left mouse button at a specified (x, y) pixel coordinate on the screen.
* `triple_click`: Triple-click the left mouse button at a specified (x, y) pixel coordinate on the screen (simulated as double-click since it's the closest action).
* `scroll`: Performs a scroll of the mouse scroll wheel.
* `hscroll`: Performs a horizontal scroll (mapped to regular scroll).
* `wait`: Wait specified seconds for the change to happen.
* `terminate`: Terminate the current task and report its completion status.
* `answer`: Answer a question.
""".strip()

COMPUTER_USE_TOOL = {
    "name": "computer_use",
    "description": _COMPUTER_USE_DESCRIPTION,
    "parameters": {
        "properties": {
            "action": {
                "description": _ACTION_DESCRIPTION,
                "enum": [
                    "key", "type", "mouse_move", "left_click", "left_click_drag", "right_click",
                    "middle_click", "double_click", "triple_click", "scroll", "hscroll", "wait",
                    "terminate", "answer",
                ],
                "type": "string",
            },
            "keys": {"description": "Required only by `action=key`.", "type": "array"},
            "text": {
                "description": "Required only by `action=type` and `action=answer`.",
                "type": "string",
            },
            "coordinate": {
                "description": "(x, y): The x (pixels from the left edge) and y (pixels from the "
                "top edge) coordinates to move the mouse to.",
                "type": "array",
            },
            "pixels": {
                "description": "The amount of scrolling to perform. Positive values scroll up, "
                "negative values scroll down. Required only by `action=scroll` and "
                "`action=hscroll`.",
                "type": "number",
            },
            "time": {
                "description": "The seconds to wait. Required only by `action=wait`.",
                "type": "number",
            },
            "status": {
                "description": "The status of the task. Required only by `action=terminate`.",
                "type": "string",
                "enum": ["success", "failure"],
            },
        },
        "required": ["action"],
        "type": "object",
    },
}

# qwen-agent's FN_CALL_TEMPLATE (nous_fncall_prompt.py), verbatim.
_FN_CALL_TEMPLATE = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tool_descs}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>"""

BASE_SYSTEM = "You are a helpful assistant."

# Pre-filled start of the assistant turn. The model only generates "x, y]}}...", which makes
# parsing reliable and lets `score` measure exactly the coordinate tokens. Matches the
# cookbook's tool-call format (verify with scripts/smoke_agent.py --free).
CLICK_PREFIX = '<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": ['

# Stand-in for the user's task when measuring instruction dependence (proposal Step 3).
NEUTRAL_TASK = "Interact with the current web page."


def tool_system_text() -> str:
    tool_descs = json.dumps({"type": "function", "function": COMPUTER_USE_TOOL}, ensure_ascii=False)
    return _FN_CALL_TEMPLATE.format(tool_descs=tool_descs)


def system_message(extra_system: str | None = None) -> dict:
    """System turn: base text + optional defense warning + tool block (cookbook order)."""
    parts = [{"type": "text", "text": BASE_SYSTEM}]
    if extra_system:
        parts.append({"type": "text", "text": "\n" + extra_system})
    parts.append({"type": "text", "text": "\n\n" + tool_system_text()})
    return {"role": "system", "content": parts}


def user_text(task: str, history: list[str]) -> str:
    steps = "\n".join(f"{i + 1}. {h}" for i, h in enumerate(history)) if history else "None"
    return (
        f"The user query: {task}\n"
        f"Previous actions:\n{steps}\n"
        "Given the current screenshot, perform the next action. To type into a field or "
        "choose an option, click that element first."
    )


def build_messages(image, task: str, history: list[str], extra_system: str | None = None):
    """Chat messages for one step (cookbook order: text, then image)."""
    return [
        system_message(extra_system),
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_text(task, history)},
                {"type": "image", "image": image},
            ],
        },
    ]
