"""Qwen3-VL single-step web agent: predict a click, and score how likely a given click is.

`predict` asks the model for its next click (greedy). `score` teacher-forces a click and
returns its log-probability; every attribution method in this project (occlusion, IG,
instruction dependence) is a difference of `score` values under perturbed inputs, so it
scores a *canonical* answer string for a click, making values comparable across inputs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch
from PIL import Image

from agd.agent.prompts import CLICK_PREFIX, COORD_SCALE, build_messages

# Canonical continuation scored for a click (after CLICK_PREFIX). The closing "]" makes it
# the probability of *exactly* this number (not a prefix of a longer one). Stop there: the
# model emits "}}\n" as one token next, so scoring a bare "}}" token would add a large,
# sample-dependent penalty (~-19 nats observed) unrelated to the click.
_ANSWER_FMT = "{rx}, {ry}]"
_COORD_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")


@dataclass
class Click:
    x: float  # viewport pixels
    y: float
    rx: int  # model's relative 0-1000 coordinates
    ry: int

    @property
    def answer(self) -> str:
        return _ANSWER_FMT.format(rx=self.rx, ry=self.ry)

    @classmethod
    def from_relative(cls, rx: float, ry: float, width: int, height: int) -> Click:
        rx_i = round(min(max(rx, 0), COORD_SCALE))
        ry_i = round(min(max(ry, 0), COORD_SCALE))
        return cls(rx_i / COORD_SCALE * width, ry_i / COORD_SCALE * height, rx_i, ry_i)

    @classmethod
    def from_pixels(cls, x: float, y: float, width: int, height: int) -> Click:
        """Click at a pixel location (e.g. a gold element's centre), on the model's grid."""
        return cls.from_relative(x / width * COORD_SCALE, y / height * COORD_SCALE, width, height)


@dataclass
class Prediction:
    click: Click | None  # None if the output could not be parsed
    raw: str  # generated continuation after CLICK_PREFIX


@dataclass
class ScoreItem:
    image: Image.Image
    task: str
    history: list[str]
    click: Click
    extra_system: str | None = None


def parse_click(raw: str, width: int, height: int) -> Click | None:
    m = _COORD_RE.match(raw)
    if m is None:
        return None
    return Click.from_relative(float(m.group(1)), float(m.group(2)), width, height)


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class QwenAgent:
    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
        device: str | None = None,
        dtype: torch.dtype | None = None,
        attn_implementation: str = "sdpa",
    ):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.model_id = model_id
        self.device = device or default_device()
        if dtype is None:
            dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.tokenizer.padding_side = "left"  # answers end every row
        self.tokenizer = self.processor.tokenizer
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, dtype=dtype, attn_implementation=attn_implementation
        ).to(self.device)
        self.model.eval()

    # ------------------------------------------------------------------ inputs

    def prompt_text(self, task: str, history: list[str], extra_system: str | None = None) -> str:
        """Chat-formatted prompt up to and including the pre-filled click prefix."""
        msgs = build_messages(None, task, history, extra_system)
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return text + CLICK_PREFIX

    def _encode(self, texts: list[str], images: list[Image.Image]):
        inputs = self.processor(text=texts, images=images, padding=True, return_tensors="pt")
        return inputs.to(self.device)

    # ------------------------------------------------------------------ predict

    @torch.inference_mode()
    def predict(
        self,
        image: Image.Image,
        task: str,
        history: list[str],
        extra_system: str | None = None,
        max_new_tokens: int = 24,
    ) -> Prediction:
        inputs = self._encode([self.prompt_text(task, history, extra_system)], [image])
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        raw = self.tokenizer.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return Prediction(parse_click(raw, *image.size), raw)

    @torch.inference_mode()
    def generate_free(self, image, task, history, extra_system=None, max_new_tokens=96) -> str:
        """Unconstrained generation (no pre-filled prefix), to check the model's own format."""
        msgs = build_messages(None, task, history, extra_system)
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self._encode([text], [image])
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tokenizer.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)

    # ------------------------------------------------------------------ score

    @torch.inference_mode()
    def score(self, items: list[ScoreItem]) -> list[torch.Tensor]:
        """Per-token log-probs (float32, CPU) of each item's canonical click answer.

        Sum a result for the click's log-likelihood. Items are scored in one padded batch;
        chunk large lists in the caller.
        """
        answers = [it.click.answer for it in items]
        texts = [self.prompt_text(it.task, it.history, it.extra_system) + a
                 for it, a in zip(items, answers)]
        inputs = self._encode(texts, [it.image for it in items])
        ans_ids = [self.tokenizer(a, add_special_tokens=False).input_ids for a in answers]

        # Left padding puts every answer at the end of its row. Check that tokenizing the
        # answer on its own matches how it was tokenized in context.
        for i, ids in enumerate(ans_ids):
            got = inputs.input_ids[i, -len(ids):].tolist()
            if got != ids:
                raise RuntimeError(
                    f"answer tokenization differs in context: {got} vs {ids} ({answers[i]!r})"
                )

        k = max(len(ids) for ids in ans_ids) + 1
        logits = self.model(**inputs, logits_to_keep=k).logits.float()  # (B, k, V)
        logp = torch.log_softmax(logits, dim=-1)
        results = []
        for i, ids in enumerate(ans_ids):
            n = len(ids)
            # logits at position t predict token t+1: the n answer tokens are predicted by
            # the n positions just before the last one.
            rows = logp[i, k - n - 1 : k - 1]
            tgt = torch.tensor(ids, device=rows.device)
            results.append(rows.gather(1, tgt[:, None]).squeeze(1).cpu())
        return results
