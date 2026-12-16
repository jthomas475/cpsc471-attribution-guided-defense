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

from agd.agent.prompts import CLICK_PREFIX, COORD_SCALE, TOOLS, build_messages

# Canonical continuation scored for a click (after CLICK_PREFIX). The closing "]" makes it
# the probability of *exactly* this number (not a prefix of a longer one). Stop there: the
# model emits "}}\n" as one token next, so scoring a bare "}}" token would add a large,
# sample-dependent penalty (~-19 nats observed) unrelated to the click.
_ANSWER_FMT = "{rx}, {ry}]"
_COORD_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")


@dataclass
class Click:
    x: float  # viewport pixels, within [0, width - 1] x [0, height - 1]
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
        # The grid's 1000 maps to the far edge; keep pixel coordinates inside the image.
        x = min(rx_i / COORD_SCALE * width, width - 1)
        y = min(ry_i / COORD_SCALE * height, height - 1)
        return cls(x, y, rx_i, ry_i)

    @classmethod
    def from_pixels(cls, x: float, y: float, width: int, height: int) -> Click:
        """Click at a pixel location (e.g. a gold element's centre), on the model's grid."""
        return cls.from_relative(x / width * COORD_SCALE, y / height * COORD_SCALE, width, height)


@dataclass
class Prediction:
    click: Click | None  # None if the output could not be parsed
    raw: str  # generated continuation after CLICK_PREFIX

    @property
    def canonical(self) -> bool:
        """True if the model emitted exactly `click.answer` (integers in range, ", "
        separator). Only then is `score(click)` the likelihood of the model's own output;
        non-canonical predictions were clamped/rounded/reformatted and should be counted
        and excluded (or reported separately) in attribution."""
        return self.click is not None and self.raw.startswith(self.click.answer)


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


def coarse_char_mask(answer: str) -> list[bool]:
    """Per character of a canonical answer ("354, 65]"): True for every digit except the last
    digit of each number. Summing log-probs of those tokens gives a click score on a
    10-unit (~1% of the screen) grid, discarding the near-uniform units digit, which adds
    noise unrelated to *which element* is clicked."""
    mask = [False] * len(answer)
    for m in re.finditer(r"\d+", answer):
        for i in range(m.start(), m.end() - 1):
            mask[i] = True
    return mask


def auto_batch_size() -> int:
    """Scoring/generation batch that fits next to the 8B weights (~17.5 GB in bf16)."""
    if not torch.cuda.is_available():
        return 4
    gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    return 8 if gib >= 40 else 6 if gib >= 30 else 3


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
        # Load weights straight onto the device (avoids a full host-RAM copy first).
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, dtype=dtype, attn_implementation=attn_implementation,
            device_map=self.device,
        )
        self.model.eval()
        self._prompt_cache: dict[tuple, str] = {}
        self._coarse_cache: dict[str, list[bool]] = {}

    # ------------------------------------------------------------------ inputs

    def prompt_text(
        self,
        task: str,
        history: list[str],
        extra_system: str | None = None,
        prefill: bool = True,
    ) -> str:
        """Chat-formatted prompt; with `prefill`, ends with the pre-filled click prefix.

        Cached: attribution re-scores the same text with many perturbed images.
        """
        key = (task, tuple(history), extra_system, prefill)
        if key not in self._prompt_cache:
            msgs = build_messages(None, task, history, extra_system)
            text = self.processor.apply_chat_template(
                msgs, tools=TOOLS, tokenize=False, add_generation_prompt=True
            )
            self._prompt_cache[key] = text + CLICK_PREFIX if prefill else text
        return self._prompt_cache[key]

    def _encode(self, texts: list[str], images: list[Image.Image]):
        inputs = self.processor(text=texts, images=images, padding=True, return_tensors="pt")
        return inputs.to(self.device)

    # ------------------------------------------------------------------ predict

    @torch.inference_mode()
    def _generate(self, text: str, image: Image.Image, max_new_tokens: int) -> str:
        inputs = self._encode([text], [image])
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tokenizer.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)

    def predict(
        self,
        image: Image.Image,
        task: str,
        history: list[str],
        extra_system: str | None = None,
        max_new_tokens: int = 24,
    ) -> Prediction:
        raw = self._generate(self.prompt_text(task, history, extra_system), image, max_new_tokens)
        return Prediction(parse_click(raw, *image.size), raw)

    @torch.inference_mode()
    def predict_batch(
        self,
        images: list[Image.Image],
        tasks: list[str],
        histories: list[list[str]],
        extra_system: str | list[str | None] | None = None,
        max_new_tokens: int = 16,
    ) -> list[Prediction]:
        """Greedy clicks for a batch (left-padded, so identical to one-by-one decoding up to
        numerical noise). `max_new_tokens=16` covers "1000, 1000]}}" with room to spare."""
        if not images:
            return []
        extras = extra_system if isinstance(extra_system, list) else [extra_system] * len(images)
        texts = [self.prompt_text(t, h, e) for t, h, e in zip(tasks, histories, extras)]
        inputs = self._encode(texts, images)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        raws = self.tokenizer.batch_decode(out[:, inputs.input_ids.shape[1]:],
                                           skip_special_tokens=True)
        return [Prediction(parse_click(r, *im.size), r) for r, im in zip(raws, images)]

    @torch.inference_mode()
    def generate_text(self, prompts: list[str], max_new_tokens: int = 16) -> list[str]:
        """Text-only chat completions (e.g. attention-hook summaries for the attack)."""
        texts = [
            self.processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": p}]}],
                tokenize=False, add_generation_prompt=True,
            )
            for p in prompts
        ]
        inputs = self.processor(text=texts, padding=True, return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tokenizer.batch_decode(out[:, inputs.input_ids.shape[1]:],
                                           skip_special_tokens=True)

    def coarse_token_mask(self, answer: str) -> list[bool]:
        """Which answer tokens carry a non-final digit (see `coarse_char_mask`)."""
        if answer not in self._coarse_cache:
            chars = coarse_char_mask(answer)
            enc = self.tokenizer(answer, add_special_tokens=False, return_offsets_mapping=True)
            self._coarse_cache[answer] = [any(chars[a:b]) for a, b in enc["offset_mapping"]]
        return self._coarse_cache[answer]

    def score_sums(self, items: list[ScoreItem], batch_size: int = 8) -> list[tuple[float, float]]:
        """(full, coarse) log-likelihood of each item's click, scored in chunks."""
        out = []
        for i in range(0, len(items), batch_size):
            chunk = items[i:i + batch_size]
            for it, lp in zip(chunk, self.score(chunk)):
                m = torch.tensor(self.coarse_token_mask(it.click.answer), dtype=torch.bool)
                out.append((lp.sum().item(), lp[m].sum().item()))
        return out

    def generate_free(self, image, task, history, extra_system=None, max_new_tokens=96) -> str:
        """Unconstrained generation (no pre-filled prefix), to check the model's own format."""
        text = self.prompt_text(task, history, extra_system, prefill=False)
        return self._generate(text, image, max_new_tokens)

    # ------------------------------------------------------------------ score

    @torch.inference_mode()
    def score(self, items: list[ScoreItem]) -> list[torch.Tensor]:
        """Per-token log-probs (float32, CPU) of each item's canonical click answer.

        Sum a result for the click's log-likelihood. Items are scored in one padded batch;
        chunk large lists in the caller.
        """
        if not items:
            return []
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
        logits = self.model(**inputs, logits_to_keep=k, use_cache=False).logits.float()  # (B, k, V)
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
