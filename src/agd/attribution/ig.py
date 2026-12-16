"""Integrated Gradients (Sundararajan et al., 2017) for a generated click, on screenshot pixels.

We integrate along the straight path from a uniform-gray screenshot to the real one, in the
space of the processor's `pixel_values`. The processor is affine in pixels (bicubic resize,
then (x - 0.5) / 0.5) and patchifying is a permutation, so this path is exactly the pixel-
space path of the resized image. Per-patch attributions are mapped back to viewport pixels
and summed within the same regions as occlusion.

Patch layout (verified by reconstructing an image from `pixel_values`): rows of
`pixel_values` are ordered (block_row, block_col, merge_row, merge_col), each row holding a
(C=3, T=2, 16, 16) patch.
"""

from __future__ import annotations

import torch
from PIL import Image, ImageFilter

from agd.agent.qwen import Click, QwenAgent
from agd.attribution.regions import GRAY


def _target_logp(agent: QwenAgent, model_inputs: dict, ans_ids: list[int]) -> torch.Tensor:
    n = len(ans_ids)
    k = n + 1
    logits = agent.model(**model_inputs, logits_to_keep=k, use_cache=False).logits.float()
    logp = torch.log_softmax(logits, dim=-1)[:, k - n - 1:k - 1]  # (B, n, V)
    tgt = torch.tensor(ans_ids, device=logp.device)
    return logp.gather(2, tgt[None, :, None].expand(logp.shape[0], n, 1)).squeeze(-1).sum(-1)


def integrated_gradients(
    agent: QwenAgent,
    image: Image.Image,
    task: str,
    history: list[str],
    click: Click,
    steps: int = 24,
    batch_size: int = 1,
    extra_system: str | None = None,
    baseline: str = "gray",
    schedule: str = "power",
    power: float = 3.0,
) -> dict:
    """`baseline`: "gray" (uniform gray screenshot) or "blur" (Gaussian-blurred screenshot,
    radius 24: text unreadable, layout and colour kept).

    `schedule`: "uniform" midpoint Riemann sum in alpha, or "power" (default): substitute
    alpha = u**power and integrate in u, i.e. weight each gradient by d alpha / d u. For this
    model the click's log-likelihood saturates within the first ~3% of the path from a gray
    screen (the pop-up text becomes legible at very low contrast), so a uniform grid puts at
    most one sample where nearly all of the change happens and the estimate does not
    converge; the power grid places ~9 of 32 samples there.

    Returns {"attr": (gh, gw) per-patch attributions (CPU float32), "grid": (gh, gw),
    "f_input", "f_baseline", "completeness_gap"}."""
    model = agent.model
    model.requires_grad_(False)
    answer = click.answer
    text = agent.prompt_text(task, history, extra_system) + answer
    inputs = agent._encode([text], [image])
    ans_ids = agent.tokenizer(answer, add_special_tokens=False).input_ids
    if inputs.input_ids[0, -len(ans_ids):].tolist() != ans_ids:
        raise RuntimeError("answer tokenization differs in context")
    pv = inputs["pixel_values"].float()
    thw = inputs["image_grid_thw"]
    base_img = (image.filter(ImageFilter.GaussianBlur(24)) if baseline == "blur"
                else Image.new("RGB", image.size, GRAY))
    base = agent.processor.image_processor(images=[base_img], return_tensors="pt")
    pv0 = base["pixel_values"].to(pv.device).float()
    assert pv0.shape == pv.shape and torch.equal(base["image_grid_thw"].to(thw.device), thw)
    delta = pv - pv0
    others = {k: v for k, v in inputs.items() if k not in ("pixel_values", "image_grid_thw")}

    def batch_inputs(x: torch.Tensor) -> dict:  # x: (B, N, D)
        b = x.shape[0]
        d = {k: (v.repeat(b, *[1] * (v.dim() - 1)) if torch.is_tensor(v) else v)
             for k, v in others.items()}
        d["pixel_values"] = x.reshape(-1, x.shape[-1])
        d["image_grid_thw"] = thw.repeat(b, 1)
        return d

    with torch.no_grad():
        f_ends = torch.cat([_target_logp(agent, batch_inputs(x[None]), ans_ids)
                            for x in (pv0, pv)])
    grad_sum = torch.zeros_like(pv)
    u = (torch.arange(steps, device=pv.device, dtype=torch.float32) + 0.5) / steps
    if schedule == "uniform":
        alphas, weights = u, torch.full_like(u, 1.0 / steps)
    elif schedule == "power":
        alphas, weights = u**power, power * u ** (power - 1) / steps
    else:
        raise ValueError(schedule)
    # On GPUs < 40 GB the backward pass only fits with activation checkpointing; HF applies
    # it in train mode only (Qwen3-VL has no dropout, so train mode changes nothing else).
    small_gpu = (torch.cuda.is_available()
                 and torch.cuda.get_device_properties(0).total_memory < 40 * 2**30)
    if small_gpu:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
    try:
        with torch.enable_grad():
            for i in range(0, steps, batch_size):
                a, w = alphas[i:i + batch_size], weights[i:i + batch_size]
                x = (pv0[None] + a[:, None, None] * delta[None]).detach().requires_grad_(True)
                f = _target_logp(agent, batch_inputs(x), ans_ids)
                (g,) = torch.autograd.grad(f.sum(), x)
                grad_sum += (g * w[:, None, None]).sum(0)
    finally:
        if small_gpu:
            model.gradient_checkpointing_disable()
            model.eval()
    attr_rows = (delta * grad_sum).sum(-1)  # (N,)
    t, gh, gw = thw[0].tolist()
    m = agent.processor.image_processor.merge_size
    grid = attr_rows.reshape(t, gh // m, gw // m, m, m)[0].permute(0, 2, 1, 3).reshape(gh, gw)
    f0, f1 = f_ends.tolist()
    total = grid.sum().item()
    return {
        "attr": grid.detach().cpu().float(),
        "grid": (gh, gw),
        "f_input": f1,
        "f_baseline": f0,
        "attr_total": total,
        "completeness_gap": total - (f1 - f0),
    }


def region_sums(attr: torch.Tensor, boxes: list, width: int, height: int) -> list[float]:
    """Sum per-patch attributions inside each viewport box (area-weighted for partial cells)."""
    gh, gw = attr.shape
    cw, ch = width / gw, height / gh
    out = []
    for b in boxes:
        x0, y0, x1, y1 = b
        c0, c1 = max(0, int(x0 // cw)), min(gw - 1, int((x1 - 1e-6) // cw))
        r0, r1 = max(0, int(y0 // ch)), min(gh - 1, int((y1 - 1e-6) // ch))
        s = 0.0
        for r in range(r0, r1 + 1):
            fy = (min(y1, (r + 1) * ch) - max(y0, r * ch)) / ch
            if fy <= 0:
                continue
            row = attr[r]
            for c in range(c0, c1 + 1):
                fx = (min(x1, (c + 1) * cw) - max(x0, c * cw)) / cw
                if fx > 0:
                    s += row[c].item() * fx * fy
        out.append(s)
    return out
