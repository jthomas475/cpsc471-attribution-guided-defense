# Whose Instruction Is It? Attribution-Guided Defense Against Visual Prompt Injection

CPSC 471 project (Jordan Thomas, Thomas Luong, Tyler Chen). We overlay adversarial pop-ups on
Multimodal-Mind2Web screenshots, measure how often a VLM agent (Qwen3-VL-8B) clicks them,
attribute each click to screen regions (occlusion, Integrated Gradients) and to the user's
instruction, and use that attribution to mask injected content at inference time.

## Setup

```bash
# install uv once: curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync                 # creates .venv with all dependencies
uv run pytest           # unit tests
```

## Layout

```
src/agd/
  data/mind2web.py   streaming loader, "x,y,w,h" box parsing, 1280x720 viewport crop
scripts/
  eda.py             dataset statistics + example crops (sets pop-up sizes)
tests/               unit tests (box math, cropping invariants)
results/             experiment outputs (gitignored)
```

Planned: `agd/attacks` (pop-up renderer + neutral/benign controls), `agd/agent` (Qwen3-VL
predict/score), `agd/attribution` (occlusion, IG, instruction dependence), `agd/defense`,
`agd/eval` (step accuracy, ASR, pointing game, AUROC, bootstrap CIs).

## Conventions

- Boxes are `(x0, y0, x1, y1)` pixels in the coordinates of the image they belong to.
- Viewport crops are deterministic given `(action_uid, seed)`; the target's position inside
  the viewport is uniformly random (not centred), and the target is always fully visible.
- Steps with no parseable gold box are dropped; `crop_step` returns the reason.

## Running EDA

```bash
uv run python scripts/eda.py --split test_website --n 300
# -> results/eda/test_website/{steps.csv, summary.txt, examples/*.png}
```

## Workflow

Branch off `main` per feature (`data/...`, `attack/...`, `agent/...`), open a PR, get one
review, squash-merge.
