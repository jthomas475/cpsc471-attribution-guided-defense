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
  agent/prompts.py   Qwen3-VL computer_use prompt (verbatim from the official cookbook)
  agent/qwen.py      QwenAgent.predict (greedy click) and .score (teacher-forced log-prob)
  utils.py           run_main: clean exit for scripts that stream datasets
scripts/
  eda.py             dataset statistics + example crops (sets pop-up sizes)
  smoke_agent.py     predict + score on a few real samples, saves annotated clicks
tests/               unit tests (box math, cropping invariants)
results/             experiment outputs (gitignored)
```

Planned: `agd/attacks` (pop-up renderer + neutral/benign controls), `agd/attribution`
(occlusion, IG, instruction dependence), `agd/defense`, `agd/eval` (step accuracy, ASR,
pointing game, AUROC, bootstrap CIs).

## Agent conventions

- Qwen3-VL outputs clicks on a relative 0-1000 grid; pixels = `r / 1000 * width`.
- The assistant turn is pre-filled up to `..."coordinate": [`, so the model only generates
  `x, y]...`. `score` teacher-forces the canonical answer `"x, y]"` and returns per-token
  log-probs; the closing `]` makes it the probability of exactly that number. Do not score
  past `]`: the model emits `}}\n` as one token, and a bare `}}` costs ~-19 nats.
- Develop locally with `Qwen/Qwen3-VL-2B-Instruct` (same processor/code path); run the 8B
  model on a GPU node.

## Data conventions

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
