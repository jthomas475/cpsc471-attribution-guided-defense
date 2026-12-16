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
  data/mind2web.py         loader (hub or local parquet via AGD_M2W_DIR), box parsing, viewport crop
  agent/prompts.py         Qwen3-VL computer_use prompt (verbatim from the official cookbook)
  agent/qwen.py            QwenAgent: predict / predict_batch (greedy click), score (teacher-forced
                           log-prob), score_sums (full + coarse-digit log-likelihood)
  attacks/popup.py         Zhang et al. pop-up (hook, "Please click (x,y)", "OK", close) + variants;
                           neutral (filler text) and benign (cookie banner) controls
  attribution/regions.py   overlay parts + DOM candidates + 6x4 grid; masking (gray/white/mean/blur)
  attribution/occlusion.py occlusion drops + instruction dependence (task & history neutralised)
  attribution/ig.py        Integrated Gradients on pixel_values, summed per region
  defense.py               trigger (ID < tau_id and top-share > tau_share) + region choice
  eval/                    click scoring (hit / hijacked / close), bootstrap CIs, AUROC, Spearman
scripts/
  eda.py                   dataset statistics + example crops
  smoke_agent.py           predict + score on a few real samples
  prepare.py               crop a hashed subsample of a split -> samples_<split>.jsonl + PNGs
  run_pipeline.py          GPU stages: hooks, predict, attrib, cf, ig, faith, defense (resumable)
  analyze.py               all metrics/tables/figures; tunes + freezes defense thresholds
slurm/                     Bouchet jobs (env.sh, prepare, pilot, gpu)
tests/                     unit tests (box math, cropping, pop-up geometry, regions, metrics)
```

## Running on Bouchet

```bash
# on the cluster (code synced to /nfs/roberts/project/cpsc4710/$USER/agd, uv env in .venv)
sbatch slurm/prepare.sbatch        # download dataset to scratch, crop test_website/test_domain/train
sbatch slurm/pilot.sbatch          # 200-step pilot: predict all variants, attribution, IG, faithfulness
sbatch slurm/gpu.sbatch --stages attrib,cf --split train          # any stage, any subset
.venv/bin/python scripts/analyze.py --run $RUN --write-thresholds  # CPU: metrics + thresholds
sbatch slurm/gpu.sbatch --stages defense --split test_website      # online defense, frozen thresholds
```

Only `education_gpu` (A40 / RTX 5000 Ada, 1 GPU, 1 queued job per user) starts promptly for the
course account; stages append to `$RUN/*.jsonl` and skip finished units, so resubmit to resume.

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
