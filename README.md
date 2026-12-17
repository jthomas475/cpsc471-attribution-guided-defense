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

## Reproducing the report

The report (`report/main.tex`) reads every number, table and figure from one analysis run.

1. **Data.** `slurm/prepare.sbatch` (or `uv run python scripts/prepare.py --split <split> [--frac 0.25] --out $RUN`)
   downloads Multimodal-Mind2Web from Hugging Face (`osunlp/Multimodal-Mind2Web`), crops a
   1280x720 viewport per step, and writes `samples_<split>.jsonl` plus PNGs. The report uses all
   usable `test_website` steps (973), a hashed 25% subsample of `test_domain` (976), and 200
   `train` steps for threshold tuning. Crops, pop-up positions and random masks are seeded by a
   hash of the step id, so re-running gives identical screens.
2. **GPU stages** (Qwen3-VL-8B-Instruct, one 24-48 GB GPU; about 55 GPU-hours for the full test
   set): `scripts/run_pipeline.py --stages hooks,predict,attrib,cf,ig,faith,defense`. Each stage
   appends to `$RUN/*.jsonl` and skips finished units, so jobs can be resubmitted to resume.
   A quick check on a few steps: `--limit 20 --model Qwen/Qwen3-VL-2B-Instruct`.
3. **Analysis** (CPU only): `uv run python scripts/analyze.py --run $RUN --write-thresholds`
   tunes the defense thresholds on `train`, freezes them in `$RUN/thresholds.json`, and writes
   `$RUN/analysis/{summary.md, metrics.json, figs/}`.
4. **Report assets:** `uv run python scripts/report_assets.py --metrics $RUN/analysis/metrics.json
   --out report/gen` regenerates `report/gen/*.tex` (numbers and tables); copy the figures from
   `$RUN/analysis/figs/` to `report/figs/` and build with `cd report && latexmk -pdf main.tex`.
   `report/refresh.sh` does steps 3-4 end to end from a laptop with `ssh bouchet` access.

Where each result comes from (all computed by `analyze.py`): the Q1 table (attack variants,
prompt baselines, distance bins, split shift) from `preds`; the explanation table (pointing game,
AUROC) and the ID histogram from `attrib` and `cf`; the defense table and budget sweep from
`attrib`, `cf` and the frozen thresholds; the online-defense table from `defense`; the IG
convergence figure and deletion curves from `ig`, `ig_convergence`, `faith` and `ig_path.json`.

The run used in the report is `results/main` on Bouchet
(`/nfs/roberts/scratch/cpsc4710/cpsc4710_tzc2/results/main`, with worker outputs from all three
authors linked in by `slurm/link_workers.sh`).
