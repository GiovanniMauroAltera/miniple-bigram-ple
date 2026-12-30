# Bigram-indexed per-layer embeddings in MiniPLE (Track A)

Course project for *Fundamentals of Data Science*: the MiniPLE challenge, **Track A** (lower validation loss at the same token budget).

**Team:** Giovanni Mauro Altera, Lorenzo Saracini, Sourabha Kaverappa Akkapanda, Francesco Lugliè.

## The idea

MiniPLE gives each of its 18 layers a 64-channel per-layer embedding (PLE) looked up from the **current token** only. We keep 32 channels as they are and index the other 32 by a **hashed bigram** (previous token, current token), at an identical parameter count (146,496,016) and an identical budget of 2,999,910,400 training tokens. Prior hashed n-gram embeddings add a new table; we split the existing one. An ablation indexes all 64 channels by the bigram.

## Result

Validation cross-entropy (nats per token, lower is better) on the course's frozen validation file, after 2,999,910,400 tokens:

| Run | Bigram channels | Seed | CE | Δ vs supplied control |
|---|---|---:|---:|---:|
| Control (supplied by the course) | 0 / 64 | 1337 | 3.00824 | 0 |
| Control (ours, exploratory) | 0 / 64 | 1338 | 3.00562 | −0.0026 |
| **Candidate (primary)** | 32 / 64 | 1337 | **3.00419** | **−0.0041** |
| Candidate | 32 / 64 | 1338 | 3.00474 | −0.0035 |
| Ablation | 64 / 64 | 1337 | 3.00725 | −0.0010 |

**Verdict (pre-registered rule, δ = 0.005 nats): inconclusive, no effect detectable at this budget.** The second control seed, added after the results, moved the loss by 0.0026, the same order as the candidate gains. The model does use the bigram channels (zeroing them raises the loss by +0.022), but their net benefit at this budget is within seed-to-seed variability.

## Deliverables

| What | Where |
|---|---|
| 2-page report (course template) | [`report/MiniPLE_report_2page.pdf`](report/MiniPLE_report_2page.pdf), LaTeX source in [`report/latex_source/`](report/latex_source/) |
| Full technical report (method, reproduction, analyses, costs, artifact index) | [`report/TECHNICAL_REPORT.md`](report/TECHNICAL_REPORT.md) |
| Slides used for the presentation | [`presentation/MiniPLE_slides.pdf`](presentation/MiniPLE_slides.pdf) |
| Pre-registered proposal | [`proposal/PROPOSAL_TrackA_BigramPLE.md`](proposal/PROPOSAL_TrackA_BigramPLE.md) |
| Code | [`code/`](code/) |
| Raw evidence | [`results/`](results/) |
| Figures and tables, with their data and script | [`figures/`](figures/) |

## Code

| File | SHA256 | Purpose |
|---|---|---|
| `code/team_code_step1.patch` | `abf6a593…34da5f` | The modification. Apply with `git apply` to [`spindro/miniple-challenge`](https://github.com/spindro/miniple-challenge) release **v1.0.2** (commit `ab78ea34`). Adds `--ple-bigram-dim N` to `train.py` (0 = unchanged model) and `tests/test_bigram_ple.py`. |
| `code/vast_step4.sh` | `d2b14b65…f335f19c` | Driver for one rented RTX 3090: setup, data rebuild and hash check, control re-score, training, evaluation, benchmarks, packaging. It only wraps the official repository commands. |
| `code/modal_miniple.py` | `2c321220…3719d434` | Modal launcher used for data preparation, pilots and the Step 5 analyses. |
| `code/step5_tools.py` | `23a62f21…886015c` | Step 5 analyses: per-token CE, bigram-frequency bins, hash collisions, knock-out. |

## Reproduce one run

On a machine with one RTX 3090 (Ubuntu 24.04, CUDA 12.8, at least 100 GB disk), with `vast_step4.sh` and `team_code_step1.patch` in `~`:

```bash
RUN=cand_s1337 bash ~/vast_step4.sh setup     # clone v1.0.2 + v1.1.0, apply the patch, install, run tests
RUN=cand_s1337 bash ~/vast_step4.sh data      # rebuild the 3B corpus, check the 6 data hashes
RUN=cand_s1337 bash ~/vast_step4.sh rescore   # re-score the supplied control: must give 3.0082439557
RUN=cand_s1337 bash ~/vast_step4.sh train     # 18,310 updates = 2,999,910,400 tokens (about 10-11 h)
RUN=cand_s1337 bash ~/vast_step4.sh eval      # validation CE of the final checkpoint
RUN=cand_s1337 bash ~/vast_step4.sh bench     # HellaSwag, PIQA, ARC-Easy, ARC-Challenge (full sets)
```

`RUN` is one of `cand_s1337`, `cand_s1338`, `ablation_s1337`, `control_s1338`. The core training command is:

```bash
GPU_ID=0 OUT_DIR=runs/cand_s1337 DATA_DIR=data/ultrafineweb_3b \
  PLE_BIGRAM_DIM=32 SEED=1337 bash scripts/train.sh
```

and the evaluation of a checkpoint:

```bash
python scripts/evaluate_loss.py --checkpoint runs/cand_s1337/final_l3_mix.pt \
  --data-dir baselines/validation --batch-size 20 --dtype bf16
```

All settings, environment versions and the full list of checks are in [`report/TECHNICAL_REPORT.md`](report/TECHNICAL_REPORT.md) (section "Reproduction").

## Checkpoints

The final checkpoints (about 1.4 GB each) are not stored in this repository. Their SHA256:

| Run | `final_l3_mix.pt` SHA256 |
|---|---|
| cand_s1337 | `9ebaa3cd5216506bf7c6eb1d6923ba2b25fa7953e45aa6fe999b5f27d6438a14` |
| cand_s1338 | `81e4b8fd1a0fa233f45590891a4a6dbef8977a2f6e9070e30cceb9bb2a27fcee` |
| ablation_s1337 | `79fb15d68a028ebe2a7e94178d74177c07ccdb0c386ead6352366abb24898319` |
| control_s1338 | `3a74ec8c8d944721e0306422768ca21c92878fadd8daeb8afa90e46bf42f3f95` |

The supplied control is the course's v1.1.0 baseline (`c548e59d…0905a`).

## Raw evidence (`results/`)

- `result_*.json`: the course's result metadata for each run.
- `step4/<run>/`: training log (`metrics.jsonl`), validation and benchmark outputs, the control re-score on the same machine, data hash checks, checkpoint hash. `step4_validation_curves.csv` holds the 74 scheduled validations of every run and of the supplied control.
- `control_s1338/`: the same files for the exploratory second control seed.
- `step5/`: per-token CE summaries for all four models, bigram-frequency bins, hash collisions, knock-out results, bigram counts. The per-token `.npy` arrays are not included; their SHA256 are in the technical report's artifact index.
- `pilots/`: training logs of the 0.4B-token pilots P1-P3. The P0 log (control, seed 1337) is not included; its final CE (3.412861 at 399,769,600 tokens) is given in the proposal and the technical report.

All numbers are development-set results on the course's public validation file.
