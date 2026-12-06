# Fine-tuning SmolVLA with LoRA on LIBERO-Spatial

A small, fully reproducible experiment: fine-tune the open **SmolVLA** robot policy (450M parameters) with **LoRA** on the **LIBERO-Spatial** manipulation benchmark, and compare it with the published, fully fine-tuned `lerobot/smolvla_libero` checkpoint under identical evaluation conditions.

This is a learning project and a small-scale study, not a replication of the SmolVLA paper. Everything below is what I actually ran, including what went wrong.

## Result in one paragraph

With a short budget (3,000 steps, batch 8), LoRA fine-tuning solved **5/10** episodes at rank 64 and **2/10** at rank 16 on LIBERO-Spatial tasks 0-1, against **8/10** for the published baseline. The training loss was still falling, so I trained one rank-64 model about 13x longer (10,000 steps, batch 32). That model solved **8/10** on the same two tasks and **20/25 (80%)** on tasks 0-4, which is the same score as the published baseline on the same 25 episodes. With this few episodes the confidence intervals overlap heavily, so the honest reading is: *longer training clearly moved LoRA from well below the baseline to the same range as the baseline, but this study is too small to say LoRA is better, worse, or exactly equal.*

![Success rates](results/figures/success_rates.png)

## Contents

1. [Background: VLAs, SmolVLA, LIBERO, LoRA](#background)
2. [What I wanted to find out](#what-i-wanted-to-find-out)
3. [What I did](#what-i-did)
4. [Results](#results)
5. [How to read these results (and what they do not show)](#how-to-read-these-results)
6. [What went wrong along the way](#what-went-wrong-along-the-way)
7. [Reproduce it](#reproduce-it)
8. [Repository layout](#repository-layout)
9. [What I would do next](#what-i-would-do-next)
10. [References](#references)

## Background

**Vision-Language-Action (VLA) models.** A VLA takes camera images, a text instruction ("pick up the black bowl and place it on the plate") and usually the robot's own joint/gripper state, and outputs robot actions. Most are built by taking a pretrained vision-language model (VLM), which already understands images and text, and adding a component that produces actions. The policy is then trained by imitation learning on recorded demonstrations of a human (or scripted) operator doing the task.

**SmolVLA.** A compact open VLA from Hugging Face's LeRobot project (about 450M parameters). It pairs a small pretrained VLM with a separate, smaller "action expert" transformer. The expert is trained with *flow matching* to generate a **chunk** of future actions in one forward pass rather than one action at a time. `lerobot/smolvla_base` is the general pretrained checkpoint; it is meant to be fine-tuned on a specific robot or benchmark. See the [paper](https://arxiv.org/abs/2506.01844) for the architecture and pretraining details.

**Action chunks and `n_action_steps`.** The policy predicts a chunk of 50 actions, but a controller can execute only the first few and then re-plan from a fresh camera image. `n_action_steps` is how many predicted actions are executed before re-planning. Smaller values react to errors faster but cost more compute. It can change success rates a lot, so **all models here are evaluated with 10** (the published checkpoint's own configured value is also 10).

**LIBERO.** A simulated benchmark of tabletop manipulation with a Franka arm (MuJoCo/robosuite). It has four suites of 10 tasks each (Spatial, Object, Goal, Long). **LIBERO-Spatial** uses the same objects but different layouts: each task is "pick up the black bowl [at location X] and place it on the plate", and the model must read the scene to find the right bowl. Each episode is limited to 280 steps; an episode either triggers the environment's success condition or it does not. LeRobot's `lerobot/libero` dataset merges the four suites (40 tasks, 1,693 episodes); the 10 Spatial tasks are 432 of those episodes.

**LoRA (low-rank adaptation).** Instead of updating all weights, LoRA freezes the pretrained weights and trains small low-rank matrices added to selected layers. The **rank `r`** sets how many parameters the adapter has: higher rank is closer to full fine-tuning, lower rank is cheaper. With LeRobot's defaults, the adapters go on the `q_proj`/`v_proj` layers of the action expert plus the state and action projection layers. LoRA is attractive for VLAs because it fits on small GPUs and keeps the base model unchanged.

## What I wanted to find out

I wanted hands-on experience fine-tuning and evaluating a VLA end to end, with the discipline a research setting needs (fixed seeds, pinned versions, honest baselines, confidence intervals). The concrete questions were:

1. Can LoRA fine-tuning of SmolVLA on one LIBERO suite approach the success rate of the published, fully fine-tuned model?
2. Does LoRA rank (16 vs 64) matter?
3. How far does a short training budget get, and how much does longer training help?

My expectation at the start was that a short run would land well below the baseline and that more training would close much of the gap. I had no strong prior on rank.

## What I did

| | |
|---|---|
| Base model | `lerobot/smolvla_base` |
| Training data | `lerobot/libero`, pinned to revision `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4`, **only the 10 LIBERO-Spatial tasks (432 episodes)** |
| Method | LoRA, `alpha = r`, LeRobot default target modules, learning rate 1e-3 decaying to 1e-4 (the values LeRobot's PEFT guide suggests for LoRA) |
| Short runs | rank 64 and rank 16, **3,000 steps, batch 8** |
| Long run | rank 64, **10,000 steps, batch 32** (about 6 passes over the 432 episodes) |
| Baseline | the published `lerobot/smolvla_libero`, evaluated the same way |
| Evaluation | `lerobot-eval`, LIBERO-Spatial, 5 episodes per task, seed 42, `n_action_steps=10`, batch size 1. Short runs: tasks 0-1 (10 episodes). Long run and baseline: tasks 0-4 (25 episodes) |
| Statistics | 95% Wilson score intervals |
| Software | LeRobot pinned to commit `56d1c5b1829bb3f06e719f1bd80441bb117de77d`. Other (transitive) packages were not pinned, so exact versions are not recorded |
| Hardware | [Modal](https://modal.com): training on one L4, evaluation on one T4 |
| Cost | on the order of $5 of Modal credits in total (rough estimate, see the note on the ledger below) |

The pipeline in [`modal_vla.py`](modal_vla.py) runs on Modal so it survives closing a laptop. It is resumable (training resumes from the latest checkpoint, evaluation skips finished tasks), has a spend guard, and writes a ledger of every run with its seed, versions and estimated cost.

## Results

### Success rate

| Evaluation | Model | Success | Rate | 95% interval |
|---|---|---|---|---|
| Tasks 0-1 (10 episodes) | Published `smolvla_libero` | 8/10 | 80% | 49-94% |
| Tasks 0-1 (10 episodes) | LoRA r=16, 3k steps, batch 8 | 2/10 | 20% | 6-51% |
| Tasks 0-1 (10 episodes) | LoRA r=64, 3k steps, batch 8 | 5/10 | 50% | 24-76% |
| Tasks 0-1 (10 episodes) | **LoRA r=64, 10k steps, batch 32** | 8/10 | 80% | 49-94% |
| Tasks 0-4 (25 episodes) | Published `smolvla_libero` | 20/25 | 80% | 61-91% |
| Tasks 0-4 (25 episodes) | **LoRA r=64, 10k steps, batch 32** | 20/25 | 80% | 61-91% |

Per task (successes out of 5) on tasks 0-4: published baseline 4, 4, 5, 5, 2; long LoRA run 5, 3, 3, 5, 4. The two models fail on different tasks, but five episodes per task is far too few to read anything into that.

The same table is generated by [`scripts/make_figures.py`](scripts/make_figures.py) into [`results/summary.md`](results/summary.md), and every raw per-task result file is in [`results/eval/`](results/eval).

### Training loss

![Training loss](results/figures/loss_curves.png)

The three runs lie almost on top of each other for the first 3,000 steps (batch size 8 vs 32 makes little difference to loss per step), and the loss keeps falling to about 0.35 by step 10,000. The 3,000-step runs stopped while the loss was still dropping, which is why I tried a longer run. Lower loss does not guarantee higher success; here the success rate did rise.

### Example episodes (long LoRA run, task 1)

Task: *"pick up the black bowl next to the ramekin and place it on the plate"*.

| Success (episode 1, finished in 100 steps) | Failure (episode 0, hit the 280-step limit) |
|---|---|
| ![success](media/long_run_task1_success.gif) | ![failure](media/long_run_task1_failure.gif) |

Full-quality videos: [success](media/long_run_task1_success.mp4), [failure](media/long_run_task1_failure.mp4). In the success clip the arm reaches the bowl, grasps and lifts it, and the environment's success condition triggers at step 100. In the failure clip the arm moves around the plate area for the full 280 steps without completing the task. These are single, hand-picked examples to show what an episode looks like; they say nothing about how often each outcome occurs.

## How to read these results

**What the data supports**

- Under identical evaluation (same tasks, seed, episodes and `n_action_steps`), the long LoRA run scored 20/25, the same as the published model.
- Going from 3,000 steps/batch 8 to 10,000 steps/batch 32 took rank 64 from 5/10 to 8/10 on tasks 0-1, and the training loss from about 0.54 to about 0.35.

**What it does not support**

- **"LoRA is as good as full fine-tuning."** The intervals (61-91% each) are wide, and the comparison is not like-for-like: the LoRA models trained only on the 10 Spatial tasks, while the published checkpoint was trained on all 40 tasks. Its config shows the vision encoder was left trainable (a full fine-tune), unlike LoRA here, and I do not know the exact recipe or number of steps behind it.
- **"Longer training improved success" as a statistically established result.** 5/10 to 8/10 on 10 episodes each has overlapping intervals (24-76% vs 49-94%). The loss curve and the direction of the change agree, but I would want more episodes and several seeds before claiming it firmly. Also, steps and batch size changed together, so I cannot separate their effects.
- **Any conclusion about LoRA rank.** The rank 16 vs 64 comparison exists only at 3,000 steps, on 10 episodes, with intervals that overlap (6-51% vs 24-76%). Both runs were under-trained, so the gap may shrink or change with more training. I did not run rank 16 for longer.
- **Generalisation.** As is standard for LIBERO, evaluation uses the same 10 tasks the policy trained on (with varied starting states). It measures how reliably the policy performs those tasks, not whether it handles new ones.
- **Statistical power in general.** Five episodes per task, one seed (42). LeRobot's own guidance is 10 episodes per task averaged over 3 seeds.

## What went wrong along the way

Recording these because they changed the design and they matter if you reproduce this.

- **My first baseline was wrong.** I first tried to evaluate `smolvla_base` as an "untuned baseline" on LIBERO. It cannot run there (different state/action dimensions and camera setup). The correct baseline is the published `lerobot/smolvla_libero`.
- **An early Colab attempt scored 0/10.** A rank-64 model trained briefly on Colab and evaluated with `n_action_steps=50` solved nothing. I could not say which cause dominated, so I redesigned the study around training on the Spatial suite only and evaluating every model with `n_action_steps=10`. I did not isolate the effect of `n_action_steps` myself.
- **Evaluation memory.** Evaluating 5 episodes in parallel on Colab was killed (exit code -9, most likely out of memory; I did not confirm); I switched to one episode at a time (`--eval.batch_size=1`), and each task became its own resumable unit.
- **The detached run was cancelled once.** My first launcher ran the pipeline as a blocking remote call, and it was cancelled when I closed the session. Replacing it with a spawned call that lives on Modal fixed this. The 3k-step rank-16 run was resumed from its step-250 checkpoint.
- **The long run restarted three times.** The log shows the container restarting and resuming from the latest checkpoint at steps 1,000, 6,000 and 7,000 (I do not know the cause; Modal can reschedule containers). Resuming worked each time, but those minutes were paid for twice. That is why `results/ledger.jsonl` and the `minutes`/`usd` fields in `results/train/*.stats.json` (which only count the final attempt) **undercount the real spend**; the Modal billing dashboard is authoritative.

## Reproduce it

You need a Modal account with a payment method (GPUs are billed), Python 3, and:

```bash
pip install modal
python -m modal setup          # one time; opens a browser login
```

Short runs (rank 64 and rank 16, 3,000 steps, batch 8, evaluated on tasks 0-1 together with the baseline):

```bash
python -m modal run --detach modal_vla.py --stage pipeline
```

Long run (rank 64, 10,000 steps, batch 32, evaluated on tasks 0-4; the baseline is evaluated on tasks 2-4 as well):

```bash
python -m modal run --detach modal_vla.py --stage pipeline \
  --tag _b32 --batch 32 --ranks 64 --steps-max 10000 --minutes-per-run 180 \
  --tasks 0,1,2,3,4 --n-eps 5 --save-freq 1000
```

On Windows set `PYTHONUTF8=1` first. The pipeline starts with a 20-step smoke test and a 1-episode evaluation to prove the setup works and to measure speed, then trains and evaluates. It is safe to re-run: finished steps are skipped and interrupted training resumes. It stops if the estimated spend passes `--budget` (default $10).

Useful commands while it runs:

```bash
python -m modal app list                        # is it running?
python -m modal run modal_vla.py --stage summary  # results table and estimated spend
python -m modal volume get vla-runs /eval ./eval  # evaluation JSON and videos
```

Note: the 3k-step runs were launched with an earlier version of the launcher, before the `--tag` option and the spawned call were added. The training and evaluation commands inside the pipeline did not change.

To regenerate the figures and table from the raw files in `results/`:

```bash
pip install matplotlib
python scripts/make_figures.py
```

## Repository layout

```
modal_vla.py            the whole pipeline: training, evaluation, results table, spend guard
scripts/make_figures.py rebuilds the figures, results/summary.md and results/loss_curves.csv
results/
  summary.md            results table
  eval/<run>/task<N>.json   raw lerobot-eval output, one file per task
  train/<run>.stats.json    loss summary per run (time/cost cover the final attempt only)
  logs/train_<run>.log      full training logs (include the restarts)
  loss_curves.csv       (step, loss) per run, rebuilt from the logs
  ledger.jsonl          every run: seed, LeRobot commit, dataset revision, estimated cost
  figures/              the two charts above
media/                  example success and failure episodes (mp4 and gif)
```

## What I would do next

- Evaluate all 10 Spatial tasks with 10 episodes each over 3 seeds, as LeRobot recommends, to get intervals narrow enough to compare models.
- Re-evaluate the 3,000-step rank-64 model on tasks 2-4 so the before/after comparison covers the same 25 episodes.
- Run rank 16 (and 32, 128) at the longer budget, to see whether rank matters once training is no longer the bottleneck.
- Train with LeRobot's full LoRA recipe (100,000 steps, batch 32) for a like-for-like picture against the published model.
- Separate the effects of step count and batch size.

## References

- SmolVLA: Shukor et al., *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics*, 2025. [arXiv:2506.01844](https://arxiv.org/abs/2506.01844)
- [LeRobot](https://github.com/huggingface/lerobot), including its [LIBERO guide](https://huggingface.co/docs/lerobot/libero) and [PEFT/LoRA guide](https://huggingface.co/docs/lerobot/peft_training)
- LIBERO: Liu et al., *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning*, 2023. [arXiv:2306.03310](https://arxiv.org/abs/2306.03310)
- LoRA: Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- [`lerobot/smolvla_libero`](https://huggingface.co/lerobot/smolvla_libero) (published baseline) and [`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base)
