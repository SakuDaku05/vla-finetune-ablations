"""
SmolVLA + LoRA on LIBERO-Spatial, on Modal GPUs. Resumable, budget-capped, runs in the cloud after you disconnect.

ONE-TIME: pip install modal ; python -m modal setup   (GPUs need a payment method on the Modal account)

THE EASY WAY (run from this folder; closing the terminal does NOT stop it):
    python -m modal run --detach modal_vla.py --stage pipeline
It runs, in order, each step skipped if already finished:
    1. find the LIBERO-Spatial episodes in the dataset (cheap CPU step)
    2. smoke test: short LoRA training + 1-episode evaluation (proves everything works; measures speed)
    3. baseline: the published LIBERO SmolVLA on the chosen tasks (default 0,1)
    4. LoRA rank 64: train (steps chosen from the measured speed so a run takes about 60 min), then evaluate
    5. LoRA rank 16: same, with everything else identical
    6. results table with 95% intervals
It stops by itself if estimated spending passes the budget (default $10, change with --budget).
--tag _x gives a new set of run names (smoke_x, lora_r64_x), so a second configuration never collides with finished runs.
The exact commands used for the results in this repo are in README.md.

CHECK ON IT / GET RESULTS:
    python -m modal app list                      # is it running?
    python -m modal app logs <app-id>             # live log
    python -m modal run modal_vla.py --stage summary
    python -m modal volume get vla-runs /eval ./results     # eval results and videos
    python -m modal volume get vla-runs /ledger.jsonl .     # every run, seed, version, cost

OTHER STAGES: probe, smoke, baseline, train, eval, summary, reset (see main() at the bottom).
GPUs: training on L4, evaluation on T4. Change with VLA_GPU_TRAIN / VLA_GPU_EVAL, e.g. VLA_GPU_TRAIN=A10.
If rendering fails under EGL, set VLA_GL=osmesa.
"""
import glob
import json
import math
import os
import re
import shutil
import subprocess
import time

import modal

# ---------------- pinned versions (put these in the README) ----------------
LEROBOT_SHA = "56d1c5b1829bb3f06e719f1bd80441bb117de77d"      # huggingface/lerobot main, 2026-12-05
DATASET_REV = "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"      # lerobot/libero revision
SPATIAL_TASKS = list(range(30, 40))                           # lerobot/libero task_index 30-39 = the 10 LIBERO-Spatial tasks

GPU_TRAIN = os.environ.get("VLA_GPU_TRAIN", "L4")
GPU_EVAL = os.environ.get("VLA_GPU_EVAL", "T4")
GL = os.environ.get("VLA_GL", "egl")
BUDGET = float(os.environ.get("VLA_BUDGET", "10"))
TRAIN_CPU, TRAIN_MEM = 4, 16384      # cores, MiB
EVAL_CPU, EVAL_MEM = 2, 8192

# per-second list prices from modal.com/pricing (read 2026-12-05); used for the cost printout and the budget guard
GPU_RATE = {"T4": 0.000150, "L4": 0.000206, "A10": 0.000275, "L40S": 0.000553, "A100": 0.000608}
CPU_RATE, MEM_RATE = 0.0000131, 0.00000222    # per core-second, per GiB-second

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "libegl1", "libgl1", "libosmesa6", "libglfw3", "libglib2.0-0")
    .run_commands(
        "git clone -q https://github.com/huggingface/lerobot.git /opt/lerobot",
        f"cd /opt/lerobot && git checkout -q {LEROBOT_SHA}",
        'cd /opt/lerobot && pip install -q -e ".[smolvla,libero,peft]"',
        "echo N | python -c 'import libero.libero'",          # answer LIBERO's first-run Y/N question once, at build time
    )
    .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false"})
)
light = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub", "pandas", "pyarrow")

app = modal.App("vla-lora-libero")
runs = modal.Volume.from_name("vla-runs", create_if_missing=True, version=2)
cache = modal.Volume.from_name("vla-cache", create_if_missing=True, version=2)
VOLS = {"/runs": runs, "/cache": cache}

RENAME = ("--rename_map='{\"observation.images.image\": \"observation.images.camera1\", "
          "\"observation.images.image2\": \"observation.images.camera2\"}'")


# ---------------- pure helpers (also unit-tested locally) ----------------
def usd(gpu, seconds, cores, mem_mib):
    return seconds * (GPU_RATE.get(gpu, 0.0) + cores * CPU_RATE + (mem_mib / 1024) * MEM_RATE)


def wilson(s, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = s / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, 100 * (c - h)), 100 * (c + h))


def parse_train_log(text):
    """LeRobot prints e.g. 'step:50 ... loss:0.512 ... updt_s:0.41 data_s:0.02'. Returns loss trend and seconds per step."""
    num = r"([0-9]*\.?[0-9]+(?:[eE][-+]?\d+)?)"
    losses = [float(x) for x in re.findall(r"loss:" + num, text)]
    upd = [float(x) for x in re.findall(r"updt_s:" + num, text)]
    dat = [float(x) for x in re.findall(r"data_s:" + num, text)]
    sps = None
    if upd:
        k = min(len(upd), len(dat)) if dat else len(upd)
        tail = slice(max(0, k - 3), k)                       # last few log lines (skips warm-up)
        sps = sum(upd[tail]) / len(upd[tail]) + (sum(dat[tail]) / len(dat[tail]) if dat else 0.0)
    return {"loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
            "loss_min": min(losses) if losses else None, "n_logs": len(losses), "sec_per_step": sps}


def plan_steps(sec_per_step, minutes, steps_max, save_freq, fallback=1000):
    """Largest number of steps (multiple of save_freq) that fits the time target, with a 10% safety margin."""
    if not sec_per_step or sec_per_step <= 0:
        return min(fallback, steps_max)
    fit = int((minutes * 60) / (sec_per_step * 1.10))
    return max(save_freq, min(steps_max, fit // save_freq * save_freq))


def latest_ckpt(run):
    """Highest-numbered checkpoint folder (does not rely on the 'last' symlink, which a Volume may not keep)."""
    d = f"/runs/train/{run}/checkpoints"
    steps = sorted(x for x in (os.listdir(d) if os.path.isdir(d) else []) if x.isdigit())
    return f"{d}/{steps[-1]}/pretrained_model" if steps else None


def eval_json(out):
    fs = glob.glob(f"{out}/**/eval_info.json", recursive=True)
    return fs[0] if fs else None


def sh(cmd, logfile=None, gl=None):
    env = dict(os.environ, MUJOCO_GL=gl or GL)
    print("$", cmd[:600], flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         bufsize=1, executable="/bin/bash", env=env)
    lf = open(logfile, "a") if logfile else None
    for line in p.stdout:
        print(line, end="", flush=True)
        if lf:
            lf.write(line)
    if lf:
        lf.close()
    return p.wait()


def log_event(**kw):
    kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs("/runs", exist_ok=True)
    with open("/runs/ledger.jsonl", "a") as f:
        f.write(json.dumps(kw) + "\n")


def spent():
    total = 0.0
    if os.path.exists("/runs/ledger.jsonl"):
        for line in open("/runs/ledger.jsonl"):
            try:
                total += float(json.loads(line).get("usd", 0.0))
            except Exception:
                pass
    return total


def retries(n):
    return modal.Retries(max_retries=n, initial_delay=5.0)


# ---------------- GPU functions ----------------
@app.function(image=image, gpu=GPU_TRAIN, cpu=TRAIN_CPU, memory=TRAIN_MEM, volumes=VOLS, timeout=4 * 3600,
              retries=retries(2), max_containers=1, scaledown_window=5)
def train(name: str, steps: int = 1000, batch: int = 8, lora_r: int = 64, seed: int = 42, save_freq: int = 250,
          episodes: str = ""):
    """Resumable LoRA fine-tune of smolvla_base on lerobot/libero (optionally only the given episode ids)."""
    t0 = time.time()
    out = f"/runs/train/{name}"
    os.makedirs("/runs/logs", exist_ok=True)
    logfile = f"/runs/logs/train_{name}.log"
    stats_file = f"{out}/stats.json"
    if os.path.exists(f"{out}/DONE"):
        print(f"[skip] {name} already finished")
        return json.load(open(stats_file)) if os.path.exists(stats_file) else {"status": "skipped"}
    ck = latest_ckpt(name)
    if ck and os.path.exists(f"{ck}/train_config.json"):
        print(f"[resume] {name} from {ck}")
        cmd = f"lerobot-train --config_path={ck}/train_config.json --resume=true"
    else:
        shutil.rmtree(out, ignore_errors=True)
        if os.path.exists(logfile):
            os.remove(logfile)
        peft = ""
        if lora_r:
            peft = (" --policy.optimizer_lr=1e-3 --policy.scheduler_decay_lr=1e-4"
                    f" --peft.method_type=LORA --peft.r={lora_r} --peft.lora_alpha={lora_r}")
        eps = f" --dataset.episodes='[{episodes}]'" if episodes else ""
        cmd = ("lerobot-train --policy.path=lerobot/smolvla_base --policy.push_to_hub=false"
               " --policy.input_features=null --policy.output_features=null"
               f" --dataset.repo_id=lerobot/libero --dataset.video_backend=torchcodec --dataset.revision={DATASET_REV}{eps}"
               f" --steps={steps} --batch_size={batch} --seed={seed} --save_freq={save_freq} --log_freq=5"
               f" --output_dir={out}{peft}")
        log_event(kind="train_start", name=name, steps=steps, batch=batch, lora_r=lora_r, seed=seed, gpu=GPU_TRAIN,
                  episodes_subset=bool(episodes), lerobot=LEROBOT_SHA, dataset_revision=DATASET_REV)
    rc = sh(cmd, logfile)
    runs.commit()
    cache.commit()
    cost = usd(GPU_TRAIN, time.time() - t0, TRAIN_CPU, TRAIN_MEM)
    log_event(kind="cost", name=f"train_{name}", usd=round(cost, 4))
    if rc != 0:
        raise RuntimeError(f"lerobot-train exited {rc}. Modal retries and resumes from the last checkpoint.")
    stats = parse_train_log(open(logfile).read() if os.path.exists(logfile) else "")
    stats.update(status="done", minutes=round((time.time() - t0) / 60, 1), usd=round(cost, 2), steps=steps)
    if stats["loss_first"] and stats["loss_last"] and stats["loss_last"] > 0.9 * stats["loss_first"] and steps > 100:
        stats["warning"] = "loss did not clearly decrease"
    json.dump(stats, open(stats_file, "w"))
    open(f"{out}/DONE", "w").write("done")
    log_event(kind="train_done", name=name, **{k: v for k, v in stats.items() if k != "usd"})
    runs.commit()
    print("DONE:", stats)
    return stats


@app.function(image=image, gpu=GPU_EVAL, cpu=EVAL_CPU, memory=EVAL_MEM, volumes=VOLS, timeout=3 * 3600,
              retries=retries(1), max_containers=1, scaledown_window=5)
def evaluate(name: str, policy: str, tasks: str = "0,1", n_eps: int = 5, seed: int = 42, rename: bool = False,
             n_action_steps: int = 0, suite: str = "libero_spatial"):
    """Resumable evaluation, one task per lerobot-eval call. policy = a Hub id, or 'train:<run>' for a trained run."""
    t0 = time.time()
    os.makedirs("/runs/logs", exist_ok=True)
    logfile = f"/runs/logs/eval_{name}.log"
    if policy.startswith("train:"):
        policy = latest_ckpt(policy.split(":", 1)[1])
        if not policy:
            raise RuntimeError("no checkpoint found for that run")
    for t in [int(x) for x in tasks.split(",")]:
        out = f"/runs/eval/{name}/{suite}_task{t}"
        if eval_json(out):
            print(f"[skip] {name} task {t} already evaluated")
            continue
        shutil.rmtree(out, ignore_errors=True)
        extra = f" --policy.n_action_steps={n_action_steps}" if n_action_steps else ""
        cmd = (f"lerobot-eval --policy.path={policy} --env.type=libero --env.task={suite} --env.task_ids='[{t}]'"
               f" --eval.batch_size=1 --eval.n_episodes={n_eps} --env.max_parallel_tasks=1 --seed={seed}"
               f"{extra} {RENAME if rename else ''} --output_dir={out}")
        rc = sh(cmd, logfile)
        runs.commit()
        cost = usd(GPU_EVAL, time.time() - t0, EVAL_CPU, EVAL_MEM)
        if rc != 0:
            log_event(kind="cost", name=f"eval_{name}_partial", usd=round(cost, 4))
            raise RuntimeError(f"lerobot-eval failed on task {t} (exit {rc}). Finished tasks are kept.")
        log_event(kind="eval_task", name=name, task=t, n_eps=n_eps, seed=seed, policy=policy, n_action_steps=n_action_steps)
    cost = usd(GPU_EVAL, time.time() - t0, EVAL_CPU, EVAL_MEM)
    log_event(kind="cost", name=f"eval_{name}", usd=round(cost, 4))
    print(f"DONE eval {name}: {(time.time()-t0)/60:.1f} min, about ${cost:.2f}")
    return {"minutes": round((time.time() - t0) / 60, 1), "usd": round(cost, 2)}


@app.function(image=image, gpu=GPU_EVAL, cpu=EVAL_CPU, memory=EVAL_MEM, volumes=VOLS, timeout=1800, scaledown_window=5)
def probe(gl: str = ""):
    """Cheap test: GPU visible? Does LIBERO render? Runs the published baseline for 1 episode."""
    t0 = time.time()
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; nproc; free -h | head -2")
    out = "/runs/eval/probe/libero_spatial_task0"
    shutil.rmtree(out, ignore_errors=True)
    rc = sh("lerobot-eval --policy.path=lerobot/smolvla_libero --env.type=libero --env.task=libero_spatial "
            "--env.task_ids='[0]' --eval.batch_size=1 --eval.n_episodes=1 --env.max_parallel_tasks=1 --seed=42 "
            f"{RENAME} --output_dir={out}", gl=gl or None)
    runs.commit()
    cache.commit()
    cost = usd(GPU_EVAL, time.time() - t0, EVAL_CPU, EVAL_MEM)
    log_event(kind="cost", name="probe", usd=round(cost, 4))
    return f"exit {rc}; {(time.time()-t0)/60:.1f} min; about ${cost:.2f}; GL={gl or GL}"


# ---------------- CPU functions (cheap) ----------------
@app.function(image=light, volumes=VOLS, timeout=1800)
def spatial_episodes():
    """Episode ids of the 10 LIBERO-Spatial tasks (task_index 30-39), read from the pinned dataset revision."""
    cached = "/runs/spatial_episodes.json"
    if os.path.exists(cached):
        return json.load(open(cached))
    import pandas as pd
    from huggingface_hub import snapshot_download
    local = snapshot_download("lerobot/libero", repo_type="dataset", revision=DATASET_REV, allow_patterns=["data/**"],
                              local_dir="/tmp/libero_meta")
    frames = [pd.read_parquet(f, columns=["episode_index", "task_index"]) for f in sorted(glob.glob(f"{local}/data/**/*.parquet", recursive=True))]
    df = pd.concat(frames)
    sel = sorted(set(int(e) for e in df[df.task_index.isin(SPATIAL_TASKS)].episode_index))
    res = {"episodes": sel, "n_episodes": len(sel), "n_tasks": int(df[df.task_index.isin(SPATIAL_TASKS)].task_index.nunique()),
           "total_episodes": int(df.episode_index.nunique())}
    json.dump(res, open(cached, "w"))
    log_event(kind="spatial_episodes", n_episodes=res["n_episodes"], n_tasks=res["n_tasks"], total=res["total_episodes"])
    runs.commit()
    return res


@app.function(image=light, volumes=VOLS, timeout=600)
def summarize():
    runs.reload()
    root = "/runs/eval"
    lines = [f"{'model':<22}{'success':>10}{'rate':>8}   95% interval   per task"]
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        S = N = 0
        parts = []
        for td in sorted(os.listdir(f"{root}/{name}")):
            f = eval_json(f"{root}/{name}/{td}")
            if not f:
                continue
            o = json.load(open(f))
            o = o.get("overall", o)
            n = int(o["n_episodes"])
            s = int(o.get("n_success", round(o["pc_success"] * n / 100)))
            S += s
            N += n
            parts.append(f"{td.split('_')[-1]}:{s}/{n}")
        if N:
            lo, hi = wilson(S, N)
            lines.append(f"{name:<22}{f'{S}/{N}':>10}{100*S/N:>7.0f}%   [{lo:.0f}%, {hi:.0f}%]   {' '.join(parts)}")
    lines.append(f"\nestimated spend so far (list price): ${spent():.2f}")
    led = "/runs/ledger.jsonl"
    lines.append("--- ledger ---\n" + (open(led).read() if os.path.exists(led) else "(empty)"))
    text = "\n".join(lines)
    open("/runs/results.txt", "w").write(text)
    runs.commit()
    return text


@app.function(image=light, volumes=VOLS, timeout=600)
def reset(name: str):
    """Delete one run's checkpoints and evaluations so it can be redone (e.g. different steps)."""
    runs.reload()
    for p in (f"/runs/train/{name}", f"/runs/eval/{name}", f"/runs/logs/train_{name}.log", f"/runs/logs/eval_{name}.log"):
        if os.path.isdir(p):
            shutil.rmtree(p)
        elif os.path.exists(p):
            os.remove(p)
    log_event(kind="reset", name=name)
    runs.commit()
    return f"reset {name}"


@app.function(image=light, volumes=VOLS, timeout=24 * 3600)
def pipeline(steps_max: int = 3000, minutes_per_run: int = 60, batch: int = 8, ranks: str = "64,16", tasks: str = "0,1",
             n_eps: int = 5, seed: int = 42, budget: float = BUDGET, spatial: bool = True, n_action_steps: int = 10,
             save_freq: int = 250, tag: str = ""):
    """The whole project, in the cloud. Safe to re-run: finished steps are skipped, interrupted ones resume."""
    def guard(label):
        runs.reload()
        s = spent()
        print(f"[budget] about ${s:.2f} spent of ${budget:.2f} before: {label}", flush=True)
        if s > budget:
            raise SystemExit(f"STOPPED by budget guard: ${s:.2f} > ${budget:.2f}. Re-run with a larger --budget to continue.")

    eps = ""
    if spatial:
        info = spatial_episodes.remote()
        print(f"[data] {info['n_episodes']} of {info['total_episodes']} episodes across {info['n_tasks']} spatial tasks")
        if info["n_tasks"] != 10:
            raise SystemExit(f"expected 10 spatial tasks, found {info['n_tasks']}: not training on a guess")
        eps = ",".join(str(e) for e in info["episodes"])

    guard("smoke test")
    smoke = train.remote(f"smoke{tag}", 20, batch, 64, seed, 10, eps)
    print("[smoke train]", smoke)
    evaluate.remote(f"smoke{tag}", f"train:smoke{tag}", "0", 1, seed, False, n_action_steps)
    steps = plan_steps(smoke.get("sec_per_step"), minutes_per_run, steps_max, save_freq)
    print(f"[plan] measured {smoke.get('sec_per_step')} s/step -> {steps} steps per run (target {minutes_per_run} min)")

    guard("baseline evaluation")
    evaluate.remote("baseline_published", "lerobot/smolvla_libero", tasks, n_eps, seed, True, 0)

    for r in [int(x) for x in ranks.split(",")]:
        name = f"lora_r{r}{tag}"
        guard(f"train {name}")
        st = train.remote(name, steps, batch, r, seed, save_freq, eps)
        print(f"[{name}] {st}")
        guard(f"evaluate {name}")
        evaluate.remote(name, f"train:{name}", tasks, n_eps, seed, False, n_action_steps)

    out = summarize.remote()
    print(out)
    return out


# ---------------- command line ----------------
@app.local_entrypoint()
def main(stage: str = "pipeline", name: str = "", steps: int = 1000, batch: int = 8, lora_r: int = 64, seed: int = 42,
         save_freq: int = 250, tasks: str = "0,1", n_eps: int = 5, policy: str = "", n_action_steps: int = 10,
         rename: bool = False, budget: float = BUDGET, steps_max: int = 3000, minutes_per_run: int = 60,
         ranks: str = "64,16", all_tasks: bool = False, tag: str = ""):
    if stage == "pipeline":
        # spawn (not remote): the call lives on Modal and survives the client being closed or killed
        call = pipeline.spawn(steps_max, minutes_per_run, batch, ranks, tasks, n_eps, seed, budget, not all_tasks,
                              n_action_steps, save_freq, tag)
        print(f"pipeline spawned: {call.object_id} (runs on Modal; safe to close this terminal)")
    elif stage == "probe":
        print(probe.remote(os.environ.get("VLA_GL", "")))
    elif stage == "smoke":
        eps = ",".join(str(e) for e in spatial_episodes.remote()["episodes"])
        print(train.remote(f"smoke{tag}", 20, batch, 64, seed, 10, eps))
        print(evaluate.remote(f"smoke{tag}", f"train:smoke{tag}", "0", 1, seed, False, n_action_steps))
    elif stage == "baseline":
        print(evaluate.remote("baseline_published", "lerobot/smolvla_libero", tasks, n_eps, seed, True, 0))
    elif stage == "train":
        if not name:
            raise SystemExit("give --name, e.g. --name lora_r64")
        eps = "" if all_tasks else ",".join(str(e) for e in spatial_episodes.remote()["episodes"])
        print(train.remote(name, steps, batch, lora_r, seed, save_freq, eps))
    elif stage == "eval":
        if not (name or policy):
            raise SystemExit("give --name <run> (or --policy <hub id> --name <label>)")
        print(evaluate.remote(name, policy or f"train:{name}", tasks, n_eps, seed, rename, n_action_steps))
    elif stage == "summary":
        print(summarize.remote())
    elif stage == "reset":
        print(reset.remote(name))
    else:
        raise SystemExit("stage must be one of: pipeline, probe, smoke, baseline, train, eval, summary, reset")
