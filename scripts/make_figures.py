"""Rebuild results/summary.md, results/loss_curves.csv and the two figures from the raw files in results/.

    python scripts/make_figures.py          (needs matplotlib)
"""
import csv
import json
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

# run id -> (label, steps x batch, colour). Colours follow a fixed order, one per model.
RUNS = {
    "baseline_published": ("Published\nsmolvla_libero", "full fine-tune, all 40 tasks", "#257de0"),
    "lora_r16": ("LoRA r=16\n3k steps, bs 8", "", "#f47230"),
    "lora_r64": ("LoRA r=64\n3k steps, bs 8", "", "#00b894"),
    "lora_r64_b32": ("LoRA r=64\n10k steps, bs 32", "", "#f2a600"),
}
INK, MUTED = "#191919", "#666666"


def wilson(s, n, z=1.96):
    p = s / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def per_task(run):
    out = {}
    for f in sorted((RES / "eval" / run).glob("task*.json")):
        d = json.load(open(f))
        eps = d["per_task"][0]["metrics"]["per_episode"]
        out[int(f.stem[4:])] = [bool(e["success"]) for e in eps]
    return out


def score(run, tasks):
    pt = per_task(run)
    s = sum(sum(pt[t]) for t in tasks)
    n = sum(len(pt[t]) for t in tasks)
    return s, n


def loss_series(run):
    """Rebuild (step, loss) from a LeRobot log. LeRobot abbreviates steps in its log lines ('1K'), so steps are
    reconstructed: it logs every 5 steps; each (re)start prints a progress bar '0/N' where N = steps still to do,
    so a segment starts at (total - N). Steps repeated after a restart are overwritten by the later segment."""
    text = (RES / "logs" / f"train_{run}.log").read_text(errors="ignore").replace("\r", "\n")
    seg_start, total, i, steps = 0, None, 0, {}
    for line in text.split("\n"):
        m = re.search(r"Training:\s+0%\|[^|]*\|\s*0/(\d+)", line)
        if m:
            n = int(m.group(1))
            total = total or n
            seg_start, i = total - n, 0
        m = re.search(r"\bstep:\S+ .*?\bloss:([0-9.]+)", line)
        if m:
            i += 1
            steps[seg_start + 5 * i] = float(m.group(1))
    return sorted(steps.items())


def main():
    # ---- loss curves ----
    rows, curves = [], {}
    for run in ("lora_r16", "lora_r64", "lora_r64_b32"):
        curves[run] = loss_series(run)
        rows += [(run, s, l) for s, l in curves[run]]
    with open(RES / "loss_curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "step", "loss"])
        w.writerows(rows)

    def smooth(v, k=15):
        return [sum(v[max(0, i - k + 1): i + 1]) / len(v[max(0, i - k + 1): i + 1]) for i in range(len(v))]

    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=150)
    for run, pts in curves.items():
        xs, ys = zip(*pts)
        ax.plot(xs, smooth(list(ys)), color=RUNS[run][2], lw=2, label=RUNS[run][0].replace("\n", ", "))
    ax.set_xlabel("training step", color=MUTED)
    ax.set_ylabel("training loss (smoothed)", color=MUTED)
    ax.set_title("Training loss: it was still falling when the 3k-step runs stopped", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)
    fig.tight_layout()
    fig.savefig(RES / "figures" / "loss_curves.png")
    plt.close(fig)

    # ---- success bars ----
    panels = [
        ("Tasks 0-1 (10 episodes each)", [0, 1], ["baseline_published", "lora_r16", "lora_r64", "lora_r64_b32"]),
        ("Tasks 0-4 (25 episodes each)", [0, 1, 2, 3, 4], ["baseline_published", "lora_r64_b32"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150, gridspec_kw={"width_ratios": [2, 1.15]})
    table = []
    for ax, (title, tasks, runs) in zip(axes, panels):
        for i, run in enumerate(runs):
            s, n = score(run, tasks)
            lo, hi = wilson(s, n)
            pc = 100 * s / n
            ax.bar(i, pc, width=0.62, color=RUNS[run][2])
            ax.errorbar(i, pc, yerr=[[pc - lo], [hi - pc]], color=INK, capsize=4, lw=1.3)
            ax.text(i, hi + 2, f"{s}/{n}", ha="center", va="bottom", fontsize=10, color=INK)
            table.append((title, run, s, n, pc, lo, hi))
        ax.set_xticks(range(len(runs)))
        ax.set_xticklabels([RUNS[r][0] for r in runs], fontsize=8, color=INK)
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.tick_params(colors=MUTED)
    axes[0].set_ylabel("success rate, % (bars: 95% Wilson interval)", color=MUTED, fontsize=9)
    fig.suptitle("LIBERO-Spatial success rate", x=0.01, ha="left", color=INK, fontsize=13)
    fig.tight_layout()
    fig.savefig(RES / "figures" / "success_rates.png")
    plt.close(fig)

    # ---- summary table ----
    lines = ["| Evaluation | Model | Success | Rate | 95% Wilson interval |", "|---|---|---|---|---|"]
    for title, run, s, n, pc, lo, hi in table:
        lines.append(f"| {title} | {RUNS[run][0].replace(chr(10), ', ')} | {s}/{n} | {pc:.0f}% | {lo:.0f}-{hi:.0f}% |")
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    for run, pts in curves.items():
        print(run, "logged points:", len(pts), "last step:", pts[-1][0], "final loss (mean of last 20):",
              round(sum(l for _, l in pts[-20:]) / 20, 3))


if __name__ == "__main__":
    main()
