"""Training curves of the safety-stop runs from their slurm logs (grep'd lines of RFSEvalCallback and [safety_stop]).

Left: training eval success (4096 envs, random_1_trial; success only counts before a stop in the stop runs).
Right: fraction of episode ends that were safety stops per rollout (moving average over --smooth rollouts).

Usage: plot_safety_train.py --run <log.txt>:<label>:<hex> [...] --out <png>
"""

import argparse
import re

import matplotlib.pyplot as plt
import numpy as np

STEPS_PER_ROLLOUT = 4096 * 200


def parse(path):
    ev, stop = [], []
    for line in open(path):
        m = re.search(r"step=(\d+): success=(\d+)/(\d+)", line)
        if m:
            ev.append((int(m[1]) / STEPS_PER_ROLLOUT, int(m[2]) / int(m[3])))
        m = re.search(r"rollout: (\d+) episode ends, (\d+) stops", line)
        if m:
            stop.append(int(m[2]) / max(int(m[1]), 1))
    return np.array(ev), np.array(stop)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--smooth", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for spec in a.run:
        path, label, color = spec.split(":")
        ev, stop = parse(path)
        ax1.plot(ev[:, 0], 100 * ev[:, 1], "-o", color="#" + color.lstrip("#"), lw=2, ms=4, label=label)
        if len(stop):
            k = min(a.smooth, len(stop))
            sm = np.convolve(stop, np.ones(k) / k, mode="valid")
            ax2.plot(np.arange(len(sm)) + k, 100 * sm, color="#" + color.lstrip("#"), lw=2, label=label)
    ax1.set(xlabel="PPO rollouts", ylabel="training eval success (%)", title="Success (4096 envs)")
    ax2.set(xlabel="PPO rollouts", ylabel="% of episodes ended by a safety stop",
            title=f"Safety stops ({a.smooth}-rollout average)")
    ax2.set_ylim(bottom=0)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    ax1.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print(a.out)


if __name__ == "__main__":
    main()
