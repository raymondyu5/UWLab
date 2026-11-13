"""Summarize a SimToolReal SAPG tensorboard run. Usage: python simtoolreal_tb_summary.py <events file>"""
import sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ea = EventAccumulator(sys.argv[1], size_guidance={"scalars": 0}); ea.Reload()
for t in ["rewards/step", "episode_lengths/step", "episode_final/successes", "successes", "episode_cumulative/lifting_rew",
          "episode_cumulative/lift_bonus_rew", "episode_final/all_goals_hit"]:
    if t in ea.Tags()["scalars"]:
        s = ea.Scalars(t); n = len(s)
        print(f"{t:40s} n={n} " + " ".join(f"{s[i].value:.3f}" for i in range(0, n, max(1, n // 8))) + f" | last {s[-1].value:.3f}")
