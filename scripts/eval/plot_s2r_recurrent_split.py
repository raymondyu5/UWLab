"""Sim2real-shift eval: attempt-1 (dashed) and attempt-3 (solid) success vs severity, one panel for the distilled
students and one for the PPO fine-tunes; flat ckpt 700 (no memory) in both, attempt 3 only."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
FLAT=("model_000700","flat 700 (no memory)","#9a9a9a")
GROUPS=[("Distill",[FLAT,("RecurrentCubeSafety_dyn700_distill_s1_h200_623884__model_000300","noisy distill 300","#124690"),
                     ("RecurrentCubeSafety_dyn700nonoise_distill_s1_h200_630577__model_000300","no-noise distill 300","#B84A0A")]),
        ("PPO",[FLAT,("RecurrentCubeSafety_dyn700d300_ppo_s1_h200_627833__model_000300","noisy PPO 300","#124690"),
                 ("RecurrentCubeSafety_dyn700nonoise_ppo_s1_h200_630582__model_000300","no-noise PPO 300","#B84A0A")])]
C=[("s2r_a","nominal","nominal"),("s2r_a","pcview+pcdrop_0.5+pcoutlier_0.005+pcoffset_0.01+pclag_1+delay_1","mild"),
   ("s2r_a","pcview+pcdrop_0.5+pcoutlier_0.01+pcoffset_0.03+pclag_2+delay_1+armgain_0.7+mass_2.5","hard"),
   ("s2r_b","pcview+pcdrop_0.375+pcoutlier_0.0125+pcoffset_0.0375+pclag_3+delay_1+armgain_0.625+mass_2.875","hard ×1.25"),
   ("s2r_b","pcview+pcdrop_0.25+pcoutlier_0.015+pcoffset_0.045+pclag_3+delay_2+armgain_0.55+mass_3.25","hard ×1.5")]
def succ(t, a):
    return np.array([np.load(f"logs/eval/recurrent_safety/{d}/traces__{t}__{c}_att{a}.npz")["succ"].any(0).mean() for d, c, _ in C])
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True); x = np.arange(len(C))
for ax, (title, pols) in zip(axes, GROUPS):
    for t, l, col in pols:
        s1, s3 = succ(t, 1), succ(t, 3)
        if t != FLAT[0]:
            ax.plot(x, s1, "--", color=col, lw=1.6, alpha=.9)
        ax.plot(x, s3, "-o", color=col, lw=2.2, ms=5, label=l)
        ax.annotate(f"{s3[-1]:.2f}", (x[-1], s3[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color="#333")
    ax.set_title(title); ax.set_xticks(x); ax.set_xticklabels([c for *_, c in C])
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=.25); ax.legend(frameon=False, fontsize=9)
axes[0].set_ylabel("success rate")
fig.suptitle("Sim2real shifts: success on attempt 1 (dashed) and attempt 3 (solid), 600 meta-episodes per point", fontsize=11)
fig.tight_layout(); fig.savefig("logs/eval/recurrent_safety/s2r_recurrent_split.png", dpi=130)
