"""Sim2real-shift eval: success@k (solved in at least one of the first k attempts, k = 1..3) per shift condition."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P=[("model_000700","flat 700 (no memory)","#9a9a9a","-"),
   ("RecurrentCubeSafety_dyn700_distill_s1_h200_623884__model_000300","noisy distill 300","#7FA3D6","--"),
   ("RecurrentCubeSafety_dyn700d300_ppo_s1_h200_627833__model_000300","noisy PPO 300","#124690","-"),
   ("RecurrentCubeSafety_dyn700nonoise_distill_s1_h200_630577__model_000300","no-noise distill 300","#E8A27A","--"),
   ("RecurrentCubeSafety_dyn700nonoise_ppo_s1_h200_630582__model_000300","no-noise PPO 300","#B84A0A","-")]
C=[("s2r_a","nominal","nominal"),("s2r_a","pcview+pcdrop_0.5+pcoutlier_0.005+pcoffset_0.01+pclag_1+delay_1","mild"),
   ("s2r_a","pcview+pcdrop_0.5+pcoutlier_0.01+pcoffset_0.03+pclag_2+delay_1+armgain_0.7+mass_2.5","hard"),
   ("s2r_b","pcview+pcdrop_0.375+pcoutlier_0.0125+pcoffset_0.0375+pclag_3+delay_1+armgain_0.625+mass_2.875","hard ×1.25")]
K=np.arange(1,4)
fig,axes=plt.subplots(1,len(C),figsize=(4*len(C),4.4))
for ax,(d,c,cl) in zip(axes,C):
    for t,l,col,ls in P:
        ok=[np.load(f"logs/eval/recurrent_safety/{d}/traces__{t}__{c}_att{a}.npz")["succ"].any(0) for a in K]
        sk=[np.logical_or.reduce(ok[:k]).mean() for k in K]
        ax.plot(K,sk,ls,marker="o",color=col,lw=2,ms=5,label=l)
    lo=min(l.get_ydata().min() for l in ax.get_lines()); hi=max(l.get_ydata().max() for l in ax.get_lines())
    pad=max(0.02,(hi-lo)*0.1); ax.set_ylim(lo-pad,min(1.0,hi+pad))
    ax.set_title(cl); ax.set_xticks(K); ax.set_xlabel("k (attempts)")
    ax.spines[["top","right"]].set_visible(False); ax.grid(axis="y",alpha=.25)
axes[0].set_ylabel("success@k (solved within k attempts)")
fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=5,frameon=False,fontsize=9)
fig.suptitle("Sim2real shifts: success within k attempts, 600 meta-episodes per point",fontsize=11)
fig.tight_layout(rect=(0,0.07,1,1)); fig.savefig("logs/eval/recurrent_safety/s2r_success_at_k.png",dpi=130)
