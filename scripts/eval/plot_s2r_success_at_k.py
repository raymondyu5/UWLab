"""Sim2real-shift eval: success@k (solved in at least one of the first k attempts, k = 1..3). Rows: distill students,
PPO fine-tunes (flat ckpt 700 in both); columns: shift condition."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
FLAT=("model_000700","flat 700 (no memory)","#9a9a9a")
ROWS=[("Distill",[FLAT,("RecurrentCubeSafety_dyn700_distill_s1_h200_623884__model_000300","noisy","#124690"),
                   ("RecurrentCubeSafety_dyn700nonoise_distill_s1_h200_630577__model_000300","no-noise","#B84A0A")]),
      ("PPO",[FLAT,("RecurrentCubeSafety_dyn700d300_ppo_s1_h200_627833__model_000300","noisy","#124690"),
               ("RecurrentCubeSafety_dyn700nonoise_ppo_s1_h200_630582__model_000300","no-noise","#B84A0A")])]
C=[("s2r_a","nominal","nominal"),("s2r_a","pcview+pcdrop_0.5+pcoutlier_0.005+pcoffset_0.01+pclag_1+delay_1","mild"),
   ("s2r_a","pcview+pcdrop_0.5+pcoutlier_0.01+pcoffset_0.03+pclag_2+delay_1+armgain_0.7+mass_2.5","hard"),
   ("s2r_b","pcview+pcdrop_0.375+pcoutlier_0.0125+pcoffset_0.0375+pclag_3+delay_1+armgain_0.625+mass_2.875","hard ×1.25")]
K=np.arange(1,4)
def sk(d,c,t):
    ok=[np.load(f"logs/eval/recurrent_safety/{d}/traces__{t}__{c}_att{a}.npz")["succ"].any(0) for a in K]
    return np.array([np.logical_or.reduce(ok[:k]).mean() for k in K])
fig,axes=plt.subplots(2,len(C),figsize=(4*len(C),7.6),sharex=True)
for j,(d,c,cl) in enumerate(C):
    vals={t:sk(d,c,t) for _,pols in ROWS for t,_,_ in pols}
    lo=min(v.min() for v in vals.values()); hi=max(v.max() for v in vals.values()); pad=max(0.02,(hi-lo)*0.08)
    for i,(rn,pols) in enumerate(ROWS):
        ax=axes[i,j]
        for t,l,col in pols:
            ax.plot(K,vals[t],"-o",color=col,lw=2,ms=5,label=l)
        ax.set_ylim(lo-pad,min(1.005,hi+pad))  # same y range within a column
        ax.set_xticks(K); ax.spines[["top","right"]].set_visible(False); ax.grid(axis="y",alpha=.25)
        if i==0: ax.set_title(cl)
        if i==1: ax.set_xlabel("k (attempts)")
        if j==0: ax.set_ylabel(f"{rn}\nsuccess within k attempts")
        if j==0: ax.legend(frameon=False,fontsize=9,loc="lower right")
fig.suptitle("Sim2real shifts: success within k attempts (top: distill, bottom: PPO), 600 meta-episodes per point",fontsize=11)
fig.tight_layout(); fig.savefig("logs/eval/recurrent_safety/s2r_success_at_k.png",dpi=130)
