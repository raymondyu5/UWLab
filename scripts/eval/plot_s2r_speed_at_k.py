"""Sim2real-shift eval: execution speed on attempt k = mean steps to first success on attempt k, over the meta-episodes
that succeed on all 3 attempts (same set of envs for every k, so the change across k is paired). Rows: distill
students, PPO fine-tunes (flat ckpt 700 in both); columns: shift condition. Error bars: standard error."""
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
def speed(d,c,t):
    S=[np.load(f"logs/eval/recurrent_safety/{d}/traces__{t}__{c}_att{a}.npz")["succ"] for a in K]
    ok=np.logical_and.reduce([s.any(0) for s in S])
    st=np.stack([s.argmax(0)[ok] for s in S]).astype(float)
    return st.mean(1), st.std(1)/np.sqrt(ok.sum()), ok.sum()
fig,axes=plt.subplots(2,len(C),figsize=(4*len(C),7.6),sharex=True,sharey=True)
for j,(d,c,cl) in enumerate(C):
    for i,(rn,pols) in enumerate(ROWS):
        ax=axes[i,j]
        for t,l,col in pols:
            m,e,n=speed(d,c,t)
            ax.errorbar(K,m,yerr=e,fmt="-o",color=col,lw=2,ms=5,capsize=2,elinewidth=0.8,label=f"{l} (n={n})")
        ax.set_xticks(K); ax.spines[["top","right"]].set_visible(False); ax.grid(axis="y",alpha=.25)
        ax.legend(frameon=False,fontsize=7.5,loc="upper right")
        if i==0: ax.set_title(cl)
        if i==1: ax.set_xlabel("attempt k")
        if j==0: ax.set_ylabel(f"{rn}\nsteps to success on attempt k")
fig.suptitle("Sim2real shifts: execution speed on attempt k (lower = faster), meta-episodes that succeed on all 3 attempts",fontsize=11)
fig.tight_layout(); fig.savefig("logs/eval/recurrent_safety/s2r_speed_at_k.png",dpi=130)
