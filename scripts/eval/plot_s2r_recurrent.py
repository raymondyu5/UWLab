"""Sim2real-shift eval of the recurrent safety fine-tunes (logs/eval/recurrent_safety/s2r_{a,b}): success by attempt
and paired attempt-3 minus attempt-1 steps vs shift severity."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P=[("model_000700","flat 700 (no memory)","#9a9a9a"),
   ("RecurrentCubeSafety_dyn700_distill_s1_h200_623884__model_000300","noisy distill 300","#7FA3D6"),
   ("RecurrentCubeSafety_dyn700d300_ppo_s1_h200_627833__model_000300","noisy PPO 300","#124690"),
   ("RecurrentCubeSafety_dyn700nonoise_distill_s1_h200_630577__model_000300","no-noise distill 300","#E8A27A"),
   ("RecurrentCubeSafety_dyn700nonoise_ppo_s1_h200_630582__model_000300","no-noise PPO 300","#B84A0A")]
C=[("s2r_a","nominal","nominal"),("s2r_a","pcview+pcdrop_0.5+pcoutlier_0.005+pcoffset_0.01+pclag_1+delay_1","mild"),
   ("s2r_a","pcview+pcdrop_0.5+pcoutlier_0.01+pcoffset_0.03+pclag_2+delay_1+armgain_0.7+mass_2.5","hard"),
   ("s2r_b","pcview+pcdrop_0.375+pcoutlier_0.0125+pcoffset_0.0375+pclag_3+delay_1+armgain_0.625+mass_2.875","hard ×1.25"),
   ("s2r_b","pcview+pcdrop_0.25+pcoutlier_0.015+pcoffset_0.045+pclag_3+delay_2+armgain_0.55+mass_3.25","hard ×1.5")]
fig,ax=plt.subplots(1,3,figsize=(16,5)); x=np.arange(len(C))
for i,(t,l,col) in enumerate(P):
    s1,s3,an,pm,pe=[],[],[],[],[]
    for d,c,_ in C:
        S=[np.load(f"logs/eval/recurrent_safety/{d}/traces__{t}__{c}_att{a}.npz")["succ"] for a in (1,2,3)]
        ok=[s.any(0) for s in S]; st=[np.where(o,s.argmax(0),np.nan) for s,o in zip(S,ok)]
        m=ok[0]&ok[2]; dd=st[2][m]-st[0][m]
        s1.append(ok[0].mean()); s3.append(ok[2].mean()); an.append((ok[0]|ok[1]|ok[2]).mean())
        pm.append(dd.mean()); pe.append(dd.std()/np.sqrt(len(dd)))
    ax[0].plot(x,s1,"--",color=col,lw=1.5); ax[0].plot(x,s3,"-o",color=col,lw=2,ms=5,label=l)
    ax[1].plot(x,an,"-o",color=col,lw=2,ms=5)
    o=x+(i-2)*0.15
    ax[2].bar(o,pm,0.14,color=col,yerr=pe,capsize=2,error_kw=dict(lw=0.8))
for a in ax: a.set_xticks(x); a.set_xticklabels([c for *_,c in C]); a.spines[["top","right"]].set_visible(False); a.grid(axis="y",alpha=.25)
ax[0].set_title("Success: attempt 1 (dashed), attempt 3 (solid)"); ax[1].set_title("Solved in any of 3 attempts")
ax[2].axhline(0,color="k",lw=.8); ax[2].set_title("Attempt 3 − attempt 1 steps (paired; <0 = faster)")
fig.legend(*ax[0].get_legend_handles_labels(),loc="lower center",ncol=5,frameon=False,fontsize=9)
fig.suptitle("Sim2real shifts (point-cloud corruption + dynamics), clean synthetic noise, 600 meta-episodes per cell",fontsize=11)
fig.tight_layout(rect=(0,0.06,1,1)); fig.savefig("logs/eval/recurrent_safety/s2r_recurrent.png",dpi=130)
