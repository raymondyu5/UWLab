import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B="logs/eval/recurrent_safety/dyn_%s/traces__%s__metacube_att%d.npz"
P=[("model_000700","flat 700 (no memory)","#9a9a9a"),
   ("RecurrentCubeSafety_dyn700_distill_s1_h200_623884__model_000300","noisy distill 300","#7FA3D6"),
   ("RecurrentCubeSafety_dyn700d300_ppo_s1_h200_627833__model_000300","noisy PPO 300","#124690"),
   ("RecurrentCubeSafety_dyn700nonoise_distill_s1_h200_630577__model_000300","no-noise distill 300","#E8A27A"),
   ("RecurrentCubeSafety_dyn700nonoise_ppo_s1_h200_630582__model_000300","no-noise PPO 300","#B84A0A")]
C=[("indist","training ranges\ngain .6–1.3\nmass 1–3, delay p .5"),("soft","held out: soft/heavy\ngain .4–.6\nmass 3–4, delay always"),
   ("stiff","held out: stiff/light\ngain 1.3–1.6\nmass .5–1, no delay")]
fig,ax=plt.subplots(1,3,figsize=(15,5.2)); w=0.16; x=np.arange(len(C))
for i,(tag,lab,col) in enumerate(P):
    s1,s3,ps,pe,st1=[],[],[],[],[]
    for c,_ in C:
        S=[np.load(B%(c,tag,a))["succ"] for a in (1,2,3)]; ok=[s.any(0) for s in S]
        st=[np.where(o,s.argmax(0),np.nan) for s,o in zip(S,ok)]
        m=ok[0]&ok[2]; d=st[2][m]-st[0][m]
        s1.append(ok[0].mean()); s3.append(ok[2].mean()); ps.append(d.mean()); pe.append(d.std()/np.sqrt(len(d))); st1.append(np.nanmean(st[0]))
    o=x+(i-2)*w
    ax[0].bar(o,s1,w*0.9,color=col,label=lab); ax[0].scatter(o,s3,color="k",marker="_",s=120,zorder=3)
    ax[1].bar(o,st1,w*0.9,color=col)
    ax[2].bar(o,ps,w*0.9,color=col,yerr=pe,capsize=2,error_kw=dict(lw=0.8))
for a in ax: a.set_xticks(x); a.set_xticklabels([l for _,l in C],fontsize=8); a.spines[["top","right"]].set_visible(False); a.grid(axis="y",alpha=.25)
ax[0].set_ylim(0.75,1.0); ax[0].set_title("Success, attempt 1 (bar) and attempt 3 (black tick)")
ax[1].set_ylim(25,None); ax[1].set_title("Steps to first success, attempt 1")
ax[2].axhline(0,color="k",lw=.8); ax[2].set_title("Attempt 3 − attempt 1 steps (paired; <0 = faster)")
fig.legend(*ax[0].get_legend_handles_labels(),loc="lower center",ncol=5,fontsize=9,frameon=False)
fig.suptitle("Held-out dynamics eval, clean cube cloud (α = 0), 1200 meta-episodes per policy",fontsize=11)
fig.tight_layout(rect=(0,0.06,1,1)); fig.savefig("logs/eval/recurrent_safety/dyn_heldout.png",dpi=130)
