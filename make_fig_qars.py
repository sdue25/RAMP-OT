import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ramp_ot_sim as S
from qars_compare import qars_scores
plants=[S.generate_plant(s) for s in range(S.N_PLANTS)]
main=S.main_experiment(plants)
cur=[]; ry=[]
for P in plants:
    K=S.cost(P,S.U_DEFAULT);R=S.risk(P,S.W_DEFAULT)
    m=S.metrics(P,S.simulate(P,K,qars_scores(P,"const"),S.yearly_budget(P)),R)
    cur.append(m["curve"]); ry.append(m["risk_years"])
print("check RAMP", np.mean(main["RAMP-OT"]["risk_years"]), "QARS", np.mean(ry))
plt.rcParams.update({"font.size":7,"axes.linewidth":0.6})
fig,ax=plt.subplots(figsize=(3.4,2.3)); xs=[S.START-1]+S.YEARS
for p in S.POLICIES:
    ax.plot(xs,np.mean(main[p]["curve"],axis=0),linestyle=S.STYLES[p],color=S.COLORS[p],lw=1.2,label=p)
ax.plot(xs,np.mean(cur,axis=0),color="k",lw=0.8,linestyle="dashdot",label="QARS-style (reference)")
ax.axvline(2035,color="k",lw=0.5,alpha=0.4)
ax.set_xlabel("Year (end)");ax.set_ylabel("Residual risk (fraction of initial)")
ax.legend(frameon=False,fontsize=6);fig.tight_layout()
fig.savefig("results/fig_residual_risk_qars.png",dpi=300)
