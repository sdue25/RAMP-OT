import numpy as np, json
import ramp_ot_sim as S

def qars_scores(P, variant, alpha=1.0, Z=8.0, wq=(1/3,1/3,1/3)):
    X = 30.0 * P["L"]                      # confidentiality years (assumed 0-30 y)
    if variant == "const":  Y = 5.0        # same migration time for all assets
    else:                   Y = S.cost(P, S.U_DEFAULT)   # effort 1-10 used as years
    r = (X + Y) / Z
    T = 1/(1+np.exp(-alpha*(r-1)))
    Sx = P["C"]                            # sensitivity <- criticality
    E = P["V"]                             # exposure <- quantum-vulnerable PK use
    return wq[0]*T + wq[1]*Sx + wq[2]*E

plants = [S.generate_plant(s) for s in range(S.N_PLANTS)]
names = ["RAMP-OT","Risk-only","QARS-style (const Y)","QARS-style (Y=effort)","Random"]
keys = ["risk_years","exposure_2032","exposure_2035","crit_cov_2031"]
res = {n:{k:[] for k in keys} for n in names}
for s,P in enumerate(plants):
    rng = np.random.default_rng(1000+s)
    b = S.yearly_budget(P); K = S.cost(P,S.U_DEFAULT); R = S.risk(P,S.W_DEFAULT)
    for n in names:
        if n in ("RAMP-OT","Risk-only","Random"):
            m = S.run_policy(P,n,S.W_DEFAULT,S.U_DEFAULT,rng,b)
        else:
            v = "const" if "const" in n else "effort"
            m = S.metrics(P, S.simulate(P,K,qars_scores(P,v),b), R)
        for k in keys: res[n][k].append(m[k])
out = {n:{k:float(np.mean(v)) for k,v in d.items()} for n,d in res.items()}
for n in names: print(f"{n:24s}", " ".join(f"{k}={out[n][k]:.4f}" for k in keys))
ry = {n:np.array(res[n]["risk_years"]) for n in names}
for n in names[2:4]:
    print(n, "RAMP-OT better in", int((ry["RAMP-OT"]<ry[n]).sum()), "of 30; lead %.2f%%" % (100*(ry[n].mean()-ry["RAMP-OT"].mean())/ry[n].mean()))
# sensitivity to alpha/Z
for a in (0.5,1,3):
  for Z in (5,8,12):
    v=[]
    for s,P in enumerate(plants):
        K=S.cost(P,S.U_DEFAULT);R=S.risk(P,S.W_DEFAULT)
        v.append(S.metrics(P,S.simulate(P,K,qars_scores(P,"const",a,Z),S.yearly_budget(P)),R)["risk_years"])
    print("alpha",a,"Z",Z,"const-Y risk_years %.4f"%np.mean(v))
json.dump(out,open("results/qars_compare.json","w"),indent=1)
