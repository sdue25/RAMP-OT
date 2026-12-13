import numpy as np, ramp_ot_sim as S
def run(horizon, frac):
    S.HORIZON = horizon; S.BUDGET_FRAC = frac
    res = {p: [] for p in S.POLICIES}
    for seed in range(S.N_PLANTS):
        P = S.generate_plant(seed); b = S.yearly_budget(P)
        for p in S.POLICIES:
            rng = np.random.default_rng(seed)
            res[p].append(S.run_policy(P, p, S.W_DEFAULT, S.U_DEFAULT, rng, b, n_random=20)["risk_years"])
    return {p: float(np.mean(v)) for p, v in res.items()}
for h, f in [(15,0.11),(10,0.11),(25,0.11),(15,0.08),(15,0.15)]:
    r = run(h, f)
    best_simple = min(r["Risk-only"], r["Cheapest-first"], r["Criticality-first"])
    print(f"H={h:>2} B={f:.2f} | " + " ".join(f"{k[:8]}={v:.4f}" for k, v in r.items()) + f" | RAMP best: {r['RAMP-OT']<=best_simple} | gain vs best simple {100*(1-r['RAMP-OT']/best_simple):.1f}%")
