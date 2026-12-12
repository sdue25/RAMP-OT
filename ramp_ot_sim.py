"""
RAMP-OT: Risk-Aware Migration Prioritization for OT -- simulation.

Everything here is synthetic. The factor ranges, weights, and budget are
ASSUMPTIONS (see comments), not measured data. Run:  python ramp_ot_sim.py
Outputs (in ./results): tables (csv/json) and figures (png).
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau

# ----------------------------------------------------------------------------
# Global settings
# ----------------------------------------------------------------------------
START, END = 2027, 2038              # simulated years (inclusive)
YEARS = list(range(START, END + 1))
HORIZON = 15.0                       # years used to normalise remaining life
BUDGET_FRAC = 0.11                   # yearly budget = 11% of total effort (~9 years to finish)
Q_DAYS = [2032, 2035, 2038]          # scenarios for "Q-day"
N_PLANTS = 30                        # independent synthetic plants
N_RANDOM = 100                       # random-order runs for the baseline
N_DRAWS = 500                        # sensitivity: random weight sets
OUT = "results"

W_DEFAULT = np.array([0.40, 0.35, 0.25])   # risk weights   (L, C, A)  -- assumption
U_DEFAULT = np.array([0.30, 0.40, 0.30])   # cost weights   (H, F, D)  -- assumption

PROFILES = {                                # named risk-weight profiles (L, C, A)
    "default": np.array([0.40, 0.35, 0.25]),
    "equal": np.array([1 / 3, 1 / 3, 1 / 3]),
    "confidentiality-driven": np.array([0.60, 0.20, 0.20]),
    "safety-driven": np.array([0.20, 0.60, 0.20]),
    "lifetime-driven": np.array([0.20, 0.20, 0.60]),
}

POLICIES = ["RAMP-OT", "Risk-only", "Cheapest-first", "Criticality-first", "Random"]

# Asset types: count and uniform ranges for each factor in [0, 1]; life in years.
# V = quantum-vulnerable public-key use, L = confidentiality lifetime,
# C = operational criticality, H = hardware constraint, F = hard to update,
# D = vendor dependency. All ranges are assumptions chosen for plausibility.
TYPES = {
    "sensor":    dict(n=70, V=(0.3, 0.7), L=(0.1, 0.4), C=(0.1, 0.4), life=(8, 25), H=(0.7, 1.0), F=(0.5, 1.0), D=(0.5, 1.0)),
    "plc":       dict(n=50, V=(0.5, 0.9), L=(0.3, 0.7), C=(0.5, 0.9), life=(6, 25), H=(0.5, 0.9), F=(0.4, 0.9), D=(0.4, 0.9)),
    "gateway":   dict(n=20, V=(0.8, 1.0), L=(0.5, 0.9), C=(0.6, 0.9), life=(4, 15), H=(0.1, 0.4), F=(0.1, 0.4), D=(0.2, 0.6)),
    "scada_hmi": dict(n=20, V=(0.8, 1.0), L=(0.4, 0.8), C=(0.6, 0.9), life=(3, 12), H=(0.05, 0.3), F=(0.05, 0.3), D=(0.2, 0.6)),
    "opcua_srv": dict(n=30, V=(0.8, 1.0), L=(0.4, 0.8), C=(0.4, 0.8), life=(4, 15), H=(0.2, 0.6), F=(0.2, 0.6), D=(0.3, 0.7)),
    "pki_ca":    dict(n=5,  V=(1.0, 1.0), L=(0.8, 1.0), C=(0.9, 1.0), life=(10, 20), H=(0.0, 0.2), F=(0.0, 0.2), D=(0.1, 0.4)),
    "fw_sign":   dict(n=5,  V=(1.0, 1.0), L=(0.8, 1.0), C=(0.9, 1.0), life=(10, 20), H=(0.0, 0.2), F=(0.0, 0.3), D=(0.1, 0.5)),
}


# ----------------------------------------------------------------------------
# Plant generation and scoring
# ----------------------------------------------------------------------------
def generate_plant(seed):
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ["V", "L", "C", "life", "H", "F", "D"]}
    types = []
    for name, spec in TYPES.items():
        for _ in range(spec["n"]):
            types.append(name)
            for k in cols:
                lo, hi = spec[k]
                cols[k].append(rng.uniform(lo, hi))
    P = {k: np.array(v) for k, v in cols.items()}
    P["type"] = np.array(types)
    n = len(types)
    P["A"] = np.minimum(1.0, P["life"] / HORIZON)
    P["win_k"] = rng.choice([1, 2, 3], size=n, p=[0.4, 0.4, 0.2])
    P["win_off"] = np.array([rng.integers(0, k) for k in P["win_k"]])
    P["swap"] = P["F"] > 0.8                       # needs hardware swap
    P["refresh_year"] = START + np.floor(P["life"]).astype(int)
    # eligibility[i, j]: asset i may be migrated in YEARS[j]
    elig = np.zeros((n, len(YEARS)), dtype=bool)
    for j, yr in enumerate(YEARS):
        window_ok = ((yr - START) % P["win_k"]) == P["win_off"]
        swap_ok = yr >= P["refresh_year"]
        elig[:, j] = np.where(P["swap"], swap_ok, window_ok)
    P["elig"] = elig
    return P


def risk(P, w):
    return P["V"] * (w[0] * P["L"] + w[1] * P["C"] + w[2] * P["A"])


def cost(P, u):
    return 1.0 + 9.0 * (u[0] * P["H"] + u[1] * P["F"] + u[2] * P["D"])


def yearly_budget(P):
    return BUDGET_FRAC * cost(P, U_DEFAULT).sum()


# ----------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------
def simulate(P, K, order_score, budget):
    """Greedy: each year, walk assets in priority order, migrate while budget lasts."""
    n = len(K)
    mig = np.full(n, np.inf)
    order = np.argsort(-order_score, kind="stable")
    for j, yr in enumerate(YEARS):
        left = budget
        for i in order:
            if mig[i] < np.inf or not P["elig"][i, j]:
                continue
            if K[i] <= left:
                mig[i] = yr
                left -= K[i]
    return mig


def priority_scores(P, name, w, u, rng):
    R, K = risk(P, w), cost(P, u)
    if name == "RAMP-OT":
        return R / K
    if name == "Risk-only":
        return R
    if name == "Cheapest-first":
        return -K
    if name == "Criticality-first":
        return P["C"]
    if name == "Random":
        return rng.random(len(R))
    raise ValueError(name)


def residual_curve(mig, R_true):
    """Fraction of initial risk still unmigrated at end of each year (index 0 = start, 2026)."""
    total = R_true.sum()
    curve = [1.0]
    for yr in YEARS:
        curve.append(R_true[mig > yr].sum() / total)
    return np.array(curve)


def metrics(P, mig, R_true):
    curve = residual_curve(mig, R_true)
    out = {"risk_years": curve[1:].mean()}           # normalised area, in [0, 1]
    for q in Q_DAYS:
        out[f"exposure_{q}"] = curve[q - 1 - START + 1]   # residual at end of year q-1
    focus = (P["C"] > 0.8) & (P["V"] > 0.5)
    out["crit_cov_2031"] = float((mig[focus] <= 2031).mean())
    out["curve"] = curve
    return out


def run_policy(P, name, w, u, rng, budget, n_random=N_RANDOM):
    """Return metrics evaluated with risk weights w (matched evaluation)."""
    K, R = cost(P, u), risk(P, w)
    if name != "Random":
        return metrics(P, simulate(P, K, priority_scores(P, name, w, u, rng), budget), R)
    runs = [metrics(P, simulate(P, K, rng.random(len(K)), budget), R) for _ in range(n_random)]
    agg = {k: float(np.mean([r[k] for r in runs])) for k in runs[0] if k != "curve"}
    agg["curve"] = np.mean([r["curve"] for r in runs], axis=0)
    return agg


# ----------------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------------
def main_experiment(plants):
    keys = ["risk_years"] + [f"exposure_{q}" for q in Q_DAYS] + ["crit_cov_2031"]
    res = {p: {k: [] for k in keys + ["curve"]} for p in POLICIES}
    for s, P in enumerate(plants):
        rng = np.random.default_rng(1000 + s)
        b = yearly_budget(P)
        for p in POLICIES:
            m = run_policy(P, p, W_DEFAULT, U_DEFAULT, rng, b)
            for k in keys + ["curve"]:
                res[p][k].append(m[k])
    return res


def profile_experiment(plants):
    rows = []
    for pname, w in PROFILES.items():
        for p in POLICIES:
            vals = []
            for s, P in enumerate(plants):
                rng = np.random.default_rng(2000 + s)
                vals.append(run_policy(P, p, w, U_DEFAULT, rng, yearly_budget(P), n_random=20)["risk_years"])
            rows.append([pname, p, float(np.mean(vals)), float(np.std(vals))])
    return rows


def sensitivity_experiment(plants):
    rng = np.random.default_rng(7)
    baselines = [p for p in POLICIES if p != "RAMP-OT"]

    # (a) ranking stability: default priority ranking vs ranking under drawn (w, u)
    taus, overlaps = [], []
    # (b) matched: decision maker uses drawn (w, u) and is judged with the same w
    wins_matched = {b: 0 for b in baselines}
    # (c) mismatched: decision maker uses DEFAULT weights, true risk weights are drawn
    wins_mis = {b: 0 for b in baselines}
    ry_mis = {p: [] for p in POLICIES}
    ry_matched = {p: [] for p in POLICIES}

    # cache default-weight schedules per plant for the mismatched test
    cache = {}
    for s, P in enumerate(plants):
        r = np.random.default_rng(3000 + s)
        K0 = cost(P, U_DEFAULT)
        b = yearly_budget(P)
        sched = {}
        for p in POLICIES:
            if p == "Random":
                sched[p] = [simulate(P, K0, r.random(len(K0)), b) for _ in range(10)]
            else:
                sched[p] = [simulate(P, K0, priority_scores(P, p, W_DEFAULT, U_DEFAULT, r), b)]
        cache[s] = sched

    for d in range(N_DRAWS):
        s = d % len(plants)
        P = plants[s]
        w, u = rng.dirichlet([1, 1, 1]), rng.dirichlet([1, 1, 1])
        b = yearly_budget(P)
        # (a)
        s0 = risk(P, W_DEFAULT) / cost(P, U_DEFAULT)
        s1 = risk(P, w) / cost(P, u)
        taus.append(kendalltau(s0, s1)[0])
        overlaps.append(len(set(np.argsort(-s0)[:20]) & set(np.argsort(-s1)[:20])) / 20)
        # (b) matched
        R = risk(P, w)
        mm = {p: run_policy(P, p, w, u, rng, b, n_random=5)["risk_years"] for p in POLICIES}
        for p in POLICIES:
            ry_matched[p].append(mm[p])
        for bl in baselines:
            wins_matched[bl] += mm["RAMP-OT"] < mm[bl]
        # (c) mismatched
        mr = {p: float(np.mean([metrics(P, m, R)["risk_years"] for m in cache[s][p]])) for p in POLICIES}
        for p in POLICIES:
            ry_mis[p].append(mr[p])
        for bl in baselines:
            wins_mis[bl] += mr["RAMP-OT"] < mr[bl]

    return {
        "tau_mean": float(np.mean(taus)), "tau_min": float(np.min(taus)),
        "top20_overlap_mean": float(np.mean(overlaps)),
        "win_rate_matched": {b: wins_matched[b] / N_DRAWS for b in baselines},
        "win_rate_mismatched": {b: wins_mis[b] / N_DRAWS for b in baselines},
        "taus": taus, "overlaps": overlaps,
        "risk_years_mismatched": ry_mis, "risk_years_matched": ry_matched,
    }


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------
COLORS = {"RAMP-OT": "#1f4e9c", "Risk-only": "#d98e04", "Cheapest-first": "#2a8f5a",
          "Criticality-first": "#9a3a8c", "Random": "#777777"}
STYLES = {"RAMP-OT": "-", "Risk-only": "--", "Cheapest-first": "-.",
          "Criticality-first": ":", "Random": (0, (1, 1))}


def make_outputs(plants, main, prof, sens):
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6})

    # Table: main results (mean +- std over plants)
    keys = ["risk_years"] + [f"exposure_{q}" for q in Q_DAYS] + ["crit_cov_2031"]
    with open(f"{OUT}/results_main.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["policy"] + [f"{k}_{t}" for k in keys for t in ("mean", "std")])
        for p in POLICIES:
            row = [p]
            for k in keys:
                row += [round(float(np.mean(main[p][k])), 4), round(float(np.std(main[p][k])), 4)]
            wr.writerow(row)
    # paired win rate across plants
    paired = {b: float(np.mean(np.array(main["RAMP-OT"]["risk_years"]) < np.array(main[b]["risk_years"])))
              for b in POLICIES if b != "RAMP-OT"}

    with open(f"{OUT}/results_profiles.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["profile", "policy", "risk_years_mean", "risk_years_std"])
        for r in prof:
            wr.writerow([r[0], r[1], round(r[2], 4), round(r[3], 4)])

    summary = {k: v for k, v in sens.items() if k not in ("taus", "overlaps", "risk_years_mismatched", "risk_years_matched")}
    summary["paired_win_rate_across_plants_default"] = paired
    with open(f"{OUT}/results_sensitivity.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Fig 1: residual risk over time
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    xs = [START - 1] + YEARS
    for p in POLICIES:
        ax.plot(xs, np.mean(main[p]["curve"], axis=0), linestyle=STYLES[p], color=COLORS[p], lw=1.2, label=p)
    ax.axvline(2035, color="k", lw=0.5, alpha=0.4)
    ax.set_xlabel("Year (end)")
    ax.set_ylabel("Residual risk (fraction of initial)")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_residual_risk.png", dpi=300)
    plt.close(fig)

    # Fig 2: ranking stability
    fig, axs = plt.subplots(1, 2, figsize=(3.4, 2.0))
    axs[0].hist(sens["taus"], bins=20, color="#1f4e9c")
    axs[0].set_xlabel("Kendall tau vs default")
    axs[0].set_ylabel("Weight sets")
    axs[1].hist(sens["overlaps"], bins=10, color="#2a8f5a")
    axs[1].set_xlabel("Top-20 overlap")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_sensitivity_rank.png", dpi=300)
    plt.close(fig)

    # Fig 3: mismatched risk-years boxplot
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    data = [sens["risk_years_mismatched"][p] for p in POLICIES]
    bp = ax.boxplot(data, tick_labels=["RAMP", "Risk", "Cheap", "Crit", "Rand"], showfliers=False, patch_artist=True)
    for patch, p in zip(bp["boxes"], POLICIES):
        patch.set_facecolor(COLORS[p])
        patch.set_alpha(0.6)
    ax.set_ylabel("Normalised risk-years")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_sensitivity_riskyears.png", dpi=300)
    plt.close(fig)

    return paired


def print_report(main, prof, sens, paired):
    print("\n=== MAIN RESULTS (mean over %d plants; lower risk is better) ===" % N_PLANTS)
    hdr = ["policy", "risk-years", "exp@2032", "exp@2035", "exp@2038", "critcov@2031"]
    print(" | ".join(hdr))
    for p in POLICIES:
        v = [np.mean(main[p][k]) for k in ["risk_years", "exposure_2032", "exposure_2035", "exposure_2038", "crit_cov_2031"]]
        print(f"{p} | " + " | ".join(f"{x:.3f}" for x in v))
    print("\nPaired win rate of RAMP-OT over baselines (default weights, per plant):", paired)
    print("\n=== PROFILES (risk-years mean) ===")
    for pname in PROFILES:
        row = {r[1]: r[2] for r in prof if r[0] == pname}
        print(pname, {k: round(v, 3) for k, v in row.items()})
    print("\n=== SENSITIVITY (%d weight sets) ===" % N_DRAWS)
    print("Kendall tau mean/min:", round(sens["tau_mean"], 3), round(sens["tau_min"], 3))
    print("Top-20 overlap mean:", round(sens["top20_overlap_mean"], 3))
    print("Win rate matched   :", sens["win_rate_matched"])
    print("Win rate mismatched:", sens["win_rate_mismatched"])


# ----------------------------------------------------------------------------
# Near-optimal reference (integer linear program)
# ----------------------------------------------------------------------------
def optimal_schedule(P, K, R, budget, time_limit=60, gap=0.001):
    """Minimise risk-years exactly (up to MIP gap) under the same budget/eligibility.
    x[i, j] = 1 if asset i is migrated in YEARS[j]. Each asset at most once."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix
    n, T = len(K), len(YEARS)
    # risk-years = sum_i R_i * (index of migration year, or T if never)
    # => maximise sum_i,j R_i * (T - j) * x_ij
    c = np.zeros(n * T)
    ub = np.zeros(n * T)
    for i in range(n):
        for j in range(T):
            c[i * T + j] = -R[i] * (T - j)
            ub[i * T + j] = 1.0 if P["elig"][i, j] else 0.0
    A_once = lil_matrix((n, n * T))
    for i in range(n):
        for j in range(T):
            A_once[i, i * T + j] = 1
    A_bud = lil_matrix((T, n * T))
    for j in range(T):
        for i in range(n):
            A_bud[j, i * T + j] = K[i]
    cons = [LinearConstraint(A_once.tocsr(), -np.inf, 1.0),
            LinearConstraint(A_bud.tocsr(), -np.inf, budget)]
    res = milp(c, constraints=cons, integrality=np.ones(n * T),
               bounds=Bounds(np.zeros(n * T), ub),
               options={"time_limit": time_limit, "mip_rel_gap": gap})
    mig = np.full(n, np.inf)
    if res.x is not None:
        x = res.x.reshape(n, T)
        for i in range(n):
            j = int(np.argmax(x[i]))
            if x[i, j] > 0.5:
                mig[i] = YEARS[j]
    return mig, res.status


def optimal_experiment(plants, n_plants=10):
    rows = []
    for s in range(min(n_plants, len(plants))):
        P = plants[s]
        K, R, b = cost(P, U_DEFAULT), risk(P, W_DEFAULT), yearly_budget(P)
        rng = np.random.default_rng(1000 + s)
        ramp = metrics(P, simulate(P, K, priority_scores(P, "RAMP-OT", W_DEFAULT, U_DEFAULT, rng), b), R)["risk_years"]
        risk_only = metrics(P, simulate(P, K, priority_scores(P, "Risk-only", W_DEFAULT, U_DEFAULT, rng), b), R)["risk_years"]
        mig, status = optimal_schedule(P, K, R, b)
        opt = metrics(P, mig, R)["risk_years"]
        rows.append([s, ramp, risk_only, opt, status])
        print(f"plant {s}: RAMP-OT {ramp:.4f} | risk-only {risk_only:.4f} | ILP {opt:.4f} | status {status}")
    return rows


def save_optimal(rows):
    with open(f"{OUT}/results_optimal.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["plant", "ramp_ot", "risk_only", "ilp_optimal", "ilp_status"])
        wr.writerows([[r[0], round(r[1], 5), round(r[2], 5), round(r[3], 5), r[4]] for r in rows])
    ramp = np.array([r[1] for r in rows]); ro = np.array([r[2] for r in rows]); opt = np.array([r[3] for r in rows])
    gap_ramp = (ramp - opt) / opt * 100
    gap_ro = (ro - opt) / opt * 100
    summary = {"n_plants": len(rows),
               "mean_gap_ramp_vs_optimal_pct": float(gap_ramp.mean()),
               "max_gap_ramp_vs_optimal_pct": float(gap_ramp.max()),
               "mean_gap_riskonly_vs_optimal_pct": float(gap_ro.mean()),
               "all_status_optimal": bool(all(r[4] == 0 for r in rows))}
    with open(f"{OUT}/results_optimal.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== NEAR-OPTIMAL REFERENCE (ILP) ===")
    print(summary)


if __name__ == "__main__":
    plants = [generate_plant(s) for s in range(N_PLANTS)]
    print("assets per plant:", len(plants[0]["V"]))
    main = main_experiment(plants)
    prof = profile_experiment(plants)
    sens = sensitivity_experiment(plants)
    paired = make_outputs(plants, main, prof, sens)
    print_report(main, prof, sens, paired)
    save_optimal(optimal_experiment(plants, N_PLANTS))
    print("\nFiles written to ./%s" % OUT)