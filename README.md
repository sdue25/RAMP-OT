# RAMP-OT: Risk-Aware Migration Prioritization for OT

Simulation code for the paper **"Prioritizing Post-Quantum Migration in Operational Technology Environments"** (ITU ISE333 term project, Fall 2026, Zeynep Sude Genç).

RAMP-OT scores each asset in an operational technology (OT) plant for **risk** (how much it loses if public-key cryptography is broken) and for **migration effort**, ranks assets by risk removed per unit of effort, and schedules post-quantum migrations year by year under a yearly budget and maintenance windows. This repository contains the simulator that produces every number, table and figure in the paper.

> **Important:** all data are **synthetic**. The plants, factor ranges, weights, the 15-year lifetime constant and the 11% budget are our own assumptions, not measurements from real plants. The results show how the method behaves in this model, not how it would perform in a real plant.

## The model in short

Each asset has seven factors in [0, 1]:

| Symbol | Meaning | Group |
|---|---|---|
| V | reliance on quantum-vulnerable public-key cryptography | risk |
| L | required confidentiality lifetime of its data | risk |
| C | operational criticality | risk |
| A | remaining service life, `min(1, years_left / 15)` | risk |
| H | hardware constraint | effort |
| F | update difficulty (F > 0.8 means a hardware swap is needed) | effort |
| D | vendor dependency | effort |

```
R = V * (wL*L + wC*C + wA*A)          w = (0.40, 0.35, 0.25)
K = 1 + 9 * (uH*H + uF*F + uD*D)      u = (0.30, 0.40, 0.30)
P = R / K                              priority (higher = migrate earlier)
```

Each year, assets are taken in descending `P`. An asset is migrated if it is eligible (maintenance window every 1, 2 or 3 years, or its replacement year if it needs a hardware swap) and its effort `K` fits in the remaining yearly budget (11% of the plant's total effort). An asset that does not fit is skipped and the next one is tried.

## Repository contents

| File | Purpose |
|---|---|
| `ramp_ot_sim.py` | The model and the main experiments: plant generator, scoring, the five strategies, metrics, exact integer-programming optimum, weight-sensitivity study, figures and tables. |
| `robust_check.py` | Robustness runs: lifetime constant 10 / 25 years and yearly budget 8% / 15% (Table III in the paper). |
| `qars_compare.py` | Comparison with a QARS-style ranking (Grigaliūnas and Brūzgienė, *Electronics*, 2025), using our own mapping of its inputs onto our factors. |
| `make_fig_qars.py` | Regenerates the residual-risk figure with the QARS-style curve added (Fig. 2 in the paper). It needs `qars_compare.py` in the same folder. |
| `results/` | Output files (CSV / JSON / PNG) written by the scripts. |

## Setup

Python 3.10 or newer. The results were produced with numpy 2.5, scipy 1.18, matplotlib 3.11 and pandas 3.0.

```bash
pip install numpy scipy matplotlib pandas
```

The exact optimum uses `scipy.optimize.milp` (HiGHS), so a reasonably recent SciPy is required.

## Reproducing the results

Run the scripts from the repository root, in this order:

```bash
python ramp_ot_sim.py      # main results, optimum gap, weight sensitivity, figures
python robust_check.py     # robustness runs (lifetime constant, budget)
python qars_compare.py     # QARS-style comparison
python make_fig_qars.py    # residual-risk figure with the QARS-style curve
```

Notes:

- Everything is seeded (plant `s` uses seed `s`, 30 plants), so reruns reproduce the same numbers.
- `ramp_ot_sim.py` solves the integer program for all 30 plants and takes the longest to run.
- `qars_compare.py` runs its experiment when it is imported, so `make_fig_qars.py` (which imports it) runs it again. This is harmless but repeats the work.
- `make_fig_qars.py` writes its figure to `results/fig_residual_risk_qars.png`.
- Do not run Python with `-I` for these scripts, because they import each other from the same folder.

## Main results (30 plants, default settings)

| Strategy | Risk-years (lower is better) | Exposure 2032 | Critical coverage 2031 |
|---|---|---|---|
| RAMP-OT | 0.233 | 0.192 | 0.909 |
| Risk-only | 0.238 | 0.191 | 0.909 |
| Cheapest-first | 0.240 | 0.213 | 0.873 |
| Criticality-first | 0.253 | 0.201 | 0.919 |
| Random (100 runs) | 0.323 | 0.341 | 0.700 |
| QARS-style (reference) | 0.237 | 0.193 | 0.917 |

- **Risk-years** is the average residual risk over 2027 to 2038. **Exposure** is the residual risk in the year before a quantum computer arrives. **Critical coverage** is the share of critical vulnerable assets migrated by 2031.
- RAMP-OT is on average **1.1%** above the exact optimal schedule (worst plant 2.0%); risk-only is 3.3% above.
- RAMP-OT's lead over the best simple strategy is small (about 2 to 3%, and 1.5 to 2.3% in the robustness runs). It was best of the five strategies on risk-years in all 30 plants, but no strategy is best on every metric.
- Over 500 random weight sets, the ranking of assets stays fairly stable (mean Kendall tau 0.89).

## Limitations

- Synthetic plants and assumed parameters; no real plant data.
- No downtime or outage model in the main experiments.
- The choice of post-quantum algorithm is folded into one effort number.
- The QARS-style comparison relies on our own mapping of its inputs and is judged with our own risk definition, which favors methods built on the same factors.

## Citation

If you use this code, please cite the paper:

> Z. S. Genç, "Prioritizing Post-Quantum Migration in Operational Technology Environments," ITU ISE333 term project, Dec. 2026.

Contact: gencz23@itu.edu.tr
