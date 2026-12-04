# Set-Membership Clock Synchronization in Single-Hop Networks — code and data

Simulation code, packet-level data and archived results for the manuscript

> **Set-Membership Clock Synchronization in Single-Hop Networks**
> Haozhi Ma, He Wang, Wenwu Yu — School of Mathematics, Southeast University, Nanjing, China

The package reproduces every numerical result of the paper: the coverage study of
the low-RTT observation scheme (Table I, Fig. 2), the comparison between the
closed-form ellipsoidal set-membership filter and the R3SRKF baseline (Tables II–III,
Figs. 3–4), and the sensitivity analyses of Section V-C.

No external data, proprietary toolboxes or dedicated hardware are required.

---

## 1. Repository layout

```
.
├── code/
│   ├── verify_tables.py        # recompute Tables I–III from the archived CSVs (seconds)
│   ├── generate_random_new.py  # packet streams: normal / gamma / laplace / mixed, AR(1) skew
│   ├── generate_ntp_data.py    # Algorithm 1: low-RTT window, delta-hat, U_theta, U_gamma
│   ├── main_alg1.py            # Algorithm 1 coverage statistics and Fig. 2
│   ├── run_exp1_cf.py          # Experiment 1: 100 realizations x 4 laws x alpha -> Table I, Fig. 2
│   ├── run_smf_cf.py           # Algorithm 2: closed-form ellipsoidal recursion
│   ├── generate_ptp_data.py    # 32 Hz packet input for the R3SRKF baseline
│   ├── kalman_filter.py        # R3SRKF recursion
│   ├── run_kf.py               # R3SRKF baseline (32 Hz, read at the observation instants)
│   ├── run_exp2_v6.py          # Experiment 2: 4 laws x 10 seeds x alpha -> Tables II, III
│   ├── run_exp2_v3.py          # legacy 3-seed version of Experiment 2 (kept for reference)
│   ├── run_sensitivity.py      # baseline tuning sweep and q_theta sweep (Section V-C)
│   └── figv7/                  # exact scripts and seeds that produced Figs. 2–4
├── data/                       # 40 packet streams (32 Hz, 200 s = 6400 rows, tab-separated)
├── results/                    # per-seed metrics (CSV) and 40 full trajectories (NPZ)
└── figures/                    # figures of the manuscript (PNG, 300-600 dpi)
```

Each `data/random_sync_<law>_seed<k>.txt` has four tab-separated columns and no header:
`increments, skew, up_delay, down_delay` (seconds). `skew` is an AR(1) sequence with
0.2 ppm stationary standard deviation and 8 s correlation time; `up_delay`/`down_delay`
are the one-way random delays.

---

## 2. Requirements

- Python ≥ 3.10
- `numpy`, `scipy`, `matplotlib` (see `requirements.txt`)
- **No `cvxpy`**: Algorithm 2 is a closed-form recursion and solves no SDP on-line

```bash
pip install -r requirements.txt
```

Runtime (Intel Core i5-10400, Python/NumPy): Experiment 2 takes about 1–2 min for
40 runs; Experiment 1 takes about 10–20 min (400 runs of Algorithm 1).

---

## 3. Quick check (seconds)

```bash
cd code
python verify_tables.py
```

The script only reads the two archived CSVs and re-aggregates them exactly as in the
manuscript, printing Table I (coverage), Table II (STD/MSE, alpha = 4) and Table III
(alpha sensitivity). No simulation is run.

---

## 4. Reproducing the results

### Tables

```bash
cd code
python run_exp2_v6.py      # Tables II and III  -> results/exp2_v6_runs.csv
python run_exp1_cf.py      # Table I            -> results/exp1_alg1_coverage_per_realization.csv
```

`run_exp2_v6.py` loops over the four delay laws, the ten seeds (1000–1009) and
alpha = 1, 2, 4; it writes one row per (law, seed, alpha) and saves the trajectories
of the alpha = 2 runs in `results/run_<law>_s<seed>.npz`.

### Figures

```bash
cd code/figv7
python run_figs.py         # Figs. 2, 3 and 4 -> code/figv7/figs_out/
```

`code/figv7/` pins the exact versions of the plotting scripts and the seeds used in
the manuscript (Fig. 2: normal 2006, gamma 2007, laplace 2201, mixed 2035; Figs. 3–4:
normal 1001, gamma 1000, laplace 1001, mixed 1000). See `code/figv7/README.md`.

### Sensitivity analyses

```bash
cd code
python run_sensitivity.py  # baseline sigma sweep and q_theta sweep (Section V-C)
```

---

## 5. Mapping to the manuscript

| Manuscript item | Produced by | Archived file |
|---|---|---|
| Table I (bound coverage) | `run_exp1_cf.py` | `results/exp1_alg1_coverage_per_realization.csv` |
| Table II (Alg. 2 vs R3SRKF) | `run_exp2_v6.py` | `results/exp2_v6_runs.csv` |
| Table III (alpha sensitivity) | `run_exp2_v6.py` | `results/exp2_v6_runs.csv` |
| Fig. 2 (Algorithm 1 bounds) | `run_exp1_cf.py`, `code/figv7/run_figs.py` | `figures/alg1_*.png` |
| Figs. 3–4 (tracking, CDF) | `run_exp2_v6.py`, `code/figv7/run_figs.py` | `figures/alg2_*.png` |
| Section V-C sweeps | `run_sensitivity.py` | printed to stdout |

The archived CSVs are exactly those used in the manuscript, so `verify_tables.py`
should reproduce every table entry up to rounding.

---

## 6. Configuration used in the manuscript

- Packet exchange rate 32 Hz, realization length 200 s, evaluation window 110–200 s
  (90 observation instants), ten independent realizations per delay law.
- Algorithm 1: window length 96 prefiltered samples, admission percentiles 5%–30%,
  bound scale alpha = 4 for the joint framework (alpha = 1, 2 in the sensitivity study).
- Algorithm 2: `Q = diag(4e-12, 1e-16)`, `P0 = 2 diag(U_theta^2, U_gamma^2)`,
  closed-form update over the information-weighted family, lambda in [0, 1].
- R3SRKF baseline: published parameters `sigma_p = sigma_o = 1e-3`, 32 Hz recursion,
  read at the same instants as Algorithm 2.

---

## 7. License and citation

The code is released under the MIT License (see `LICENSE`). If you use this code or
data, please cite the manuscript (see `CITATION.cff`).
