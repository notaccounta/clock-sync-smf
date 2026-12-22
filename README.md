# Set-Membership Clock Synchronization in Single-Hop Networks — code and data

Simulation code, packet-level data and archived results for the manuscript
(V8 revision).

> **Set-Membership Clock Synchronization in Single-Hop Networks**
> Haozhi Ma, He Wang, Wenwu Yu — School of Mathematics, Southeast University, Nanjing, China

The package reproduces every numerical result of the paper: the coverage study
of the low-RTT observation scheme (Table I, Fig. 2), the comparison between the
closed-form ellipsoidal set-membership filter and the R3SRKF baseline at the
common publication time (Tables II–III, Figs. 3–4), and the sensitivity checks
of Section V-C.

No external data, proprietary toolboxes or dedicated hardware are required.

---

## 1. Repository layout

```
.
├── code/
│   ├── verify_tables.py        # recompute Tables I–III from the archived CSV (seconds)
│   ├── generate_random_new.py  # packet streams: normal / gamma / laplace / mixed, AR(1) skew
│   ├── generate_ntp_data.py    # Algorithm 1: low-RTT window, delta-hat, U_theta, U_gamma
│   ├── main_alg1.py            # Algorithm 1 coverage statistics and Fig. 2
│   ├── run_exp1_cf.py          # Experiment 1: 100 realizations x 4 laws x alpha -> Table I, Fig. 2
│   ├── run_smf_cf.py           # Algorithm 2: closed-form ellipsoidal recursion
│   ├── generate_ptp_data.py    # shared 32 Hz packet record for the R3SRKF baseline
│   ├── kalman_filter.py        # R3SRKF recursion
│   ├── run_kf.py               # R3SRKF baseline (32 Hz)
│   ├── run_exp2_v6.py          # Experiment 2: 4 laws x 10 seeds x alpha -> Tables II–III
│   ├── run_sensitivity.py      # supplementary baseline / q_theta sensitivity checks
│   ├── run_exp2_v3.py          # legacy (pre-V6) 3-seed version, not used in V8
│   └── figv7/                  # exact scripts and seeds that produced Figs. 2–4
├── data/                       # 40 packet streams (32 Hz, 200 s = 6400 rows, tab-separated)
├── results/                    # per-seed metrics (CSV) and 40 full trajectories (NPZ)
└── figures/                    # figures of the manuscript (PNG, 300–600 dpi)
```

Each `data/random_sync_<law>_seed<k>.txt` has four tab-separated columns and no
header: `increments, skew, up_delay, down_delay` (seconds). `skew` is an AR(1)
sequence with 0.2 ppm stationary standard deviation and 8 s correlation time;
`up_delay` is the slave-to-master random delay and `down_delay` the
master-to-slave random delay. The fixed propagation delay (10 µs in each
direction) is included in the columns.

---

## 2. Requirements

- Python ≥ 3.10
- `numpy`, `scipy`, `matplotlib` (see `requirements.txt`)
- **No `cvxpy`**: Algorithm 2 is a closed-form recursion and solves no SDP on-line

```bash
pip install -r requirements.txt
```

Runtime (Intel Core i5-10400, Python/NumPy): Experiment 2 takes about 2–4 min
for 40 runs; Experiment 1 takes about 10–20 min (400 runs of Algorithm 1).

---

## 3. Quick check (seconds)

```bash
cd code
python verify_tables.py
```

The script only reads the two archived CSVs and re-aggregates them exactly as in
the manuscript, printing Table I (coverage), Table II (STD/MSE, alpha = 4) and
Table III (alpha sensitivity). No simulation is run.

---

## 4. Reproducing the results

### Tables

```bash
cd code
python run_exp2_v6.py      # Tables II and III  -> results/exp2_v6_runs.csv
python run_exp1_cf.py      # Table I            -> results/exp1_alg1_coverage_per_realization.csv
```

`run_exp2_v6.py` loops over the four delay laws, the ten seeds (1000–1009) and
alpha = 1, 2, 4; it writes one row per (law, seed, alpha) and saves the
trajectories of the alpha = 4 runs in `results/run_<law>_s<seed>.npz`.

### Figures

```bash
cd code/figv7
python run_figs.py         # Figs. 2, 3 and 4 -> code/figv7/figs_out/
```

`code/figv7/` pins the exact versions of the plotting scripts and the seeds used
in the manuscript (Fig. 2: normal 2006, gamma 2007, laplace 2201, mixed 2035;
Figs. 3–4: normal 1001, gamma 1000, laplace 1001, mixed 1000). See
`code/figv7/README.md`.

### Sensitivity checks

```bash
cd code
python run_sensitivity.py q        # q_theta sweep (Section V-C)
python run_sensitivity.py kf       # baseline noise-scale sensitivity (supplementary)
```

The `q` sweep is the one reported in Section V-C. The `kf` sweep is a
supplementary check: the manuscript uses the published baseline parameters
`sigma_o = sigma_p = 1e-3`.

---

## 5. Mapping to the manuscript

| Manuscript item | Produced by | Archived file |
|---|---|---|
| Table I (Algorithm-1 bound coverage) | `run_exp1_cf.py` | `results/exp1_alg1_coverage_per_realization.csv` |
| Table II (Algorithm 2 vs R3SRKF) | `run_exp2_v6.py` | `results/exp2_v6_runs.csv` |
| Table III (alpha sensitivity) | `run_exp2_v6.py` | `results/exp2_v6_runs.csv` |
| Fig. 2 (Algorithm-1 bounds) | `run_exp1_cf.py`, `code/figv7/run_figs.py` | `figures/alg1_*.png` |
| Figs. 3–4 (tracking, CDF) | `run_exp2_v6.py`, `code/figv7/run_figs.py` | `figures/alg2_*.png` |

The archived CSVs are exactly those used in the manuscript, so `verify_tables.py`
should reproduce every table entry up to rounding.

---

## 6. Configuration used in the manuscript

- Packet exchange rate 32 Hz, realization length 200 s; the common-publication
  evaluation uses 111–200 s (90 publication instants), after the 100 s warm-up
  of the baseline plus an 11 s settling interval. Ten independent realizations
  per delay law.
- Algorithm 1: window length 96 prefiltered samples, admission percentiles
  5%–30%, bound scale alpha = 4 for the joint framework (alpha = 1, 2 in the
  sensitivity study). The RTT histogram is initialized from the first 2,000
  packets (about 62.5 s), a one-off calibration.
- Algorithm 2: `Q = diag(4e-12, 1e-16)`, `P0 = 2 diag(U_theta^2, U_gamma^2)`,
  closed-form update over the information-weighted family, lambda in [0, 1].
  The update is performed at the reference time t_k of the minimum-RTT packet;
  the published output is the state/ellipsoid propagated to
  t_pub = floor(t_k) + 1.
- R3SRKF baseline: published parameters `sigma_p = sigma_o = 1e-3`, 32 Hz
  recursion, read at the last packet before each t_pub. The PTP generator uses
  the same physical packet record and message directions as the NTP generator,
  and `estimate_offset[k]` is the observation of packet k.
- Positive floors `1 ns` and `1 ns/s` are applied to the raw Algorithm-1 bounds
  before the alpha scaling; they are not triggered in the 40 archived runs.

---

## 7. Corrections in the V8 revision

Relative to the V6/V7 repository, this revision:

1. corrects the PTP generator index (packet k at index k, no dummy entry) and
   the message-direction convention (master-to-slave uses `down_delay`,
   slave-to-master uses `up_delay`), so both protocols see the same physical
   record;
2. evaluates both estimators at the common publication time `t_pub`, records
   the maximum packet index and cutoff time, and propagates the SMF state and
   ellipsoid from `t_k` to `t_pub`;
3. applies the positive floors on `U_theta` and `U_gamma` and removes the
   unreachable alternating-eviction branch (the window is FIFO);
4. regenerates Tables II–III, the 40 trajectories and Figs. 3–4.

Table I is the observation-level coverage of Algorithm 1 at its reference time
`t_k`; it is not a publication-time filter output. Tables II–III and Figs. 3–4
use the common publication time.

---

## 8. License and citation

The code is released under the MIT License (see `LICENSE`). If you use this code or
data, please cite the manuscript (see `CITATION.cff`).
