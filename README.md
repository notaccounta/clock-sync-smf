# Low-RTT Clock Offset and Skew Tracking with Empirically Scaled Ellipsoids

Simulation code, packet streams and archived results for the V9 manuscript
submitted to **Computer Communications**.

> Haozhi Ma, He Wang, Wenwu Yu — School of Mathematics, Southeast University, Nanjing, China

The package reproduces the four tables and four figures of the V9 paper:

- Algorithm-1 coverage and Fig. 2 (Table I);
- stationary comparison with mean/OLS/Alg. 1/Alg. 2/R3SRKF (Table II);
- short unilateral burst stress test with independent seeds (Table III);
- update/publication coverage and alpha sensitivity (Table IV);
- same-scale KF point-estimate/set-coverage ablation (paragraph in Sec. 5.4);
- empirical CDF and burst-mechanism figures (Figs. 3-4).

No external data, proprietary toolboxes or dedicated hardware are required.

## 1. Layout

```
.
├── code/
│   ├── v9_common.py             # shared helpers: truth, mean/OLS, KF(Alg.1), bursts
│   ├── generate_random_new.py   # packet streams: normal/gamma/laplace/mixed, AR(1)
│   ├── generate_ntp_data.py     # Algorithm 1: low-RTT window, delta-hat, U_theta/U_gamma
│   ├── main_alg1.py             # Algorithm 1 coverage and Fig. 2 panels
│   ├── run_exp1_cf.py           # Table I + Fig. 2 (100 realizations x 4 laws x 3 alpha)
│   ├── run_smf_cf.py            # Algorithm 2: closed-form ellipsoidal recursion
│   ├── generate_ptp_data.py     # shared 32 Hz packet record for R3SRKF
│   ├── kalman_filter.py         # R3SRKF recursion
│   ├── run_kf.py                # R3SRKF baseline
│   ├── run_exp2_v9.py           # Table II/IV, 10 seeds, alpha=1,2,4
│   ├── run_burst_v9.py          # Table III, seeds 2000-2019, five burst conditions
│   ├── run_ablation_v9.py       # same-scale KF ablation
│   ├── run_sensitivity.py       # supplementary q_theta / baseline sweeps
│   ├── verify_tables.py         # recompute all tables from the archived CSVs
│   ├── benchmark_cost.py        # full-pipeline timing, two warm-up + ten timed runs
│   └── figv7/                   # plotting scripts and figure seeds
├── data/                        # 40 packet streams (seeds 1000-1009, 32 Hz, 200 s)
├── results/                     # per-seed CSVs, NPZ trajectories, figures_v9,
│                                 # cost_benchmark.csv
└── figures/                     # manuscript PNGs
```

`data/random_sync_<law>_seed<k>.txt` has four tab-separated columns and no
header: `increments, skew, up_delay, down_delay` (seconds). The skew is an
AR(1) sequence with stationary standard deviation 0.2 ppm and correlation time
8 s, started from its stationary distribution. `up_delay` is slave-to-master
and `down_delay` master-to-slave; the fixed 10 µs propagation delay is included
in each column.

The burst streams use an independent seed set (2000-2019). They are generated
on the fly from the same `generate_random_new.py` with the deterministic
schedule saved in `results/burst_schedules.json`; no extra data files are
needed.

## 2. Requirements

- Python >= 3.10
- `numpy`, `scipy`, `matplotlib` (see `requirements.txt`)
- No `cvxpy`: Algorithm 2 is a closed-form recursion.

```bash
pip install -r requirements.txt
```

Runtime (Intel Core i5-10400, Python/NumPy): Experiment 1 about 10-20 min;
Experiment 2 about 3-5 min; burst experiment about 10-15 min.

## 3. Reproduce

Run from `code/`:

```bash
python run_exp1_cf.py     # Table I, Fig. 2, results/exp1_*
python run_exp2_v9.py     # Table II/IV, NPZ, results/exp2_v9_runs.csv
python run_burst_v9.py    # Table III, results/exp3_v9_burst.csv, burst_example.npz
python run_ablation_v9.py # KF ablation, results/exp4_v9_ablation.csv
python verify_tables.py   # print Tables I-IV and the ablation from CSVs
python benchmark_cost.py  # full-pipeline timing, results/cost_benchmark.csv
```

Figures:

```bash
cd figv7
python main_cdf_v9.py           # Fig. 4 (empirical CDF)
python main_burst_v9.py         # Fig. 3 (burst mechanism)
python make_alg1_legend.py      # Fig. 2 legend strip
python make_graphical_abstract.py
```

Fig. 2 panels are produced by `run_exp1_cf.py` (or by `main_alg1.py` with the
four Fig. 2 seeds). The Fig. 2 seeds are normal 2006, gamma 2007, laplace 2201,
mixed 2035; the burst example is gamma seed 2000; the CDF uses seeds 1000-1009.

## 4. Mapping to the manuscript

| Manuscript item | Produced by | Archived file |
|---|---|---|
| Table I (Algorithm-1 coverage) | `run_exp1_cf.py` | `results/exp1_alg1_coverage_summary.csv` |
| Fig. 2 (Algorithm-1 bounds) | `run_exp1_cf.py` / `main_alg1.py` | `results/figures_v9/alg1_*.png` |
| Table II (stationary comparison) | `run_exp2_v9.py` | `results/exp2_v9_runs.csv` |
| Table IV (coverage/alpha) | `run_exp2_v9.py` | `results/exp2_v9_runs.csv` |
| Table III (short bursts) | `run_burst_v9.py` | `results/exp3_v9_burst.csv` |
| KF ablation (Sec. 5.4) | `run_ablation_v9.py` | `results/exp4_v9_ablation.csv` |
| Fig. 3 (burst mechanism, 4 panels) | `run_burst_v9.py` + `main_burst_v9.py` | `results/burst_example.npz`, `results/figures_v9/alg2_burst_[a-d].png` |
| Fig. 4 (empirical CDF) | `run_exp2_v9.py` + `main_cdf_v9.py` | `results/run_<law>_s<seed>.npz` |

The per-realization Table I data are in
`results/exp1_alg1_coverage_per_realization.csv` (1200 rows); the 12-row summary
is `results/exp1_alg1_coverage_summary.csv`.

## 5. Configuration used in the manuscript

- 32 Hz packet exchange, 200 s per realization; common-publication evaluation
  111-200 s (90 instants), after a 100 s baseline warm-up and a 10 s settling
  interval.
- Algorithm 1: window 96 prefiltered samples, admission percentiles 5%-30%,
  RTT history updated online with each packet entering once (first valid
  output about 13 s), alpha=4 for the joint framework.
- Algorithm 2: `Q = diag(4e-12, 1e-16)`, `P0 = 2 diag(U_theta^2, U_gamma^2)`,
  closed-form update over the information-weighted family, lambda in [0,1].
  Update at t_k, publication at t_pub = floor(t_k)+1.
- R3SRKF: published parameters sigma_p = sigma_o = 1e-3, 32 Hz, read at the last
  packet before t_pub.
- Baselines: 32-packet mean of the preceding second (offset only); 6-s OLS over
  192 packets; Algorithm 1 projected to t_pub; same-scale KF (ablation).
- Burst: 20 µs added to one direction for 5 s every 20 s (short), two 20 s
  bursts (long), both directions (symmetric), or a persistent downlink offset.
  Seeds 2000-2019, 20 seeds per law; no retuning.

Timing protocol (`benchmark_cost.py`): complete 200 s pipeline, same Gamma
records (seeds 1000-1002), one Python/NumPy process with
`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1`; two warm-up runs and ten timed runs
per method/seed. The manuscript reports medians and IQRs over the 30 timed
runs.

## 6. V9 corrections relative to V8

1. AR(1) chain starts from its stationary value before the recursion.
2. The first 2000 RTT samples are no longer preloaded and then re-admitted;
   each packet enters the history once, and the first valid output is reported.
3. The regression uses the known nominal packet schedule, not an unobservable
   true master time.
4. Fig. 2 uses window 96 (the V8 plotting entry passed the default 20).
5. Table II includes the 32-packet mean, 6-s OLS, and Algorithm 1.
6. Table III and Fig. 3 add the short unilateral burst experiment; the
   symmetric, long, and persistent cases are retained as failure boundaries.
7. Table IV adds update-time coverage; the KF point-estimate/set-coverage
   ablation is reported in Sec. 5.4.
8. Table I per-realization data are now actually per realization.

## 7. License and citation

MIT License (see `LICENSE`). If you use this code or data, please cite the
manuscript (see `CITATION.cff`).
