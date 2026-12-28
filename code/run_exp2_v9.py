"""Experiment 2 (V9): stationary comparison and enclosure statistics.

Protocol
--------
* One Algorithm-1 observation per second.  The observation refers to t_k (the
  minimum-RTT packet of that second) and is published at t_pub = floor(t_k)+1.
* Algorithm 2 updates at t_k and is propagated to t_pub.
* R3SRKF is read at the last packet before t_pub.
* Baselines: 32-packet mean, 6-s OLS, Algorithm 1 projected to t_pub.
* Metrics at t_pub over 111--200 s (90 instants), seeds 1000--1009.

Outputs
-------
results/exp2_v9_runs.csv       one row per (law, seed, alpha)
results/run_<law>_s<seed>.npz  alpha=4 trajectories for figures/reproduction
"""
from __future__ import annotations

import csv
import os
import shutil

import numpy as np

import run_kf
import run_smf_cf

DUR, DT = 200, 1 / 32
BURN = 111.0
KINDS = ('normal', 'gamma', 'laplace', 'mixed')
SEEDS = tuple(range(1000, 1010))
ALPHAS = (1, 2, 4)
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(SRC, 'results')
os.makedirs(RES, exist_ok=True)

T_PUB = np.arange(111.0, 201.0)
J = (32 * (T_PUB - 1)).astype(int)


def cov_stats(e, P):
    n = len(e)
    mah, diagP, eigmin = [], [], []
    for k in range(n):
        Pk = 0.5 * (P[k] + P[k].T)
        w, V = np.linalg.eigh(Pk)
        eigmin.append(w[0])
        w = np.maximum(w, 0)
        Pps = (V * w) @ V.T
        diagP.append(np.diag(Pps))
        mah.append(float(e[k] @ np.linalg.pinv(Pps) @ e[k]))
    mah = np.array(mah)
    diagP = np.array(diagP)
    comp = np.abs(e) <= np.sqrt(np.maximum(diagP, 0))
    in_el = mah <= 1
    max_out, cur = 0, 0
    for ok in in_el:
        cur = 0 if ok else cur + 1
        max_out = max(max_out, cur)
    return (100 * np.mean(in_el), 100 * np.mean(comp[:, 0]),
            100 * np.mean(comp[:, 1]), max_out,
            float(np.mean([np.trace(p) for p in P])), float(np.min(eigmin)))


rows = []
for kind in KINDS:
    for seed in SEEDS:
        src = os.path.join(SRC, 'data', f'random_sync_{kind}_seed{seed}.txt')
        shutil.copyfile(src, 'random_sync_data.txt')
        raw = np.loadtxt('random_sync_data.txt')
        kf = run_kf.run_kf(duration=DUR, sigma_eta=2e-7, delta_t=DT,
                           start_time=0, end_time=DUR, plot=False,
                           return_full=True)
        # theta at packet times; same convention as the reviewer's check_sync.py
        theta = 0.5 + np.r_[0, np.cumsum(raw[:-1, 1] / 32)]
        true_off = theta[J]
        true_sk = raw[J, 1]
        z = theta + (raw[:, 3] - raw[:, 2]) / 2
        mean_off = z[J[:, None] - np.arange(1, 33)].mean(1)
        t_ols = np.arange(-192, 0) / 32
        ols = np.linalg.lstsq(np.c_[np.ones(192), t_ols],
                              z[J[:, None] - np.arange(192, 0, -1)].T,
                              rcond=None)[0].T
        # last packet before t_pub, same as the baseline read rule
        kf_idx = J - 1
        kf_off = kf['x_est'][kf_idx, 0]
        kf_sk = kf['x_est'][kf_idx, 1]

        for alpha in ALPHAS:
            r = run_smf_cf.run_smf_cf(duration=DUR, q_val=4e-12,
                                      q_gamma=1e-16,
                                      r_factor=2.0 * alpha ** 2,
                                      window_size=96)
            t_k = r['times']
            t_pub = np.floor(t_k + 1e-9) + 1.0
            delta = t_pub - t_k
            m = (t_pub >= BURN) & (t_pub <= DUR)
            assert np.array_equal(t_pub[m], T_PUB)
            x_pub = np.column_stack([r['xhat'][:, 0] + delta * r['xhat'][:, 1],
                                     r['xhat'][:, 1]])
            P_pub = np.empty_like(r['P'])
            Qm = np.diag([4e-12, 1e-16])
            for k in range(len(t_k)):
                A = np.array([[1.0, delta[k]], [0.0, 1.0]])
                P_pub[k] = run_smf_cf._outer_sum(A, r['P'][k], Qm)
            alg1 = np.column_stack([r['Z'][:, 0] + delta * r['Z'][:, 1],
                                    r['Z'][:, 1]])

            e = x_pub[m] - np.column_stack([true_off, true_sk])
            e_upd = r['xhat'][m] - r['X_true'][m]
            e_alg1 = alg1[m] - np.column_stack([true_off, true_sk])
            e_mean = mean_off - true_off
            e_ols = ols - np.column_stack([true_off, true_sk])
            e_kf = np.column_stack([kf_off, kf_sk]) - np.column_stack([true_off, true_sk])

            cj_upd, po_upd, ps_upd, out_upd, tr_upd, mineig_upd = cov_stats(e_upd, r['P'][m])
            cj, po, ps, outage, tr, mineig = cov_stats(e, P_pub[m])
            lam = r['lam'][m]

            row = dict(
                noise=kind, seed=seed, alpha=alpha, n_eval=int(m.sum()),
                eval_start=float(np.min(t_pub[m])), eval_end=float(np.max(t_pub[m])),
                publication_delay_mean=float(np.mean(delta[m])),
                publication_delay_max=float(np.max(delta[m])),
                max_packet_index=int(np.max(kf_idx)),
                cutoff_time=float(np.max(t_pub[m])),
                mean_std_offset=float(np.std(e_mean)),
                mean_mse_offset=float(np.mean(e_mean ** 2)),
                ols_std_offset=float(np.std(e_ols[:, 0])),
                ols_mse_offset=float(np.mean(e_ols[:, 0] ** 2)),
                ols_std_skew=float(np.std(e_ols[:, 1])),
                ols_mse_skew=float(np.mean(e_ols[:, 1] ** 2)),
                alg1_std_offset=float(np.std(e_alg1[:, 0])),
                alg1_mse_offset=float(np.mean(e_alg1[:, 0] ** 2)),
                alg1_std_skew=float(np.std(e_alg1[:, 1])),
                alg1_mse_skew=float(np.mean(e_alg1[:, 1] ** 2)),
                smf_std_offset=float(np.std(e[:, 0])),
                smf_mse_offset=float(np.mean(e[:, 0] ** 2)),
                smf_std_skew=float(np.std(e[:, 1])),
                smf_mse_skew=float(np.mean(e[:, 1] ** 2)),
                kf_std_offset=float(np.std(e_kf[:, 0])),
                kf_mse_offset=float(np.mean(e_kf[:, 0] ** 2)),
                kf_std_skew=float(np.std(e_kf[:, 1])),
                kf_mse_skew=float(np.mean(e_kf[:, 1] ** 2)),
                c_joint_update=cj_upd, proj_offset_update=po_upd,
                proj_skew_update=ps_upd, max_outage_update=out_upd,
                trace_update=tr_upd, min_eig_update=mineig_upd,
                c_joint=cj, proj_offset=po, proj_skew=ps,
                max_outage=outage, trace_mean=tr, min_eig=mineig,
                lam_mean=float(np.nanmean(lam)),
                lam_at0=100 * float(np.mean(lam <= 1e-9)),
                lam_at1=100 * float(np.mean(lam >= 1 - 1e-9)),
                lam_interior=100 * float(np.mean((lam > 1e-9) & (lam < 1 - 1e-9))),
            )
            rows.append(row)
            if alpha == 4:
                np.savez_compressed(
                    os.path.join(RES, f'run_{kind}_s{seed}.npz'),
                    t_k=t_k, t_pub=t_pub, xhat=r['xhat'], P=r['P'],
                    x_pub=x_pub, P_pub=P_pub, X_true=r['X_true'], Z=r['Z'],
                    lam=r['lam'], kf_idx=kf_idx, kf_x=kf['x_est'],
                    offset_bounds=r['offset_bounds'],
                    skew_bounds=r['skew_bounds'],
                    true_off=true_off, true_sk=true_sk,
                    mean_off=mean_off, ols=ols, alg1=alg1)
            print(f"[{kind:8s} {seed} a={alpha}] mean {row['mean_std_offset']:.3e} "
                  f"ols {row['ols_std_offset']:.3e} alg1 {row['alg1_std_offset']:.3e} "
                  f"smf {row['smf_std_offset']:.3e} kf {row['kf_std_offset']:.3e} "
                  f"Cj_up {cj_upd:.1f}% Cj_pub {cj:.1f}% out {outage}", flush=True)

with open(os.path.join(RES, 'exp2_v9_runs.csv'), 'w', encoding='utf-8-sig',
          newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print("\n=== stationary, 10 seeds, alpha=4 (offset/skew STD) ===")
for kind in KINDS:
    sub = [r for r in rows if r['noise'] == kind and r['alpha'] == 4]
    for pre, label in (('mean', 'mean'), ('ols', 'OLS'), ('alg1', 'Alg1'),
                       ('smf', 'Alg2'), ('kf', 'R3SRKF')):
        off = np.mean([r[f'{pre}_std_offset'] for r in sub]) * 1e6
        if pre != 'mean':
            sk = np.mean([r[f'{pre}_std_skew'] for r in sub]) * 1e6
            print(f'{kind:8s} {label:6s} off {off:7.3f} us  skew {sk:7.3f} ppm')
        else:
            print(f'{kind:8s} {label:6s} off {off:7.3f} us')
print("\nwrote", os.path.join(RES, 'exp2_v9_runs.csv'))
