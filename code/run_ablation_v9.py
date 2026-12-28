"""Experiment 4 (V9): ordinary KF with the same Algorithm-1 observations/scale.

Point estimates and joint coverage, stationary and short-burst, seeds
1000--1009.  This is an ablation, not a second proposed method: the ordinary
KF uses the same R_k but standard covariance prediction, so it isolates the
effect of the ellipsoidal update rule.
"""
from __future__ import annotations

import csv
import os
import shutil
import tempfile

import numpy as np

import run_smf_cf
import v9_common as common

LAWS = ('normal', 'gamma', 'laplace', 'mixed')
SEEDS = tuple(range(1000, 1010))
CONDS = ('stationary', 'short')
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, '..', 'results'))
os.makedirs(RES, exist_ok=True)
T_PUB = common.T_PUB


def joint_cov(e, P):
    e = np.asarray(e)
    P = np.asarray(P)
    vals = []
    for k in range(len(e)):
        Pk = 0.5 * (P[k] + P[k].T)
        vals.append(float(e[k] @ np.linalg.pinv(Pk) @ e[k]) <= 1.0)
    return 100 * np.mean(vals)


rows = []
for law in LAWS:
    for seed in SEEDS:
        raw = np.loadtxt(os.path.join(HERE, '..', 'data',
                                      f'random_sync_{law}_seed{seed}.txt'))
        for cond in CONDS:
            schedule = [] if cond == 'stationary' else common.make_schedule(seed, 'short')
            raw_b = common.apply_schedule(raw, schedule)
            tmp = tempfile.mkdtemp(prefix='ablationv9_')
            old = os.getcwd()
            try:
                os.chdir(tmp)
                np.savetxt('random_sync_data.txt', raw_b, fmt='%.15f',
                           delimiter='\t')
                r = run_smf_cf.run_smf_cf(duration=200, q_val=4e-12,
                                          q_gamma=1e-16, r_factor=32.0,
                                          window_size=96)
                xk, Pk = common.kf_on_alg1(r, alpha=4.0)
                t_pub, delta, x_pub, P_pub, alg1 = common.smf_project(r, alpha=4.0)
                m = (t_pub >= 111) & (t_pub <= 200)
                assert np.array_equal(t_pub[m], T_PUB)
                xk_pub = np.column_stack([xk[:, 0] + delta * xk[:, 1], xk[:, 1]])
                true_off, true_sk = common.truth_at_pub(raw, T_PUB)
                e2 = x_pub[m] - np.column_stack([true_off, true_sk])
                ek = xk_pub[m] - np.column_stack([true_off, true_sk])
                # KF covariance at t_pub: standard and SG-outer propagation
                Pk_std = np.empty_like(Pk)
                Pk_outer = np.empty_like(Pk)
                Q = np.diag([4e-12, 1e-16])
                for i in range(len(t_pub)):
                    A = np.array([[1.0, delta[i]], [0.0, 1.0]])
                    Pk_std[i] = A @ Pk[i] @ A.T + Q
                    Pk_outer[i] = run_smf_cf._outer_sum(A, Pk[i], Q)
                rows.append(dict(
                    law=law, seed=seed, cond=cond,
                    alg2_std_off=float(np.std(e2[:, 0])),
                    alg2_std_sk=float(np.std(e2[:, 1])),
                    kf_std_off=float(np.std(ek[:, 0])),
                    kf_std_sk=float(np.std(ek[:, 1])),
                    alg2_rmse_off=float(np.sqrt(np.mean(e2[:, 0] ** 2))),
                    kf_rmse_off=float(np.sqrt(np.mean(ek[:, 0] ** 2))),
                    alg2_cov=joint_cov(e2, P_pub[m]),
                    kf_cov_std=joint_cov(ek, Pk_std[m]),
                    kf_cov_outer=joint_cov(ek, Pk_outer[m])))
            finally:
                os.chdir(old)
                shutil.rmtree(tmp, ignore_errors=True)
        print(f'{law:8s} {seed} done', flush=True)

with open(os.path.join(RES, 'exp4_v9_ablation.csv'), 'w', encoding='utf-8-sig',
          newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

for cond in CONDS:
    print(f'\n=== {cond} ===')
    for law in LAWS:
        sub = [r for r in rows if r['law'] == law and r['cond'] == cond]
        g = lambda k: np.mean([r[k] for r in sub])
        print(f'{law:8s} Alg2 STD {g("alg2_std_off")*1e6:6.3f}  KF STD '
              f'{g("kf_std_off")*1e6:6.3f}  Alg2 cov {g("alg2_cov"):5.1f}%  '
              f'KF cov std {g("kf_cov_std"):5.1f}%  KF cov outer {g("kf_cov_outer"):5.1f}%')
