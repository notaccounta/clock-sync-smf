"""Experiment 3 (V9): short/long/symmetric/persistent one-way bursts.

Seeds 2000--2019 are an independent set, disjoint from the stationary table
(1000--1009).  The schedule is deterministic from the seed and condition and
is saved in results/burst_schedules.json for reproducibility.

Outputs
-------
results/exp3_v9_burst.csv       one row per (law, seed, condition, method)
results/burst_example.npz       time series used for the burst mechanism figure
results/burst_schedules.json    exact schedules (onset, length, direction)
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import tempfile

import numpy as np

import generate_random_new as grn
import run_kf
import run_smf_cf
import v9_common as common

LAWS = ('normal', 'gamma', 'laplace', 'mixed')
SEEDS = tuple(range(2000, 2020))
CONDS = ('none', 'short', 'long', 'symmetric', 'persistent')
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, '..', 'results'))
os.makedirs(RES, exist_ok=True)

T_PUB = common.T_PUB
rows = []
schedules = {}
example_saved = False


def run_case(raw_base, raw_burst, schedule, law, seed, cond, tmp):
    os.chdir(tmp)
    np.savetxt('random_sync_data.txt', raw_burst, fmt='%.15f', delimiter='\t')
    r = run_smf_cf.run_smf_cf(duration=200, q_val=4e-12, q_gamma=1e-16,
                              r_factor=32.0, window_size=96)
    kf = run_kf.run_kf(duration=200, sigma_eta=2e-7, delta_t=1 / 32,
                       start_time=0, end_time=200, plot=False,
                       return_full=True)
    t_pub, delta, x_pub, P_pub, alg1 = common.smf_project(r, alpha=4.0)
    m = (t_pub >= 111) & (t_pub <= 200)
    assert np.array_equal(t_pub[m], T_PUB)
    xk, Pk = common.kf_on_alg1(r, alpha=4.0)
    xk_pub = np.column_stack([xk[:, 0] + delta * xk[:, 1], xk[:, 1]])
    kf_idx = np.round((t_pub - 1.0) * 32).astype(int) - 1
    true_off, true_sk = common.truth_at_pub(raw_base, T_PUB)

    # All estimates below are length 90, aligned with T_PUB.
    estimates = {
        'mean': (np.column_stack([common.mean_offset(raw_burst, T_PUB),
                                  np.full(len(T_PUB), np.nan)]), False),
        'ols': (common.ols_estimate(raw_burst, T_PUB), True),
        'alg1': (alg1[m], True),
        'alg2': (x_pub[m], True),
        'r3srkf': (kf['x_est'][kf_idx[m]], True),
        'kf_alg1': (xk_pub[m], True),
    }
    bm = common.burst_mask(T_PUB, schedule)
    lam = r['lam'][m]
    Ub = r['offset_bounds'][m]
    for method, (est, has_skew) in estimates.items():
        eo = est[:, 0] - true_off
        row = dict(law=law, seed=seed, cond=cond, method=method,
                   n_seeds=1, n_burst=len(schedule),
                   lam1_burst=100 * np.mean(lam[bm] >= 1 - 1e-9) if bm.any() else np.nan,
                   lam1_out=100 * np.mean(lam[~bm] >= 1 - 1e-9),
                   Uth_burst=float(np.mean(Ub[bm])) if bm.any() else np.nan,
                   Uth_out=float(np.mean(Ub[~bm])))
        for k, v in common.metrics(eo).items():
            row[f'off_{k}'] = v
        row['off_recovery'] = common.recovery_time(T_PUB, eo, schedule)
        if has_skew:
            es = est[:, 1] - true_sk
            for k, v in common.metrics(es).items():
                row[f'sk_{k}'] = v
            row['sk_recovery'] = common.recovery_time(T_PUB, es, schedule)
        rows.append(row)
    return dict(r=r, kf=kf, t_pub=t_pub, delta=delta, x_pub=x_pub, P_pub=P_pub,
                alg1=alg1, xk_pub=xk_pub,
                kf_x=kf['x_est'][kf_idx[m]], true_off=true_off,
                true_sk=true_sk, lam=lam, Ub=Ub, bm=bm)


for law in LAWS:
    for seed in SEEDS:
        tmp = tempfile.mkdtemp(prefix='burstv9_')
        old = os.getcwd()
        try:
            os.chdir(tmp)
            grn.generate_random_new(times=6400, delta_t=1 / 32,
                                    sigma_eta=2e-7, noise=law, seed=seed,
                                    skew_model='ar1', skew_tau=8.0,
                                    path='base.txt')
            raw = np.loadtxt('base.txt')
            for cond in CONDS:
                sch = common.make_schedule(seed, cond)
                schedules[f'{law}_{seed}_{cond}'] = sch
                raw_b = common.apply_schedule(raw, sch)
                os.chdir(tmp)
                np.savetxt('random_sync_data.txt', raw_b, fmt='%.15f',
                           delimiter='\t')
                res = run_case(raw, raw_b, sch, law, seed, cond, tmp)

                if (law == 'gamma' and seed == 2000 and cond == 'short'
                        and not example_saved):
                    # Save the exact time series used for the mechanism figure.
                    t_k = res['r']['times']
                    idx = np.round((t_k - 1.0) * 32).astype(int)
                    extra_down = raw_b[idx, 3] - raw[idx, 3]
                    extra_up = raw_b[idx, 2] - raw[idx, 2]
                    m = (res['t_pub'] >= 111) & (res['t_pub'] <= 200)
                    t_pub_eval = res['t_pub'][m]
                    ols = common.ols_estimate(raw_b, t_pub_eval)
                    np.savez_compressed(
                        os.path.join(RES, 'burst_example.npz'),
                        t_pub=t_pub_eval,
                        extra_down=extra_down[m], extra_up=extra_up[m],
                        Uth=res['Ub'], lam=res['lam'],
                        mean_off=common.mean_offset(raw_b, t_pub_eval),
                        ols_off=ols[:, 0],
                        alg1_off=res['alg1'][m, 0],
                        alg2_off=res['x_pub'][m, 0],
                        r3srkf_off=res['kf_x'][:, 0],
                        kf_alg1_off=res['xk_pub'][m, 0],
                        true_off=res['true_off'], true_sk=res['true_sk'],
                        mean_sk=np.full(len(T_PUB), np.nan),
                        ols_sk=ols[:, 1],
                        alg1_sk=res['alg1'][m, 1],
                        alg2_sk=res['x_pub'][m, 1],
                        r3srkf_sk=res['kf_x'][:, 1],
                        kf_alg1_sk=res['xk_pub'][m, 1],
                        schedule=np.array(sch, dtype=object))
                    example_saved = True
                print(f'{law:8s} {seed} {cond:10s} done', flush=True)
        finally:
            os.chdir(old)
            shutil.rmtree(tmp, ignore_errors=True)

with open(os.path.join(RES, 'exp3_v9_burst.csv'), 'w', encoding='utf-8-sig',
          newline='') as f:
    fields = sorted({k for r in rows for k in r})
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)

with open(os.path.join(RES, 'burst_schedules.json'), 'w', encoding='utf-8') as f:
    json.dump(schedules, f, indent=2)

print('\n=== short burst: offset RMSE (us), mean over 20 independent seeds ===')
for law in LAWS:
    vals = []
    for method in ('mean', 'ols', 'alg1', 'alg2', 'r3srkf', 'kf_alg1'):
        sub = [r for r in rows if r['law'] == law and r['cond'] == 'short'
               and r['method'] == method]
        vals.append(f'{method}:{np.mean([r["off_rmse"] for r in sub])*1e6:6.3f}')
    print(f'{law:8s} ' + '  '.join(vals))
print('\n=== all conditions: Alg2 offset RMSE (us) ===')
for law in LAWS:
    vals = []
    for cond in CONDS:
        sub = [r for r in rows if r['law'] == law and r['cond'] == cond
               and r['method'] == 'alg2']
        vals.append(f'{cond}:{np.mean([r["off_rmse"] for r in sub])*1e6:7.3f}')
    print(f'{law:8s} ' + '  '.join(vals))
print('\nwrote', os.path.join(RES, 'exp3_v9_burst.csv'))
