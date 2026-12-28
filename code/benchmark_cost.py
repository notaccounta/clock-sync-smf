"""Full-pipeline timing of Algorithm 1+2 versus the R3SRKF baseline.

Protocol: same 200 s packet record, same Python/NumPy process, single thread;
two warm-up executions per method, then ten timed executions per seed/method.
The reported quantity includes each method's own data preparation and
preprocessing, i.e. the complete 200 s run.  Run from this directory:

    python benchmark_cost.py

Output: ../results/cost_benchmark.csv
"""
from __future__ import annotations

import csv
import os
import shutil
import statistics
import tempfile
import time

import numpy as np

import run_kf
import run_smf_cf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..'))
DATA = os.path.join(ROOT, 'data')
OUT = os.path.join(ROOT, 'results', 'cost_benchmark.csv')
SEEDS = (1000, 1001, 1002)
LAW = 'gamma'
WARMUP = 2
REPEATS = 10


def full_pipeline(seed: int):
    tmp = tempfile.mkdtemp(prefix='cost_')
    old = os.getcwd()
    try:
        shutil.copyfile(os.path.join(DATA, f'random_sync_{LAW}_seed{seed}.txt'),
                        os.path.join(tmp, 'random_sync_data.txt'))
        os.chdir(tmp)
        methods = {
            'Alg2_full': lambda: run_smf_cf.run_smf_cf(window_size=96),
            'R3SRKF_full': lambda: run_kf.run_kf(plot=False),
        }
        for name, fn in methods.items():
            for _ in range(WARMUP):
                fn()
            for rep in range(REPEATS):
                t0 = time.perf_counter()
                fn()
                dt = time.perf_counter() - t0
                yield seed, name, rep, dt
    finally:
        os.chdir(old)
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    rows = []
    for seed in SEEDS:
        rows.extend(full_pipeline(seed))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=['law', 'seed', 'method', 'repeat', 'time_s'])
        w.writeheader()
        for seed, method, rep, dt in rows:
            w.writerow({'law': LAW, 'seed': seed, 'method': method,
                        'repeat': rep, 'time_s': f'{dt:.9f}'})
    for method in ('Alg2_full', 'R3SRKF_full'):
        vals = [dt for _, name, _, dt in rows if name == method]
        vals.sort()
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        print(f'{method}: n={len(vals)} median={med:.4f}s '
              f'IQR=[{q1:.4f},{q3:.4f}]s')
    alg = [dt for _, name, _, dt in rows if name == 'Alg2_full']
    r3 = [dt for _, name, _, dt in rows if name == 'R3SRKF_full']
    print('ratio median R3SRKF/Alg2 =',
          statistics.median(r3) / statistics.median(alg))
    print('wrote', OUT)


if __name__ == '__main__':
    main()
