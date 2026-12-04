# -*- coding: utf-8 -*-
"""Reproduce the two sensitivity analyses reported in Section V-C of the V6 manuscript.

(a) Baseline tuning sweep: R3SRKF with sigma_p, sigma_o in {3e-4, 1e-3, 3e-3};
    the offset STD varies by less than 5 %, the skew STD between 0.12 and 3.7 us/s.
(b) Offset process bound: q_theta^2 in [4e-14, 4e-12] for Algorithm 2;
    the offset STD changes by less than 4 % (Gaussian) and at most 15 % (Laplace/Mixed).

Run from `code/`:

    python run_sensitivity.py            # both sweeps, all four noise laws, 10 seeds
    python run_sensitivity.py kf         # baseline sweep only
    python run_sensitivity.py q          # q_theta sweep only
"""
import contextlib
import io
import os
import shutil
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(CODE)
DATA = os.path.join(PKG, 'data')
sys.path.insert(0, CODE)
os.chdir(CODE)

import run_kf          # noqa: E402
import run_smf_cf      # noqa: E402

NOISES = ('normal', 'gamma', 'laplace', 'mixed')
DT = 1 / 32
DUR = 200
BURN = 110.0
SEEDS = tuple(range(1000, 1010))


def load(noise, seed):
    shutil.copyfile(os.path.join(DATA, f'random_sync_{noise}_seed{seed}.txt'),
                    'random_sync_data.txt')


def kf_run(noise, seed, sigma_o=1e-3, sigma_p=1e-3):
    load(noise, seed)
    with contextlib.redirect_stdout(io.StringIO()):
        kf = run_kf.run_kf(duration=DUR, sigma_eta=2e-7, delta_t=DT,
                           start_time=0, end_time=DUR, plot=False, return_full=True,
                           sigma_observe=sigma_o, sigma_process=sigma_p)
    t = np.arange(kf['n_steps']) * DT + DT
    m = t >= BURN
    e = kf['x_est'][m] - np.column_stack([kf['true_offset'][m], kf['true_skew'][m]])
    return kf, np.std(e, axis=0)


def smf_run(noise, seed, q_theta=4e-12):
    load(noise, seed)
    with contextlib.redirect_stdout(io.StringIO()):
        smf = run_smf_cf.run_smf_cf(duration=DUR, q_val=q_theta, q_gamma=1e-16,
                                    r_factor=32.0, window_size=96)
    t = smf['times']
    m = t >= BURN
    e = smf['xhat'][m] - smf['X_true'][m]
    return np.std(e, axis=0)


def sweep_kf():
    sigmas = (3e-4, 1e-3, 3e-3)
    print('(a) R3SRKF noise-scale sweep, mean over seeds', SEEDS)
    print(f"{'noise':<8}{'sigma_o':>9}{'sigma_p':>9}{'STD_off(us)':>14}{'STD_skew(us/s)':>16}")
    for noise in NOISES:
        for so in sigmas:
            for sp in sigmas:
                vals = [kf_run(noise, sd, so, sp)[1] for sd in SEEDS]
                v = np.mean(vals, axis=0)
                print(f'{noise:<8}{so:>9.0e}{sp:>9.0e}{v[0]*1e6:>14.3f}{v[1]*1e6:>16.3f}')


def sweep_q():
    print('\n(b) q_theta sweep for Algorithm 2 (alpha = 4), mean over seeds', SEEDS)
    print(f"{'noise':<8}" + ''.join(f'{q:>12.0e}' for q in (4e-14, 1e-13, 4e-13, 1e-12, 4e-12)))
    for noise in NOISES:
        row = []
        for q in (4e-14, 1e-13, 4e-13, 1e-12, 4e-12):
            vals = [smf_run(noise, sd, q)[0] for sd in SEEDS]
            row.append(f'{np.mean(vals)*1e6:>12.3f}')
        print(f'{noise:<8}' + ''.join(row))


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'both'
    if what in ('kf', 'both'):
        sweep_kf()
    if what in ('q', 'both'):
        sweep_q()
