# -*- coding: utf-8 -*-
"""Supplementary sensitivity checks at the common publication time.

(a) Baseline noise-scale sensitivity: R3SRKF with sigma_o, sigma_p in
    {3e-4, 1e-3, 3e-3}.  This is a sensitivity check, not a tuning claim; the
    manuscript uses the published parameters sigma_o = sigma_p = 1e-3.
(b) Offset process bound: q_theta^2 in [4e-14, 4e-12] for Algorithm 2.

All evaluations use the corrected protocol: the SMF state is propagated from
t_k to t_pub = floor(t_k)+1, and R3SRKF is read at the last packet before
t_pub.  Run from `code/`:

    python run_sensitivity.py            # both sweeps
    python run_sensitivity.py kf         # baseline sensitivity only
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
BURN = 111.0
SEEDS = tuple(range(1000, 1010))
QS = (4e-14, 1e-13, 4e-13, 1e-12, 4e-12)
SIGMAS = (3e-4, 1e-3, 3e-3)


def load(noise, seed):
    shutil.copyfile(os.path.join(DATA, f'random_sync_{noise}_seed{seed}.txt'),
                    'random_sync_data.txt')


def truth_at_pub(t_pub):
    """True offset/skew at t_pub from the 32 Hz record in random_sync_data.txt."""
    data = np.loadtxt('random_sync_data.txt', delimiter='\t')
    skew = data[:, 1]
    times = int(DUR / DT)
    rec_s = np.zeros(times + 1)
    rec_s[0] = 1.5
    rec_s[1:] = rec_s[0] + np.cumsum(DT * (skew[:times] + 1))
    rec_m = 1.0 + np.arange(times + 1) * DT
    true_off = np.interp(t_pub, rec_m[:-1], (rec_s - rec_m)[:-1])
    true_sk = np.interp(t_pub, rec_m[:-1], skew[:times])
    return true_off, true_sk


def smf_std(noise, seed, q):
    load(noise, seed)
    with contextlib.redirect_stdout(io.StringIO()):
        smf = run_smf_cf.run_smf_cf(duration=DUR, q_val=q, q_gamma=1e-16,
                                    r_factor=32.0, window_size=96)
    t_pub = np.floor(smf['times'] + 1e-9) + 1.0
    delta = t_pub - smf['times']
    true_off, true_sk = truth_at_pub(t_pub)
    x_off = smf['xhat'][:, 0] + delta * smf['xhat'][:, 1]
    m = (t_pub >= BURN) & (t_pub <= DUR)
    return (float(np.std((x_off - true_off)[m])),
            float(np.std((smf['xhat'][:, 1] - true_sk)[m])))


_PUB = {}


def publish_times(noise, seed):
    """t_pub of the default alpha=4 SMF run (independent of q and KF params)."""
    key = (noise, seed)
    if key not in _PUB:
        load(noise, seed)
        with contextlib.redirect_stdout(io.StringIO()):
            smf = run_smf_cf.run_smf_cf(duration=DUR, q_val=4e-12, q_gamma=1e-16,
                                        r_factor=32.0, window_size=96)
        _PUB[key] = (smf['times'], np.floor(smf['times'] + 1e-9) + 1.0)
    return _PUB[key]


def kf_run(noise, seed, so, sp):
    load(noise, seed)
    with contextlib.redirect_stdout(io.StringIO()):
        kf = run_kf.run_kf(duration=DUR, sigma_eta=2e-7, delta_t=DT,
                           start_time=0, end_time=DUR, plot=False,
                           return_full=True, sigma_observe=so,
                           sigma_process=sp)
    _, t_pub = publish_times(noise, seed)
    idx = np.clip(np.round((t_pub - 1.0) / DT).astype(int) - 1,
                  0, kf['n_steps'] - 1)
    true_off, true_sk = truth_at_pub(t_pub)
    e = kf['x_est'][idx] - np.column_stack([true_off, true_sk])
    m = (t_pub >= BURN) & (t_pub <= DUR)
    return (float(np.std(e[m, 0])), float(np.std(e[m, 1])))


def sweep_kf():
    print('(a) R3SRKF noise-scale sensitivity, mean over seeds', SEEDS)
    print(f"{'noise':<8}{'sigma_o':>9}{'sigma_p':>9}{'STD_off(us)':>14}"
          f"{'STD_skew(us/s)':>16}")
    for noise in NOISES:
        for so in SIGMAS:
            for sp in SIGMAS:
                vals = [kf_run(noise, sd, so, sp) for sd in SEEDS]
                v = np.mean(vals, axis=0)
                print(f'{noise:<8}{so:>9.0e}{sp:>9.0e}{v[0]*1e6:>14.3f}'
                      f'{v[1]*1e6:>16.3f}')


def sweep_q():
    print('\n(b) q_theta sweep for Algorithm 2 (alpha = 4), mean over seeds', SEEDS)
    print(f"{'noise':<8}" + ''.join(f'{q:>12.0e}' for q in QS))
    for noise in NOISES:
        row = []
        for q in QS:
            sub = [smf_std(noise, sd, q)[0] for sd in SEEDS]
            row.append(np.mean(sub))
        base = row[-1]
        print(f'{noise:<8}' + ''.join(f'{v*1e6:>12.3f}' for v in row))
        print(f'{"":<8}' + ''.join(f'{100*(v/base-1):>+11.1f}%' for v in row))


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'both'
    if what in ('kf', 'both'):
        sweep_kf()
    if what in ('q', 'both'):
        sweep_q()
