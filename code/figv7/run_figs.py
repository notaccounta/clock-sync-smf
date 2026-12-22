"""Reproduce the figures of the manuscript (V8) with the original plotting
scripts.  Relative to the V6/V7 scripts:
  * the in-figure font size is 46/38/36 (V7: 25/28/32 in V6);
  * Figs. 3-4 use the common publication time t_pub = floor(t_k) + 1 and the
    corrected PTP baseline (packet index and message direction), as in Table II;
  * Fig. 2 (Algorithm 1 observation bounds) is unchanged apart from the
    positive floors, which are not triggered in these realizations.

Seeds (identical to V6/V7):
  Fig. 2  normal 2006, gamma 2007, laplace 2201, mixed 2035   (alpha = 2)
  Fig. 3/4 normal 1001, gamma 1000, laplace 1001, mixed 1000  (alpha = 4)

Run from this directory:  python run_figs.py
"""
import importlib
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
os.environ.setdefault('MPLBACKEND', 'Agg')

DATA = os.path.normpath(os.path.join(HERE, '..', '..', 'data'))
OUT = os.path.join(HERE, 'figs_out')
os.makedirs(OUT, exist_ok=True)

FIG1_SEEDS = {'normal': 2006, 'gamma': 2007, 'laplace': 2201, 'mixed': 2035}

import generate_random_new as grn

for kind, seed in FIG1_SEEDS.items():
    grn.generate_random_new(times=6400, delta_t=1 / 32, sigma_eta=2e-7,
                            noise=kind, seed=seed, skew_model='ar1',
                            skew_tau=8.0, path='random_sync_data.txt')
    os.environ['FIG_TAG'] = 'allnoise' if kind == 'mixed' else kind
    os.environ['FIG_SAVE_DIR'] = OUT
    os.environ['ALPHA'] = '2'
    import main_alg1 as m1
    importlib.reload(m1)
    m1.main_alg1(alpha=2.0)
    print(f'FIG2 {kind} seed {seed} done', flush=True)

FIG2_SEEDS = {'normal': 1001, 'gamma': 1000, 'laplace': 1001, 'mixed': 1000}
os.environ.update(dict(
    DURATION='200', T_START='111', T_END='200', SMF_CF='1',
    CF_QTH='4e-12', CF_QG='1e-16', CF_RF='32.0', CF_WIN='96',
    FIG_SAVE_DIR=OUT,
))

for kind, seed in FIG2_SEEDS.items():
    shutil.copyfile(os.path.join(DATA, f'random_sync_{kind}_seed{seed}.txt'),
                    'random_sync_data.txt')
    os.environ['FIG_TAG'] = 'allnoise' if kind == 'mixed' else kind
    import main
    importlib.reload(main)
    main.main()
    print(f'FIG3/4 {kind} seed {seed} done', flush=True)

print('figures ->', OUT)
