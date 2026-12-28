"""实验一（Algorithm 1 覆盖率）重跑：新设置（AR(1) skew、回归窗 96、200 s）。

输出（results/）：
    results/exp1_alg1_coverage_summary.csv        表 I 的 12 行汇总
    results/exp1_alg1_coverage_per_realization.csv  1200 行逐 realization 明细
    results/exp1/exp1_table1.md / .tex            表 I（mean ± std）
    results/exp1/figures/alg1_<noise>_offset.png + alg1_legend.png
    results/exp1/data/alg1_<noise>_seed<k>.txt    出图时用的那一份实现
"""

import contextlib
import csv
import io
import os

import numpy as np

import generate_random_new as grn
from main_alg1 import run_algorithm1

DELTA_T = 1 / 32
TIMES = 6400                 # 200 s @ 32 Hz
SIGMA_ETA = 2e-7             # AR(1) 稳态标准差 0.2 ppm（与实验二一致）
SKEW_TAU = 8.0               # 相关时间 8 s
WINDOW_SIZE = 96             # 96 prefiltered samples (about 12 s at 32 Hz)
ALPHAS = (1.0, 2.0, 4.0)
KINDS = ('normal', 'gamma', 'laplace', 'mixed')
LABEL = {'normal': 'Normal', 'gamma': 'Gamma', 'laplace': 'Laplace', 'mixed': 'Mixed'}
N_RUNS = 100
FIG_SEEDS = {'normal': 2006, 'gamma': 2007, 'laplace': 2201, 'mixed': 2035}

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, '..', 'results', 'exp1'))
os.makedirs(os.path.join(OUT, 'figures'), exist_ok=True)
os.makedirs(os.path.join(OUT, 'data'), exist_ok=True)
os.environ.setdefault('MPLBACKEND', 'Agg')


def make(kind, seed):
    grn.generate_random_new(times=TIMES, delta_t=DELTA_T, sigma_eta=SIGMA_ETA,
                            noise=kind, seed=seed, skew_model='ar1', skew_tau=SKEW_TAU,
                            path='random_sync_data.txt')


rows = []
per_run_rows = []
for kind in KINDS:
    for alpha in ALPHAS:
        cov_t, cov_g, n_zero, lens = [], [], 0, []
        for i in range(N_RUNS):
            seed = 1000 + i
            make(kind, seed)
            with contextlib.redirect_stdout(io.StringIO()):
                res = run_algorithm1(duration=200, window_size=WINDOW_SIZE, alpha=alpha)
            cov_t.append(res['coverage_theta'])
            cov_g.append(res['coverage_gamma'])
            n_zero_i = int(np.count_nonzero(res['U_theta_raw'] <= 0))
            n_zero += n_zero_i
            lens.append(len(res['times']))
            per_run_rows.append(dict(
                noise=kind, alpha=alpha, seed=seed,
                offset_coverage=res['coverage_theta'],
                skew_coverage=res['coverage_gamma'],
                valid_steps=len(res['times']), u_nonpos=n_zero_i,
                first_valid_time=float(res['times'][0]) if len(res['times']) else np.nan,
                last_valid_time=float(res['times'][-1]) if len(res['times']) else np.nan))
        t_arr, g_arr = np.array(cov_t), np.array(cov_g)
        rows.append(dict(noise=kind, alpha=alpha, n_runs=N_RUNS,
                         offset_mean=t_arr.mean(), offset_std=t_arr.std(ddof=0),
                         offset_min=t_arr.min(), offset_max=t_arr.max(),
                         skew_mean=g_arr.mean(), skew_std=g_arr.std(ddof=0),
                         skew_min=g_arr.min(), skew_max=g_arr.max(),
                         valid_steps=float(np.mean(lens)), u_nonpos=n_zero,
                         first_valid_time=float(np.mean([r['first_valid_time'] for r in per_run_rows
                                                         if r['noise'] == kind and r['alpha'] == alpha]))))
        print(f"{LABEL[kind]:8s} alpha={alpha:g}  offset {t_arr.mean():6.2f}% ± "
              f"{t_arr.std(ddof=0):4.2f}   skew {g_arr.mean():6.2f}% ± "
              f"{g_arr.std(ddof=0):4.2f}   U<=0: {n_zero}", flush=True)

with open(os.path.join(HERE, '..', 'results',
                       'exp1_alg1_coverage_summary.csv'),
          'w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

with open(os.path.join(HERE, '..', 'results',
                       'exp1_alg1_coverage_per_realization.csv'),
          'w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(per_run_rows[0].keys()))
    w.writeheader()
    w.writerows(per_run_rows)

md = ["| Noise | α | Offset coverage (%) | Skew coverage (%) | U≤0 |",
      "|---|---|---|---|---|"]
tex = []
for r in rows:
    md.append(f"| {LABEL[r['noise']]} | {r['alpha']:g} | "
              f"{r['offset_mean']:.2f} ± {r['offset_std']:.2f} | "
              f"{r['skew_mean']:.2f} ± {r['skew_std']:.2f} | {r['u_nonpos']} |")
    tex.append(f"    {LABEL[r['noise']]} & {r['alpha']:g} & "
               f"${r['offset_mean']:.2f}\\!\\pm\\!{r['offset_std']:.2f}$ & "
               f"${r['skew_mean']:.2f}\\!\\pm\\!{r['skew_std']:.2f}$ \\\\")
    if r['alpha'] == 4.0:
        tex.append("    \\hline")
open(os.path.join(OUT, 'exp1_table1.md'), 'w', encoding='utf-8').write("\n".join(md))
open(os.path.join(OUT, 'exp1_table1_rows.tex'), 'w', encoding='utf-8').write("\n".join(tex))

# ---------- 出图（沿用 main_alg1 的绘图代码，只换数据与目录）----------
import importlib
import shutil

os.environ['FIG_SAVE_DIR'] = os.path.join(OUT, 'figures')
for kind in KINDS:
    seed = FIG_SEEDS[kind]
    make(kind, seed)
    shutil.copyfile('random_sync_data.txt',
                    os.path.join(OUT, 'data', f'alg1_{kind}_seed{seed}.txt'))
    tag = 'allnoise' if kind == 'mixed' else kind
    os.environ['FIG_TAG'] = tag
    os.environ['ALPHA'] = '2'
    import main_alg1 as m1
    importlib.reload(m1)
    m1.FIG_TAG = tag
    m1.main_alg1(alpha=2.0)
    print(f"  图 -> {kind}", flush=True)

print("\n".join(md))
print("\n输出目录:", OUT)
