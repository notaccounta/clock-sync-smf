"""Empirical CDF of the absolute offset error, pooled over 10 seeds.

This replaces the KDE-based CDF of the earlier version.  For each delay law
the script reads the ten archived trajectories (seeds 1000--1009, alpha=4),
pools the 90 publication-time errors per seed (900 points), and plots a step
empirical CDF for Algorithm 2 and R3SRKF.  Dotted vertical lines mark the
pooled 95th percentiles.
"""
from __future__ import annotations

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 46
plt.rcParams['axes.labelsize'] = 46
plt.rcParams['axes.titlesize'] = 36
plt.rcParams['xtick.labelsize'] = 38
plt.rcParams['ytick.labelsize'] = 38
plt.rcParams['legend.fontsize'] = 46

FIG_DPI = 120
FIG_SIZE = (10, 6)
FIG_SAVE_DIR = os.environ.get('FIG_SAVE_DIR', '.')

LAWS = ('normal', 'gamma', 'laplace', 'mixed')
TAGS = {'normal': 'normal', 'gamma': 'gamma', 'laplace': 'laplace', 'mixed': 'allnoise'}
SEEDS = tuple(range(1000, 1010))
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, '..', '..', 'results'))


def ecdf(x):
    x = np.sort(np.asarray(x))
    return x, np.arange(1, len(x) + 1) / len(x)


def main():
    for law in LAWS:
        pooled_a2, pooled_kf = [], []
        per_seed_a2, per_seed_kf = [], []
        for seed in SEEDS:
            f = np.load(os.path.join(RES, f'run_{law}_s{seed}.npz'),
                        allow_pickle=False)
            t_pub = f['t_pub']
            m = (t_pub >= 111) & (t_pub <= 200)
            e2 = np.abs(f['x_pub'][m, 0] - f['true_off'])
            ek = np.abs(f['kf_x'][f['kf_idx'], 0] - f['true_off'])
            pooled_a2.append(e2)
            pooled_kf.append(ek)
            per_seed_a2.append(e2)
            per_seed_kf.append(ek)
        pooled_a2 = np.concatenate(pooled_a2) * 1e6
        pooled_kf = np.concatenate(pooled_kf) * 1e6

        fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI)
        # light per-seed curves make the seed-to-seed spread visible
        for e in per_seed_a2:
            x, y = ecdf(e * 1e6)
            ax.step(x, y, where='post', color='#ff7f0e', alpha=0.12, lw=1.0)
        for e in per_seed_kf:
            x, y = ecdf(e * 1e6)
            ax.step(x, y, where='post', color='#2ca02c', alpha=0.12, lw=1.0)
        xmax = max(pooled_a2.max(), pooled_kf.max())
        x, y = ecdf(pooled_a2)
        ax.step(np.append(x, xmax), np.append(y, 1.0), where='post',
                color='#ff7f0e', lw=2.4, label='Alg. 2')
        x, y = ecdf(pooled_kf)
        ax.step(np.append(x, xmax), np.append(y, 1.0), where='post',
                color='#2ca02c', lw=2.4, label='R3SRKF')
        ax.set_xlim(0, xmax * 1.02)
        p95_a2 = np.percentile(pooled_a2, 95)
        p95_kf = np.percentile(pooled_kf, 95)
        ax.axvline(p95_a2, color='#ff7f0e', ls=':', lw=1.6)
        ax.axvline(p95_kf, color='#2ca02c', ls=':', lw=1.6)
        ax.set_xlabel('Absolute offset error (µs)')
        ax.set_ylabel('Empirical CDF')
        ax.set_ylim(-0.03, 1.05)
        ax.grid(True, alpha=0.5)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
        fig.subplots_adjust(left=0.20, right=0.975, top=0.94, bottom=0.26)
        path = os.path.join(FIG_SAVE_DIR, f'alg2_{TAGS[law]}_cdf.png')
        fig.savefig(path, dpi=FIG_DPI, facecolor='white', transparent=False)
        plt.close(fig)
        print(f'{law}: pooled P95 Alg2 {p95_a2:.3f} us, R3SRKF {p95_kf:.3f} us -> {path}')

    # Shared one-row legend strip for the 2x2 CDF figure.
    fig = plt.figure(figsize=(12, 1.2), dpi=FIG_DPI)
    fig.patch.set_facecolor('white')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    handles = [Line2D([0], [0], color='#ff7f0e', lw=2.4),
               Line2D([0], [0], color='#2ca02c', lw=2.4)]
    ax.legend(handles, ['Alg. 2', 'R3SRKF'], loc='center', ncol=2,
              frameon=False, fontsize=46, handlelength=1.5,
              columnspacing=2.2, handletextpad=0.8)
    fig.savefig(os.path.join(FIG_SAVE_DIR, 'alg2_cdf_legend.png'),
                dpi=FIG_DPI, bbox_inches='tight', pad_inches=0.02,
                facecolor='white', transparent=False)
    plt.close(fig)


if __name__ == '__main__':
    main()
