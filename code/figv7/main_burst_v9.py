"""Burst mechanism figure (Gamma, seed 2000, short unilateral bursts).

Panels: (a) extra one-way delay; (b) U_theta and lambda; (c) offset error;
(d) skew error.  The data are produced by run_burst_v9.py and saved in
results/burst_example.npz.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.normpath(os.path.join(HERE, '..', '..', 'results'))
sys.path.insert(0, CODE)
import v9_common as common  # noqa: E402

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 38
plt.rcParams['axes.labelsize'] = 40
plt.rcParams['axes.titlesize'] = 34
plt.rcParams['xtick.labelsize'] = 34
plt.rcParams['ytick.labelsize'] = 34
plt.rcParams['legend.fontsize'] = 34

FIG_DPI = 120
FIG_SIZE = (15, 10)
FIG_SAVE_DIR = os.environ.get('FIG_SAVE_DIR', '.')
COLORS = {'mean': '#1f77b4', 'ols': '#ff7f0e', 'alg1': '#2ca02c',
          'alg2': '#d62728', 'r3srkf': '#9467bd', 'kf_alg1': '#8c564b'}
LABELS = {'mean': 'Mean', 'ols': 'OLS', 'alg1': 'Alg. 1', 'alg2': 'Alg. 2',
          'r3srkf': 'R3SRKF', 'kf_alg1': 'KF (Alg. 1)'}


def shade(ax, schedule):
    for start, length, _ in schedule:
        ax.axvspan(start, start + length, color='0.75', alpha=0.25, lw=0)


def main():
    f = np.load(os.path.join(RES, 'burst_example.npz'), allow_pickle=True)
    t = f['t_pub']
    schedule = common.make_schedule(2000, 'short')
    fig, axes = plt.subplots(2, 2, figsize=FIG_SIZE, dpi=FIG_DPI,
                             sharex=True)
    ax = axes

    shade(ax[0, 0], schedule)
    ax[0, 0].step(t, f['extra_down'] * 1e6, where='post', color='#1f77b4',
                  lw=2.2, label='Downlink')
    ax[0, 0].step(t, f['extra_up'] * 1e6, where='post', color='#ff7f0e',
                  lw=2.2, ls='--', label='Uplink')
    ax[0, 0].set_ylabel('Extra delay (µs)')
    ax[0, 0].set_title('(a) Unilateral queue burst')
    ax[0, 0].legend(loc='upper right', frameon=False, fontsize=26)

    shade(ax[0, 1], schedule)
    ax[0, 1].step(t, f['Uth'] * 1e6, where='post', color='#2ca02c', lw=2.4)
    ax[0, 1].set_ylabel('$U_\\theta$ (µs)', color='#2ca02c')
    ax[0, 1].tick_params(axis='y', colors='#2ca02c')
    ax2 = ax[0, 1].twinx()
    ax2.step(t, f['lam'], where='post', color='#9467bd', lw=2.2)
    ax2.set_ylabel('$\\lambda$', color='#9467bd')
    ax2.set_ylim(-0.05, 1.05)
    ax2.tick_params(axis='y', colors='#9467bd')
    ax[0, 1].set_title('(b) Scale and weight')

    shade(ax[1, 0], schedule)
    for key in ('mean', 'ols', 'alg1', 'alg2', 'r3srkf', 'kf_alg1'):
        ax[1, 0].plot(t, (f[f'{key}_off'] - f['true_off']) * 1e6,
                      color=COLORS[key], lw=1.8, label=LABELS[key])
    ax[1, 0].set_ylabel('Offset error (µs)')
    ax[1, 0].set_xlabel('Publication time (s)')
    ax[1, 0].set_title('(c) Offset error')

    shade(ax[1, 1], schedule)
    for key in ('ols', 'alg1', 'alg2', 'r3srkf', 'kf_alg1'):
        ax[1, 1].plot(t, (f[f'{key}_sk'] - f['true_sk']) * 1e6,
                      color=COLORS[key], lw=1.8, label=LABELS[key])
    ax[1, 1].set_ylabel('Skew error (ppm)')
    ax[1, 1].set_xlabel('Publication time (s)')
    ax[1, 1].set_title('(d) Skew error')

    for a in axes.flat:
        a.grid(True, alpha=0.35)
        a.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax[1, 0].set_xlabel('Publication time (s)')
    ax[1, 1].set_xlabel('Publication time (s)')
    fig.subplots_adjust(left=0.10, right=0.91, top=0.92, bottom=0.15,
                        hspace=0.36, wspace=0.32)
    fig.savefig(os.path.join(FIG_SAVE_DIR, 'alg2_burst_mechanism.png'),
                dpi=FIG_DPI, facecolor='white', transparent=False)
    plt.close(fig)

    # Shared legend strip (all six methods; Mean has no skew curve).
    fig = plt.figure(figsize=(19, 1.8), dpi=FIG_DPI)
    fig.patch.set_facecolor('white')
    axl = fig.add_axes([0, 0, 1, 1])
    axl.set_axis_off()
    handles = [Line2D([0], [0], color=COLORS[k], lw=2.0)
               for k in ('mean', 'ols', 'alg1', 'alg2', 'r3srkf', 'kf_alg1')]
    labels = [LABELS[k] for k in ('mean', 'ols', 'alg1', 'alg2', 'r3srkf', 'kf_alg1')]
    axl.legend(handles, labels, loc='center', ncol=3, frameon=False,
               fontsize=34, handlelength=1.5, columnspacing=1.8,
               handletextpad=0.6)
    fig.savefig(os.path.join(FIG_SAVE_DIR, 'alg2_burst_legend.png'),
                dpi=FIG_DPI, bbox_inches='tight', pad_inches=0.02,
                facecolor='white', transparent=False)
    plt.close(fig)
    print('burst figure written')


if __name__ == '__main__':
    main()
