"""Burst mechanism figure (Gamma, seed 2000, short unilateral bursts).

The V9 manuscript uses four separate 1x4-style panels (arranged 2x2 like
Fig. 4) and one shared legend strip.  The plot zooms on 111-160 s, which
contains the first three bursts and makes the vertical changes readable.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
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
plt.rcParams['font.size'] = 40
plt.rcParams['axes.labelsize'] = 40
plt.rcParams['axes.titlesize'] = 34
plt.rcParams['xtick.labelsize'] = 34
plt.rcParams['ytick.labelsize'] = 34
plt.rcParams['legend.fontsize'] = 30

FIG_DPI = 120
FIG_SIZE = (10, 6)
FIG_SAVE_DIR = os.environ.get('FIG_SAVE_DIR', '.')
T0, T1 = 111.0, 162.0
COLORS = {'mean': '#1f77b4', 'ols': '#ff7f0e', 'alg1': '#2ca02c',
          'alg2': '#d62728', 'r3srkf': '#9467bd', 'kf_alg1': '#8c564b'}
LABELS = {'mean': 'Mean', 'ols': 'OLS', 'alg1': 'Alg. 1', 'alg2': 'Alg. 2',
          'r3srkf': 'R3SRKF', 'kf_alg1': 'KF (Alg. 1)'}


def shade(ax, schedule):
    for start, length, _ in schedule:
        ax.axvspan(start, start + length, color='0.75', alpha=0.25, lw=0)


def save(fig, name):
    fig.savefig(os.path.join(FIG_SAVE_DIR, name), dpi=FIG_DPI,
                facecolor='white', transparent=False)
    plt.close(fig)


def main():
    f = np.load(os.path.join(RES, 'burst_example.npz'), allow_pickle=True)
    schedule = common.make_schedule(2000, 'short')
    t_full = f['t_pub']
    sel = (t_full >= T0) & (t_full <= T1)
    t = t_full[sel]

    def finish(ax, ylabel, title, xlabel=False):
        ax.set_xlim(T0, T1)
        ax.set_ylabel(ylabel)
        # Panel titles are supplied by the LaTeX subfloat captions; keeping
        # them inside the image would duplicate (a)-(d) in the paper.
        if xlabel:
            ax.set_xlabel('Publication time (s)')
        ax.grid(True, alpha=0.35)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
        for start, length, _ in schedule:
            ax.axvspan(start, start + length, color='0.75', alpha=0.25, lw=0)
        fig = ax.figure
        fig.subplots_adjust(left=0.22, right=0.97, top=0.90, bottom=0.25)

    # (a) queue burst: downlink/uplink extra
    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI)
    ax.step(t, f['extra_down'][sel] * 1e6, where='post', color='black', lw=2.2)
    ax.step(t, f['extra_up'][sel] * 1e6, where='post', color='0.55',
            lw=2.2, ls='--')
    finish(ax, 'Extra delay (µs)', '(a) Queue burst')
    save(fig, 'alg2_burst_a.png')

    # (b) scale and weight
    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI)
    ax.step(t, f['Uth'][sel] * 1e6, where='post', color='black', lw=2.4)
    ax.set_ylabel('$U_\\theta$ (µs)', color='black')
    ax.tick_params(axis='y', colors='black')
    ax2 = ax.twinx()
    ax2.step(t, f['lam'][sel], where='post', color='0.55', lw=2.2, ls='--')
    ax2.set_ylabel('$\\lambda$', color='0.55')
    ax2.set_ylim(-0.05, 1.05)
    ax2.tick_params(axis='y', colors='0.55')
    finish(ax, '$U_\\theta$ (µs)', '(b) Scale and weight')
    ax.set_ylabel('$U_\\theta$ (µs)', color='black')
    ax.tick_params(axis='y', colors='black')
    fig.subplots_adjust(right=0.86)
    save(fig, 'alg2_burst_b.png')

    # (c) offset error: four representative series (the complete comparison,
    # including Alg. 1 and the same-scale KF, is in Table III and Section 5.4).
    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI)
    for key in ('mean', 'ols', 'r3srkf', 'alg2'):
        ax.plot(t, (f[f'{key}_off'][sel] - f['true_off'][sel]) * 1e6,
                color=COLORS[key], lw=1.9)
    finish(ax, 'Offset error (µs)', '(c) Offset error', xlabel=True)
    save(fig, 'alg2_burst_c.png')

    # (d) skew error: only methods that estimate skew.
    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI)
    for key in ('ols', 'r3srkf', 'alg2'):
        ax.plot(t, (f[f'{key}_sk'][sel] - f['true_sk'][sel]) * 1e6,
                color=COLORS[key], lw=1.9)
    finish(ax, 'Skew error (ppm)', '(d) Skew error', xlabel=True)
    save(fig, 'alg2_burst_d.png')

    # Shared one-row legend, ordered as the series first appear:
    # queue directions, then the four methods shown in panel (c).
    fig = plt.figure(figsize=(18, 1.0), dpi=FIG_DPI)
    fig.patch.set_facecolor('white')
    axl = fig.add_axes([0, 0, 1, 1])
    axl.set_axis_off()
    handles = [Line2D([0], [0], color='black', lw=2.2),
               Line2D([0], [0], color='0.55', lw=2.2, ls='--'),
               Line2D([0], [0], color=COLORS['mean'], lw=2.0),
               Line2D([0], [0], color=COLORS['ols'], lw=2.0),
               Line2D([0], [0], color=COLORS['r3srkf'], lw=2.0),
               Line2D([0], [0], color=COLORS['alg2'], lw=2.0)]
    labels = ['Downlink extra', 'Uplink extra', 'Mean', 'OLS', 'R3SRKF', 'Alg. 2']
    axl.legend(handles, labels, loc='center', ncol=6, frameon=False,
               fontsize=28, handlelength=1.3, columnspacing=1.2,
               handletextpad=0.5)
    fig.savefig(os.path.join(FIG_SAVE_DIR, 'alg2_burst_legend.png'),
                dpi=FIG_DPI, bbox_inches='tight', pad_inches=0.02,
                facecolor='white', transparent=False)
    plt.close(fig)
    print('burst panels written')


if __name__ == '__main__':
    main()
