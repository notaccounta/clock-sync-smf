"""Graphical abstract: low-RTT observations with bounds and a short burst."""
import os, shutil, sys, tempfile
import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.normpath(os.path.join(HERE, '..', '..', 'results'))
OUT = os.path.normpath(os.path.join(HERE, '..', '..', '..', 'Elsevier version'))
sys.path.insert(0, CODE)
os.environ.setdefault('MPLBACKEND', 'Agg')

import main_alg1

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams.update({'font.size': 30, 'axes.labelsize': 32,
                     'axes.titlesize': 30, 'xtick.labelsize': 28,
                     'ytick.labelsize': 28, 'legend.fontsize': 20})

fig, axes = plt.subplots(1, 2, figsize=(24, 9), dpi=200)

# (a) low-RTT observation with bounds: Gamma seed 2007, alpha=2, window 96
tmp = tempfile.mkdtemp(prefix='ga_')
old = os.getcwd()
try:
    os.chdir(tmp)
    r = main_alg1.run_algorithm1(
        duration=200, window_size=96, alpha=2.0,
        data_file=os.path.join(RES, 'exp1', 'data', 'alg1_gamma_seed2007.txt'))
    t = r['times']
    ref = r['theta_true'][0]
    ax = axes[0]
    ax.fill_between(t, (r['z_theta'] - r['U_theta'] - ref) * 1e6,
                    (r['z_theta'] + r['U_theta'] - ref) * 1e6,
                    color='#9bd3a8', alpha=0.35, label='Empirical envelope')
    ax.plot(t, (r['theta_true'] - ref) * 1e6, color='black', lw=2.2,
            label='True offset')
    ax.plot(t, (r['z_theta'] - ref) * 1e6, color='#1f77b4', lw=1.6,
            label='Alg. 1 estimate')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Offset (µs)')
    ax.set_title('(a) Low-RTT observation with empirical scales')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', frameon=False, fontsize=20)
finally:
    os.chdir(old)
    shutil.rmtree(tmp, ignore_errors=True)

# (b) short burst offset errors: Gamma seed 2000
f = np.load(os.path.join(RES, 'burst_example.npz'), allow_pickle=True)
t = f['t_pub']
for key, color, label in (('mean', '#1f77b4', 'Mean'),
                          ('alg2', '#d62728', 'Alg. 2 (proposed)'),
                          ('r3srkf', '#9467bd', 'R3SRKF'),
                          ('kf_alg1', '#8c564b', 'KF (Alg. 1)')):
    axes[1].plot(t, (f[f'{key}_off'] - f['true_off']) * 1e6,
                 color=color, lw=1.8, label=label)
axes[1].set_xlabel('Publication time (s)')
axes[1].set_ylabel('Offset error (µs)')
axes[1].set_title('(b) Short unilateral bursts')
axes[1].grid(True, alpha=0.3)
axes[1].legend(loc='upper right', frameon=False, fontsize=20)
# shade bursts
for start, length, _ in f['schedule']:
    axes[1].axvspan(start, start + length, color='0.75', alpha=0.25, lw=0)
fig.tight_layout()
os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, 'graphical_abstract.png'), dpi=200,
            facecolor='white', transparent=False)
plt.close(fig)
print('wrote', os.path.join(OUT, 'graphical_abstract.png'))
