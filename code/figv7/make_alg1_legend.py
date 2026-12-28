"""Clean one-row legend strip for the Algorithm-1 figure.

The plotting script's original legend strip can clip the last label when the
font size is changed; this standalone strip uses bbox_inches='tight' and the
same labels/colors as the four Algorithm-1 panels.
"""
import os
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FIG_SAVE_DIR = os.environ.get('FIG_SAVE_DIR', '.')
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

fig = plt.figure(figsize=(30, 1.2), dpi=120)
fig.patch.set_facecolor('white')
ax = fig.add_axes([0, 0, 1, 1])
ax.set_axis_off()
handles = [
    Line2D([0], [0], color='black', lw=2.0, ls='-'),
    Line2D([0], [0], color='black', lw=2.0, ls='-'),
    Line2D([0], [0], color='blue', lw=2.0, ls='-'),
    Line2D([0], [0], color='green', lw=1.8, ls='--'),
    Line2D([0], [0], color='red', lw=1.8, ls='--'),
]
labels = ['True offset', 'True skew', 'Alg. 1 estimate', 'Upper envelope', 'Lower envelope']
ax.legend(handles, labels, loc='center', ncol=5, frameon=False, fontsize=25,
          handlelength=1.5, columnspacing=2.2, handletextpad=0.8, borderpad=0.0)
fig.savefig(os.path.join(FIG_SAVE_DIR, 'alg1_legend.png'), dpi=120,
            bbox_inches='tight', pad_inches=0.02, facecolor='white',
            transparent=False)
plt.close(fig)
