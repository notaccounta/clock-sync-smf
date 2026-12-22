import run_kf
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

import os

from matplotlib.ticker import MaxNLocator

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ---------------- 出图参数（只影响图片，不影响算法与数据） ----------------
# 画布尺寸与长宽比保持原始设定（两行图 14x9，CDF 10x6），只把字号整体放大约 2 倍，
# 这样缩到 0.5\columnwidth 插入论文后文字才看得清，而线宽/整体比例与原来一致。
# 图例不画在图内，单独导出“一行展开”的小图（alg2_diff_legend.png 等，纯白底、紧贴内容）。
FIG_DPI = 120                  # 与原始出图一致（14x9 -> 1680x1080 px）
FIG_SIZE_2ROW = (14, 9)        # 上下两行子图的画布尺寸（英寸，保持原始长宽比）
FIG_SIZE_1ROW = (10, 6)        # 单行（CDF）的画布尺寸（英寸，保持原始长宽比）
FIG_SAVE = True                # 是否保存为 png（论文插图用）
FIG_TAG = os.environ.get('FIG_TAG', 'laplace')  # 噪声类型：normal/gamma/laplace/allnoise
FIG_SAVE_DIR = os.environ.get('FIG_SAVE_DIR', '.')  # 图片输出目录（默认当前目录）
FIG_PRINT_WIDTH = 1.75         # 每张子图在论文里的实际打印宽度（0.5\columnwidth ≈ 1.75 in）

# 字号：整体约为原始设定（13/14/15/12/12/10.5）的 2~2.1 倍
plt.rcParams['font.size'] = 46
plt.rcParams['axes.labelsize'] = 46
plt.rcParams['axes.titlesize'] = 36
plt.rcParams['xtick.labelsize'] = 38
plt.rcParams['ytick.labelsize'] = 38
plt.rcParams['legend.fontsize'] = 46


def _out_path(name):
    return os.path.abspath(os.path.join(FIG_SAVE_DIR, name))


def _flatten_png(path):
    """把带 alpha 通道的 png 压成纯白底的 RGB，避免看图软件把透明显示成"灰白格子"。"""
    try:
        from PIL import Image
    except ImportError:
        return
    with Image.open(path) as src:
        if src.mode not in ('RGBA', 'LA', 'P'):
            return
        im = src.convert('RGBA')          # convert 会立即读入内存，随后即可关闭文件
    bg = Image.new('RGB', im.size, 'white')
    bg.paste(im, mask=im.split()[-1])
    bg.save(path)


def _save_fig(fig, name):
    path = _out_path(name)
    fig.savefig(path, dpi=FIG_DPI, facecolor='white', transparent=False)
    _flatten_png(path)
    print(f"[图] 已保存: {path}")


def _finish_axes(ax):
    """统一收尾：网格 + 刻度稀疏化（图例单独出图，见 _save_legend_strip）。"""
    ax.grid(True, alpha=0.5)
    # 字号放大后刻度不能太密，否则窄图里会挤成一团
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))


def _save_legend_strip(axes, filename, ref_width=None, fontsize=None):
    """把图例单独导出成“一行展开”的小图（纯白底，画布紧贴内容、四周无多余留白）。

    画布宽度 = 图例内容的真实宽度；函数会打印“建议插入宽度”，按该宽度插进论文，
    图例字号就与子图里的文字完全一致。ref_width 为生成该子图时的画布宽度。
    """
    fontsize = plt.rcParams['legend.fontsize'] if fontsize is None else fontsize
    ref_width = FIG_SIZE_2ROW[0] if ref_width is None else ref_width
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l.startswith('_') or l in labels:
                continue
            handles.append(h)
            labels.append(l)
    if not handles:
        return
    preferred = ['True offset', 'True skew', 'SMF estimate', 'KF estimate',
                 'Upper bound', 'Lower bound']
    rank = {name: i for i, name in enumerate(preferred)}
    order = sorted(range(len(labels)), key=lambda i: (rank.get(labels[i], 99), i))
    handles = [handles[i] for i in order]
    labels = [labels[i] for i in order]

    fig = plt.figure(figsize=(24, 1.2), dpi=FIG_DPI)
    fig.patch.set_facecolor('white')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    leg = ax.legend(handles, labels, loc='center', ncol=len(labels), frameon=False,
                    fontsize=fontsize, handlelength=1.5, columnspacing=2.2,
                    handletextpad=0.8, borderaxespad=0.0, borderpad=0.0)
    fig.canvas.draw()
    ext = leg.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    pad = 0.02
    fig.set_size_inches(ext.width + 2 * pad, ext.height + 2 * pad)
    _save_fig(fig, filename)
    plt.close(fig)

    # 反算“插入论文时的宽度”：按此宽度插图例，字号与子图文字一致
    rec_w = (ext.width + 2 * pad) * FIG_PRINT_WIDTH / ref_width
    print(f"    建议插入宽度 {rec_w:.2f} in "
          f"(约 {rec_w / 3.5:.2f}\\columnwidth)，此时图例字号与子图一致")


def main():
    # V8: common-publication-time evaluation.  The observation of a second
    # refers to t_k (the minimum-RTT packet) and is published at
    # t_pub = floor(t_k) + 1.  The SMF state at t_k is propagated to t_pub;
    # the baseline is read at the last packet before t_pub.  This is the same
    # protocol as Table II of the manuscript.
    duration = int(float(os.environ.get('DURATION', 200)))
    t_start = float(os.environ.get('T_START', 111))
    t_end = float(os.environ.get('T_END', 200))
    if os.environ.get('SMF_CF', '0') != '1':
        raise SystemExit('The V8 figure pipeline evaluates the closed-form SMF; set SMF_CF=1.')
    import run_smf_cf
    cf = run_smf_cf.run_smf_cf(
        duration=duration,
        q_val=float(os.environ.get('CF_QTH', 4e-12)),
        q_gamma=float(os.environ.get('CF_QG', 1e-16)),
        r_factor=float(os.environ.get('CF_RF', 2.0)),
        window_size=int(os.environ.get('CF_WIN', 96)))
    kf = run_kf.run_kf(duration=duration, sigma_eta=2e-7, delta_t=1/32,
                       start_time=0, end_time=duration, plot=False,
                       return_full=True)
    t_k = cf['times']
    t_pub = np.floor(t_k + 1e-9) + 1.0
    delta = t_pub - t_k
    xhat_theta_all = cf['xhat'][:, 0] + delta * cf['xhat'][:, 1]
    xhat_gamma_all = cf['xhat'][:, 1]
    true_off_all = np.interp(t_pub, kf['record_master'], kf['true_offset'])
    true_sk_all = np.interp(t_pub, kf['record_master'], kf['true_skew'])
    idx = np.clip(np.round((t_pub - 1.0) / (1 / 32)).astype(int) - 1,
                  0, kf['n_steps'] - 1)
    kf_off_all = kf['x_est'][idx, 0]
    kf_sk_all = kf['x_est'][idx, 1]
    mask = (t_pub >= t_start) & (t_pub <= t_end)
    t_axis = t_pub[mask]
    X_true = np.column_stack([true_off_all[mask], true_sk_all[mask]])
    xhat_theta = xhat_theta_all[mask]
    xhat_gamma = xhat_gamma_all[mask]
    t_axis_kf_1hz = t_axis.copy()
    xhat_offset_kf_1hz = kf_off_all[mask]
    xhat_skew_kf_1hz = kf_sk_all[mask]


    # ---------- absolute offset error at the common publication times ----------
    true_offset_ref = X_true[:, 0]
    err_smf = np.abs(xhat_theta - true_offset_ref)
    err_kf = np.abs(xhat_offset_kf_1hz - true_offset_ref)

    # ---------- 使用 KDE 估计 PDF 并积分得到平滑 CDF ----------
    # 构造公共横坐标网格（从 0 到两组误差的最大值）
    max_err = max(err_smf.max() if len(err_smf)>0 else 0, err_kf.max() if len(err_kf)>0 else 0)
    if max_err <= 0:
        # 若误差全为 0，则绘制两条在 0 处跳跃到 1 的 CDF
        x_grid = np.linspace(0.0, 1e-12, 200)
        cdf_smf = np.ones_like(x_grid)
        cdf_kf = np.ones_like(x_grid)
    else:
        x_grid = np.linspace(0.0, max_err, 1000)

        # KDE for SMF
        if len(err_smf) > 1:
            kde_smf = gaussian_kde(err_smf)
            pdf_smf = kde_smf(x_grid)
        else:
            # 若样本过少，用简单的离散近似
            pdf_smf = np.zeros_like(x_grid)
            if len(err_smf) == 1:
                idx = np.argmin(np.abs(x_grid - err_smf[0]))
                pdf_smf[idx] = 1.0

        # KDE for KF
        if len(err_kf) > 1:
            kde_kf = gaussian_kde(err_kf)
            pdf_kf = kde_kf(x_grid)
        else:
            pdf_kf = np.zeros_like(x_grid)
            if len(err_kf) == 1:
                idx = np.argmin(np.abs(x_grid - err_kf[0]))
                pdf_kf[idx] = 1.0

        # 数值积分得到 CDF（累加并归一化）
        dx = x_grid[1] - x_grid[0]
        cdf_smf = np.cumsum(pdf_smf) * dx
        cdf_kf  = np.cumsum(pdf_kf)  * dx
        # 归一化（防止数值误差）
        if cdf_smf[-1] > 0:
            cdf_smf = cdf_smf / cdf_smf[-1]
        if cdf_kf[-1] > 0:
            cdf_kf = cdf_kf / cdf_kf[-1]

    # ---------- 绘图：仅输出平滑的绝对误差 CDF（图例单独出图） ----------
    fig, ax = plt.subplots(figsize=FIG_SIZE_1ROW, dpi=FIG_DPI)
    # 横轴换算成 µs，去掉 "1e-6" 的偏移标注
    # 配色与跟踪对比图保持一致：橙 = SMF，绿 = KF（跟踪图里 SMF 是第 2 条线、KF 是第 3 条线）
    ax.plot(x_grid * 1e6, cdf_smf, label='SMF', linewidth=2, color='#ff7f0e')
    ax.plot(x_grid * 1e6, cdf_kf, label='KF', linewidth=2, color='#2ca02c')
    ax.set_xlabel('Absolute offset error (µs)')
    ax.set_ylabel('CDF')
    ax.set_ylim(-0.03, 1.05)
    ax.grid(True, alpha=0.5)
    fig.subplots_adjust(left=0.20, right=0.975, top=0.94, bottom=0.26)
    if FIG_SAVE:
        _save_fig(fig, f'alg2_{FIG_TAG}_cdf.png')
        # 图例单独出图；CDF 子图的画布宽度是 FIG_SIZE_1ROW，故传入 ref_width 以正确换算字号
        _save_legend_strip([ax], 'alg2_cdf_legend.png', ref_width=FIG_SIZE_1ROW[0])
    plt.show()

    # Plot comparison
    fig, axes = plt.subplots(2, 1, figsize=FIG_SIZE_2ROW, sharex=True, dpi=FIG_DPI)
    # offset 以“相对首个真实值的偏差”显示：绝对 offset 含有 0.5 s 量级的固定初值，
    # 直接画既会把 µs 级的跟踪细节压扁，又会引入 "+5e5" 这类偏移标注挤在轴上方。
    offset_ref = X_true[0, 0]
    axes[0].plot(t_axis, (X_true[:, 0] - offset_ref) * 1e6, label='True offset', linewidth=2)
    axes[0].plot(t_axis, (xhat_theta - offset_ref) * 1e6, label='SMF estimate', linewidth=1.8)
    axes[0].plot(t_axis_kf_1hz, (xhat_offset_kf_1hz - offset_ref) * 1e6,
                 label='KF estimate', linewidth=1.8)
    # 轴标签必须短：字号放大后过长的纵轴标签会超出面板高度、与上/下子图重合
    axes[0].set_ylabel('Offset (µs)')
    axes[0].set_title('Offset comparison')
    axes[0].set_xlabel('Time (s)')
    _finish_axes(axes[0])

    axes[1].plot(t_axis, X_true[:, 1] * 1e6, label='True skew', linewidth=2)
    axes[1].plot(t_axis, xhat_gamma * 1e6, label='SMF estimate', linewidth=1.8)
    axes[1].plot(t_axis_kf_1hz, xhat_skew_kf_1hz * 1e6, label='KF estimate', linewidth=1.8)
    axes[1].set_ylabel('Skew (ppm)')
    axes[1].set_xlabel('Time (s)')
    axes[1].set_title('Skew comparison')
    _finish_axes(axes[1])

    fig.subplots_adjust(left=0.165, right=0.98, top=0.86, bottom=0.19, hspace=1.00)
    if FIG_SAVE:
        _save_fig(fig, f'alg2_{FIG_TAG}_diff.png')
        _save_legend_strip([axes[0], axes[1]], 'alg2_diff_legend.png')
    plt.show()

if __name__ == "__main__":
    main()