import run_kf
import run_smf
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
    # 仿真时长与展示窗口（默认沿用原设置 500 s / 300-400 s，可用环境变量覆盖）
    duration = int(float(os.environ.get('DURATION', 500)))
    t_start = float(os.environ.get('T_START', 300))
    t_end = float(os.environ.get('T_END', 400))
    # SMF 的数值设置（可用环境变量覆盖，默认即论文采用的设置）
    smf_kw = dict(
        state_scale=float(os.environ.get('SMF_STATE_SCALE', 1e6)),
        center_offset=os.environ.get('SMF_CENTER', '1') == '1',
        p0_mode=os.environ.get('SMF_P0', 'obs'),
        u_scale=float(os.environ.get('SMF_U_SCALE', 1.0)),
        r_scale=float(os.environ.get('SMF_R_SCALE', 1.0)),
    )
    if os.environ.get('SMF_CF', '0') != '1':
        # SDP 版（历史设置）；闭式版会覆盖下面所有量，故不必再跑一次 SDP
        t_axis, X_true, xhat_theta, xhat_gamma = run_smf.run_smf(
                duration=duration, sigma_eta=5e-7,
                up_propagation=1e-5, down_propagation=1e-5,
                delta_t=1/32, solver="SCS", verbose=False,
                start_time=t_start, end_time=t_end, plot=False, **smf_kw)
    t_axis_kf, xhat_offset_kf, xhat_skew_kf = run_kf.run_kf(duration=duration, sigma_eta=5e-7,
            up_propagation=1e-5, down_propagation=1e-5,
            delta_t=1/32, start_time=t_start, end_time=t_end, plot=False)

    if os.environ.get('SMF_CF', '0') == '1':
        # 闭式椭球集员递推（标准 SMF 更新），替代 SDP 版
        import run_smf_cf
        cf = run_smf_cf.run_smf_cf(
            duration=duration,
            q_val=float(os.environ.get('CF_QTH', 4e-12)),
            q_gamma=float(os.environ.get('CF_QG', 1e-16)),
            r_factor=float(os.environ.get('CF_RF', 2.0)),
            window_size=int(os.environ.get('CF_WIN', 96)))
        _t = cf['times']
        _mask = (_t >= t_start) & (_t <= t_end)
        t_axis = _t[_mask]
        X_true = cf['X_true'][_mask]
        xhat_theta = cf['xhat'][_mask, 0]
        xhat_gamma = cf['xhat'][_mask, 1]


    # ---------- 提取真实 offset（假定在 X_true 的第 0 列） ----------
    X_true = np.asarray(X_true)
    if X_true.ndim == 1:
        true_offset_series = X_true
    else:
        true_offset_series = X_true[:, 0]   # 若 offset 在其它列，请修改索引

    # 时间轴数组
    t_axis = np.asarray(t_axis)
    t_axis_kf = np.asarray(t_axis_kf)

    # ---------- 对齐时间轴：以更细的 t_axis（SMF）为参考，截取交集区间 ----------
    t_min = max(t_axis.min(), t_axis_kf.min())
    t_max = min(t_axis.max(), t_axis_kf.max())
    if t_min >= t_max:
        raise ValueError("两算法返回的时间区间无交集，请检查 start_time/end_time 与 delta_t 设置。")

    mask_ref = (t_axis >= t_min) & (t_axis <= t_max)
    t_ref = t_axis[mask_ref]
    true_offset_ref = true_offset_series[mask_ref]

    # 插值 KF 到参考时间轴
    xhat_offset_kf = np.asarray(xhat_offset_kf)
    xhat_offset_kf -= 0
    if len(t_axis_kf) != len(xhat_offset_kf):
        raise ValueError("run_kf 返回的时间轴与估计长度不匹配。")
    sort_idx_kf = np.argsort(t_axis_kf)
    t_kf_sorted = t_axis_kf[sort_idx_kf]
    xhat_kf_sorted = xhat_offset_kf[sort_idx_kf]
    xhat_kf_on_ref = np.interp(t_ref, t_kf_sorted, xhat_kf_sorted)

    # SMF 的估计对齐到 t_ref（若长度不匹配则插值）
    xhat_theta = np.asarray(xhat_theta)
    if len(t_axis) != len(xhat_theta):
        sort_idx_smf = np.argsort(t_axis)
        t_smf_sorted = t_axis[sort_idx_smf]
        xhat_smf_sorted = xhat_theta[sort_idx_smf]
        xhat_smf_on_ref = np.interp(t_ref, t_smf_sorted, xhat_smf_sorted)
    else:
        xhat_smf_on_ref = xhat_theta[mask_ref]

    # ---------- 计算绝对误差（absolute error） ----------
    err_smf = np.abs(xhat_smf_on_ref - true_offset_ref)
    err_kf  = np.abs(xhat_kf_on_ref - true_offset_ref)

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

    # ========== 下采样 KF 到 1 Hz，与 SMF 的逐秒估计对齐绘图 ==========
    # KF 以 32 Hz 运行（与 SMF 同报文预算，每步消费 1 个报文），
    # 而 SMF 每秒聚合 32 个报文输出 1 个估计。为公平绘图，取 KF
    # 每秒末（每 32 步）的估计，与 SMF 的 1 Hz 输出对齐。
    kf_step = 32
    t_axis_kf_1hz = np.asarray(t_axis_kf)[::kf_step]
    xhat_offset_kf_1hz = np.asarray(xhat_offset_kf)[::kf_step]
    xhat_skew_kf_1hz = np.asarray(xhat_skew_kf)[::kf_step]
    # ========== 下采样结束 ==========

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