"""Algorithm 1（Low-RTT 滑动窗口观测）单独运行 / 出图 / 覆盖率统计。

本脚本只运行 Algorithm 1，不涉及集员滤波、不涉及 SDP，几秒钟即可跑完。

尺度约定（重要）
----------------
令
    U_raw = (RTT_min - RTT_win) + delta_hat        # generate_ntp_data 的输出
    U     = ALPHA * U_raw                          # 本脚本使用的上下界
ALPHA 即论文里写的尺度因子：
  * ALPHA = 1（默认）：U = (RTT_min - RTT_win) + delta_hat，
    与旧仿真代码 feed 给滤波器的界完全一致，即"在推导值 (RTT-Df)/2 之上
    再取 2 倍安全系数"的口径；
  * ALPHA = 2：界再放宽一倍。
在 SMF 中 R 随 alpha^2 变化（R <- alpha_R R，alpha_R = ALPHA^2）。

用途（对应第二轮审稿意见）
  * #20  图 2 画 Algorithm 1 自己的观测量与它自己的上下界（不再是 SMF 估计与椭球），
         图例改为 "Alg. 1 estimate"，offset/skew 真值线分别命名；
         绘图版式与 run_smf.py / main_smf.py 保持一致（2 倍字号、共享图例条）。
  * #21  Algorithm 1 的覆盖率用它的真实口径重算：|z_theta - theta_true| <= U_theta。
  * #12  U_theta <= 0 会使 R 奇异，这里统计实际出现次数。
  * #07  给出 U 乘以尺度因子的覆盖率敏感性（无额外计算量）。

用法：
    python generate_random_new.py      # 生成长度 6400 (=200 s @32 Hz) 的 random_sync_data.txt
    python main_alg1.py                # 出图 + 覆盖率

可选环境变量：
    FIG_TAG      图片与结果文件后缀：normal / gamma / laplace / allnoise（默认 laplace）
    FIG_SAVE_DIR 输出目录（默认当前目录）
    SHOW_START / SHOW_END  出图显示窗口（秒，默认全程 0~duration，与 main_smf.py 一致）
    ALPHA        界尺度因子（默认 1.0）
"""

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from generate_ntp_data import generate_ntp_data

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ---------------- 出图参数（与 run_smf.py / main_smf.py 一致） ----------------
FIG_DPI = 120
FIG_SIZE_2ROW = (14, 9)
FIG_PRINT_WIDTH = 1.75
FIG_SAVE = True
FIG_TAG = os.environ.get('FIG_TAG', 'laplace')
FIG_SAVE_DIR = os.environ.get('FIG_SAVE_DIR', '.')

# 字号：约为 run_smf.py 原始设定（13/14/15/12/12/10.5）的 2 倍，
# 与 main_smf.py、main.py 出图的字号一致，缩到 0.5\columnwidth 后仍可读（#20）。
plt.rcParams['font.size'] = 46
plt.rcParams['axes.labelsize'] = 46
plt.rcParams['axes.titlesize'] = 36
plt.rcParams['xtick.labelsize'] = 38
plt.rcParams['ytick.labelsize'] = 38
plt.rcParams['legend.fontsize'] = 46

# 显示窗口（秒）：与 main_smf.py 一样画全程 0 ~ duration，
# 这样每秒一个观测点的密度与旧图完全一致（skew 的抖动看起来才和原来一样剧烈）。
SHOW_START = float(os.environ.get('SHOW_START', 0.0))
SHOW_END = float(os.environ.get('SHOW_END', float('inf')))

# 界尺度因子，见文件头说明
ALPHA = float(os.environ.get('ALPHA', os.environ.get('KAPPA', 1.0)))


def _out_path(name):
    return os.path.abspath(os.path.join(FIG_SAVE_DIR, name))


def _flatten_png(path):
    """把带 alpha 通道的 png 压成纯白底 RGB，避免显示成"灰白格子"。"""
    try:
        from PIL import Image
    except ImportError:
        return
    with Image.open(path) as src:
        if src.mode not in ('RGBA', 'LA', 'P'):
            return
        im = src.convert('RGBA')
    bg = Image.new('RGB', im.size, 'white')
    bg.paste(im, mask=im.split()[-1])
    bg.save(path)


def _save_fig(fig, name):
    path = _out_path(name)
    fig.savefig(path, dpi=FIG_DPI, facecolor='white', transparent=False)
    _flatten_png(path)
    print(f"[图] 已保存: {path}")


def _finish_axes(ax):
    ax.grid(True, alpha=0.5)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))


def _save_legend_strip(axes, filename, ref_width=None, fontsize=None):
    """把图例单独导出成"一行展开"的小图（与 main_smf.py 相同做法）。"""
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
    preferred = ['True offset', 'True skew', 'Alg. 1 estimate', 'SMF estimate',
                 'KF estimate', 'Upper bound', 'Lower bound']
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

    rec_w = (ext.width + 2 * pad) * FIG_PRINT_WIDTH / ref_width
    print(f"    建议插入宽度 {rec_w:.2f} in "
          f"(约 {rec_w / 3.5:.2f}\\columnwidth)，此时图例字号与子图一致")


def _coverage(err, bound):
    """覆盖率：|err| <= bound 的比例（含等号），只统计有限值。"""
    err = np.asarray(err, float)
    bound = np.asarray(bound, float)
    ok = np.isfinite(err) & np.isfinite(bound)
    n = int(np.count_nonzero(ok))
    if n == 0:
        return float('nan'), 0
    hit = int(np.count_nonzero(np.abs(err[ok]) <= bound[ok]))
    return 100.0 * hit / n, n


def run_algorithm1(duration=None, delta_t=1 / 32, window_size=20,
                   alpha=None, data_file='random_sync_data.txt'):
    """运行 Algorithm 1，返回逐秒观测量、界、真值与覆盖率。

    duration=None 时由 data_file 的行数推断（6400 行 @32 Hz -> 200 s）。
    注意：generate_ntp_data 固定从当前目录的 random_sync_data.txt 读数据，
    因此若 data_file 不是这个名字，会先把它复制过来。
    """
    alpha = ALPHA if alpha is None else float(alpha)
    if os.path.abspath(data_file) != os.path.abspath('random_sync_data.txt'):
        import shutil
        shutil.copyfile(data_file, 'random_sync_data.txt')
    raw = np.loadtxt(data_file, delimiter='\t')
    n_samples = raw.shape[0]
    if duration is None:
        duration = int(round(n_samples * delta_t))

    (times_out, offsets, offset_bounds, skews, skew_bounds,
     true_offsets, true_skew) = generate_ntp_data(
        duration=duration,
        up_propagation=1e-5,
        down_propagation=1e-5,
        delta_t=delta_t,
        window_size=window_size,
    )

    t = np.asarray(times_out, float)
    z_theta = np.asarray(offsets, float)
    z_gamma = np.asarray(skews, float)
    U_theta_raw = np.asarray(offset_bounds, float)
    U_gamma_raw = np.asarray(skew_bounds, float)
    U_theta = alpha * U_theta_raw
    U_gamma = alpha * U_gamma_raw
    theta_true = np.asarray(true_offsets, float)

    # 真值 skew 必须插值到观测时刻；generate_ntp_data 返回的是 32 Hz 原始序列
    # （索引 i 对应主时钟时刻 1.0 + i*delta_t）。
    true_skew_times = 1.0 + np.arange(len(true_skew)) * delta_t
    gamma_true = np.interp(t, true_skew_times, np.asarray(true_skew, float))

    cov_theta, n_theta = _coverage(z_theta - theta_true, U_theta)
    cov_gamma, n_gamma = _coverage(z_gamma - gamma_true, U_gamma)

    return {
        'duration': duration,
        'n_samples': n_samples,
        'times': t,
        'z_theta': z_theta, 'U_theta': U_theta, 'U_theta_raw': U_theta_raw,
        'z_gamma': z_gamma, 'U_gamma': U_gamma, 'U_gamma_raw': U_gamma_raw,
        'theta_true': theta_true, 'gamma_true': gamma_true,
        'coverage_theta': cov_theta, 'coverage_gamma': cov_gamma,
        'n_theta': n_theta, 'n_gamma': n_gamma,
        'alpha': alpha,
    }


def main_alg1(alpha=None):
    res = run_algorithm1(alpha=alpha)
    alpha = res['alpha']
    t = res['times']
    z_theta, U_theta = res['z_theta'], res['U_theta']
    z_gamma, U_gamma = res['z_gamma'], res['U_gamma']
    theta_true, gamma_true = res['theta_true'], res['gamma_true']

    print(f"数据: {res['n_samples']} 个样本 = {res['duration']} s")
    print(f"有效输出: {len(t)} 秒（跳过 {res['duration'] - len(t)} 秒：窗口未满或无合格样本）")
    print(f"尺度: alpha = {alpha:g}（U = alpha * [(RTT_min-RTT_win)+delta_hat]，"
          f"等价于 R <- {alpha ** 2:g} R）")

    err_theta = z_theta - theta_true
    err_gamma = z_gamma - gamma_true

    # 边界诊断（对应审稿意见 #12：U = 0 会让 R 奇异）
    n_zero_theta = int(np.count_nonzero(res['U_theta_raw'] <= 0))
    n_zero_gamma = int(np.count_nonzero(res['U_gamma_raw'] <= 0))
    n_neg_raw = int(np.count_nonzero(res['U_theta_raw'] < 0))

    valid = np.isfinite(err_theta) & np.isfinite(U_theta)
    mean_abs_theta = float(np.mean(np.abs(err_theta[valid])))
    mean_bound_theta = float(np.mean(np.abs(U_theta[valid])))
    valid_g = np.isfinite(err_gamma) & np.isfinite(U_gamma)
    mean_abs_gamma = float(np.mean(np.abs(err_gamma[valid_g])))
    mean_bound_gamma = float(np.mean(np.abs(U_gamma[valid_g])))

    print("\n===== Algorithm 1 输出与经验覆盖率 =====")
    print(f"边界诊断: U_theta<=0 的步数 {n_zero_theta}/{len(t)}"
          f"（其中原值为负 {n_neg_raw} 步）; U_gamma<=0 的步数 {n_zero_gamma}/{len(t)}")
    print(f"offset 覆盖率: {res['coverage_theta']:6.2f}%  ({res['n_theta']} 个样本)")
    print(f"skew   覆盖率: {res['coverage_gamma']:6.2f}%  ({res['n_gamma']} 个样本)")
    print(f"offset 平均 |误差| {mean_abs_theta:.3e} s，平均界宽 {mean_bound_theta:.3e} s，"
          f"界/误差 = {mean_bound_theta / mean_abs_theta:.2f}x")
    print(f"skew   平均 |误差| {mean_abs_gamma:.3e} s/s，平均界宽 "
          f"{mean_bound_gamma:.3e} s/s，界/误差 = {mean_bound_gamma / mean_abs_gamma:.2f}x")

    print("\n----- 尺度敏感性：U <- alpha * U_raw -----")
    print("  alpha | R 缩放 alpha^2 | offset 覆盖 | skew 覆盖")
    for a in (0.5, 1.0, 2.0):
        c_t, _ = _coverage(err_theta, a * res['U_theta_raw'])
        c_g, _ = _coverage(err_gamma, a * res['U_gamma_raw'])
        print(f"  {a:5.1f} |      {a ** 2:6.2f}      |  {c_t:6.2f}%   |  {c_g:6.2f}%")

    # 逐秒结果落盘（此前实验只存了输入数据）
    result = np.column_stack([t, z_theta, U_theta, z_gamma, U_gamma,
                              theta_true, gamma_true])
    result_path = _out_path(f'alg1_{FIG_TAG}_result.txt')
    header = ('time_s\tz_theta\tU_theta\tz_gamma\tU_gamma\ttheta_true\tgamma_true')
    np.savetxt(result_path, result, fmt='%.12e', delimiter='\t',
               header=header, comments='')
    print(f"\n[数据] 逐秒结果已保存: {result_path}")

    # ---------------- 出图 ----------------
    sel = np.isfinite(t) & (t >= SHOW_START) & (t <= SHOW_END)
    if np.count_nonzero(sel) < 2:
        raise ValueError(f"显示窗口 {SHOW_START}~{SHOW_END} s 内没有足够的输出点，"
                         f"可用区间为 {np.nanmin(t):.1f}~{np.nanmax(t):.1f} s")

    offset_ref = theta_true[sel][0]

    fig, axes = plt.subplots(2, 1, figsize=FIG_SIZE_2ROW, sharex=True, dpi=FIG_DPI)

    axes[0].plot(t[sel], (theta_true[sel] - offset_ref) * 1e6, 'k-', lw=2,
                 label='True offset')
    axes[0].plot(t[sel], (z_theta[sel] - offset_ref) * 1e6, 'b-', lw=1.8,
                 label='Alg. 1 estimate')
    axes[0].plot(t[sel], (z_theta[sel] + U_theta[sel] - offset_ref) * 1e6,
                 'g--', lw=1.4, label='Upper bound')
    axes[0].plot(t[sel], (z_theta[sel] - U_theta[sel] - offset_ref) * 1e6,
                 'r--', lw=1.4, label='Lower bound')
    axes[0].set_ylabel('Offset (µs)')
    axes[0].set_title('Clock offset estimation')
    axes[0].set_xlabel('Time (s)')
    axes[0].tick_params(axis='x', labelbottom=True)
    _finish_axes(axes[0])

    axes[1].plot(t[sel], gamma_true[sel] * 1e6, 'k-', lw=2, label='True skew')
    axes[1].plot(t[sel], z_gamma[sel] * 1e6, 'b-', lw=1.8, label='Alg. 1 estimate')
    axes[1].plot(t[sel], (z_gamma[sel] + U_gamma[sel]) * 1e6, 'g--', lw=1.4,
                 label='Upper bound')
    axes[1].plot(t[sel], (z_gamma[sel] - U_gamma[sel]) * 1e6, 'r--', lw=1.4,
                 label='Lower bound')
    axes[1].set_ylabel('Skew (ppm)')
    axes[1].set_title('Clock skew estimation')
    axes[1].set_xlabel('Time (s)')
    _finish_axes(axes[1])

    fig.subplots_adjust(left=0.165, right=0.98, top=0.86, bottom=0.19, hspace=1.00)
    if FIG_SAVE:
        _save_fig(fig, f'alg1_{FIG_TAG}_offset.png')
        _save_legend_strip([axes[0], axes[1]], 'alg1_legend.png')
    plt.show()
    return res


if __name__ == "__main__":
    main_alg1()
