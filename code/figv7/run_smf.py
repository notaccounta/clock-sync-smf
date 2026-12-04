import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
from set_membership_filter import SMFUnconstrainedDocExact, symmetrize
from generate_ntp_data import generate_ntp_data

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 13
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 15
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 10.5

def run_smf(duration=100, sigma_eta=1e-7,
            up_propagation=1e-5, down_propagation=1e-5,
            delta_t=1/32, solver="SCS", verbose=False,
            start_time=0, end_time=100,
            u_scale=1.0, r_scale=1.0, p0_mode='legacy', p0_diag=None,
            state_scale=1.0, sigma_w=None, sigma_v=None, center_offset=False, q_val=1e-14, p0_scale=1.0, g_mode='free', r_shape=1.0, update_mode='sdp', init_avg=1,
            plot=True, return_full=False):
    """集员滤波（Algorithm 2）。

    新增（默认值保持原有行为不变）：
        u_scale : 观测噪声界 U 的尺度因子（论文中的 alpha），R ∝ (u_scale*U)^2
        r_scale : 直接乘在 R 上的系数（论文式(28) 的 R = 2 diag(U^2) 取 2；
                  旧代码为 1）
        p0_mode : 'legacy' -> P0 = 1e-18 I（旧行为）
                  'obs'    -> P0 = diag(U_theta,0^2, U_gamma,0^2)（与首步误差匹配）
                  'given'  -> 使用 p0_diag
        plot    : False 时不出图（批处理用）
        return_full : True 时返回包含全部时间序列与计时信息的字典
    """

    # 1) 生成数据
    times_out, offsets, offset_bounds, skews, skew_bounds, true_offsets, true_skew = generate_ntp_data(
        duration=duration,
        sigma_eta=sigma_eta,
        up_propagation=up_propagation,
        down_propagation=down_propagation,
        delta_t=delta_t
    )

    T = len(times_out)
    Z_raw = np.column_stack([offsets, skews])       # 观测（绝对量）
    # 真值 skew 必须插值到观测时刻（generate_ntp_data 返回的是 32 Hz 原始序列）
    _true_skew_times = 1.0 + np.arange(len(true_skew)) * delta_t
    _true_skew_at_obs = np.interp(np.asarray(times_out, float),
                                  _true_skew_times, np.asarray(true_skew, float))
    X_true = np.column_stack([true_offsets[:T], _true_skew_at_obs])  # 真实状态

    # 中心化：offset 相差一个常数 r0 是模型的严格对称（A[r0;0]=[r0;0]），
    # 因此可以先减去首观测的 offset（约 0.5 s），使状态量级降到 1e-6 量级。
    r0 = float(Z_raw[0, 0]) if center_offset else 0.0
    Z = Z_raw - np.array([r0, 0.0])

    # 2) 构建时变系统矩阵 A_k
    A_list = []
    for k in range(T-1):
        dt_k = times_out[k+1] - times_out[k]
        A_k = np.array([[1.0, dt_k],
                        [0.0, 1.0]])
        A_list.append(A_k)
    # 最后一个用固定值
    A_list.append(A_list[-1])

    B = np.eye(2)
    C = np.eye(2)
    D = np.eye(2)
    F = np.zeros((2, 0))

    # 过程噪声形状矩阵 Q 固定（可调）
    '''var_gamma = sigma_eta**2 * delta_t
    var_theta = sigma_eta**2 * (delta_t**3) / 3.0
    cov_tg = sigma_eta**2 * (delta_t**2) / 2.0
    Sigma_w = np.array([[var_theta, cov_tg],
                        [cov_tg, var_gamma]])
    Q = 9 * Sigma_w'''
    Q = np.array([[1e-14,0],
                [0,1e-14]])

    # 数值尺度归一化（纯相似变换，不改变最优解）：
    #   x~ = c x,  w~ = w/sigma_w,  v~ = v/sigma_v
    # 于是 A~=A, B~=c*B*sigma_w, D~=c*D*sigma_v, Q~=Q/sigma_w^2, R~=R/sigma_v^2, P~=c^2 P。
    # 目的：让 LMI 各块量级接近 1，避免求解器容差（~1e-8）远大于问题尺度（~1e-14）。
    Q = np.array([[q_val, 0],
                  [0, q_val]])
    c = float(state_scale)
    sigma_w = np.sqrt(Q[0, 0]) if sigma_w is None else float(sigma_w)
    sigma_v = float(sigma_v) if sigma_v is not None else 1e-6

    # 3) 初始集合（init_avg > 1 时用前 init_avg 个观测的平均作为冷启动估计）
    if init_avg > 1:
        x0_hat = c * Z[:init_avg].mean(axis=0)
    else:
        x0_hat = c * Z[0]
    if p0_mode == 'legacy':
        P0 = np.diag([1e-18, 1e-18])
    elif p0_mode == 'obs':
        P0 = np.diag([offset_bounds[0] ** 2, skew_bounds[0] ** 2])
    elif p0_mode == 'given':
        P0 = np.diag(p0_diag)
    else:
        raise ValueError(f"unknown p0_mode: {p0_mode}")
    P0 = c ** 2 * p0_scale * P0

    # 4) 构建时变观测噪声集合 R_list
    R_list = [np.eye(2) * 1e-20]  # R[0] 占位
    for k in range(T):
        R_k = r_scale * np.diag([r_shape * (u_scale * offset_bounds[k]) ** 2,
                                 (u_scale * skew_bounds[k]) ** 2])
        R_list.append(c ** 2 * R_k)

    # 5) 构建 SMF 对象（按上面的相似变换缩放 B、D、Q、R）
    B = c * sigma_w * np.eye(2)
    C = np.eye(2)
    D = c * sigma_v * np.eye(2)
    F = np.zeros((2, 0))
    Q = Q / sigma_w ** 2
    R_list = [R / sigma_v ** 2 for R in R_list]
    smf = SMFUnconstrainedDocExact(
        A=A_list, B=B, C=C, D=D, F=F, Q=Q, R=R_list,
        x0_hat=x0_hat, P0=P0,
        solver=solver, verbose=verbose, g_mode=g_mode
    )

    # 6) 运行 SMF（逐秒计时；求解失败时回退为“只预测、沿用上一步 P”）
    U = [np.zeros((0,)) for _ in range(T)]
    Y = [Z[k] for k in range(T)]
    step_times = np.zeros(T)
    n_fail = 0
    _start_k = 0 if init_avg <= 1 else init_avg
    if init_avg > 1:
        for _ in range(init_avg):          # 保持与观测逐点对齐（这些点直接用冷启动估计）
            smf.xhat_hist.append(smf.xhat.copy())
            smf.P_hist.append(smf.P.copy())
            smf.trace_hist.append(np.trace(smf.P))
    for k in range(_start_k, T):
        t_start = time.perf_counter()
        xhat_prev = smf.xhat.copy()
        try:
            smf.step(Y[k], U[k], k)
            if update_mode == 'kf':
                # 只用 SDP 求出的 P_k，增益按 LMMSE 形式给出：L = P (P + R)^-1（C = I）
                A_k = A_list[k] if isinstance(A_list, (list, tuple)) else A_list
                Rk = R_list[k + 1]
                Pk = 0.5 * (smf.P + smf.P.T)
                try:
                    L = Pk @ np.linalg.inv(Pk + Rk)
                except np.linalg.LinAlgError:
                    L = np.zeros((2, 2))
                x_pred = A_k @ xhat_prev
                x_new = x_pred + L @ (Y[k] - x_pred)
                smf.xhat = x_new
                smf.xhat_hist[-1] = x_new.copy()
        except Exception:
            n_fail += 1
            A_k = A_list[k] if isinstance(A_list, (list, tuple)) else A_list
            smf.xhat = A_k @ smf.xhat
            smf.xhat_hist.append(smf.xhat.copy())
            smf.P_hist.append(smf.P.copy())
            smf.trace_hist.append(np.trace(smf.P))
        step_times[k] = time.perf_counter() - t_start
    xhat_hist = np.array(smf.xhat_hist)
    P_hist = np.array(smf.P_hist)
    trace_hist = np.array(smf.trace_hist)

    # 换回原尺度：x = x~/c + r0（offset 分量），P = P~/c^2
    if c != 1.0:
        xhat_hist = xhat_hist / c
        P_hist = P_hist / (c ** 2)
        trace_hist = trace_hist / (c ** 2)
    if r0 != 0.0:
        xhat_hist[:, 0] += r0

    # 7) 提取估计与上下界
    xhat_theta = xhat_hist[1:T+1, 0]
    xhat_gamma = xhat_hist[1:T+1, 1]
    P_diag = np.array([np.diag(P_hist[k]) for k in range(1, T+1)])
    valid_theta = np.isfinite(P_diag[:, 0]) & (P_diag[:, 0] >= 0)
    valid_gamma = np.isfinite(P_diag[:, 1]) & (P_diag[:, 1] >= 0)
    rad_theta = np.full(T, np.nan)
    rad_gamma = np.full(T, np.nan)
    rad_theta[valid_theta] = np.sqrt(P_diag[valid_theta, 0])
    rad_gamma[valid_gamma] = np.sqrt(P_diag[valid_gamma, 1])
    ub_theta, lb_theta = xhat_theta + rad_theta, xhat_theta - rad_theta
    ub_gamma, lb_gamma = xhat_gamma + rad_gamma, xhat_gamma - rad_gamma

    sample_indices = np.arange(T)
    if plot or return_full:
        ub_theta_display = ub_theta
        lb_theta_display = lb_theta
        ub_gamma_display = ub_gamma
        lb_gamma_display = lb_gamma
    if plot:
        ub_theta_display = np.interp(sample_indices, sample_indices[valid_theta], ub_theta[valid_theta]) \
            if valid_theta.any() else ub_theta
        lb_theta_display = np.interp(sample_indices, sample_indices[valid_theta], lb_theta[valid_theta]) \
            if valid_theta.any() else lb_theta
        ub_gamma_display = np.interp(sample_indices, sample_indices[valid_gamma], ub_gamma[valid_gamma]) \
            if valid_gamma.any() else ub_gamma
        lb_gamma_display = np.interp(sample_indices, sample_indices[valid_gamma], lb_gamma[valid_gamma]) \
            if valid_gamma.any() else lb_gamma

    # 8) 绘图（批处理时 plot=False 直接返回）
    _i0, _i1 = int(start_time), int(end_time)
    _ret_tuple = (np.asarray(times_out)[_i0:_i1],
                  X_true[_i0:_i1],
                  xhat_theta[_i0:_i1],
                  xhat_gamma[_i0:_i1])
    if return_full:
        _ret_tuple = {
            'times': np.asarray(times_out),
            'Z': Z, 'X_true': X_true,
            'xhat': np.column_stack([xhat_theta, xhat_gamma]),
            'P_hist': P_hist, 'trace_hist': trace_hist,
            'offset_bounds': np.asarray(offset_bounds),
            'skew_bounds': np.asarray(skew_bounds),
            'step_times': step_times, 'n_fail': n_fail,
            'u_scale': u_scale, 'r_scale': r_scale, 'p0_mode': p0_mode,
            'P0': P0, 'Q': Q, 'T': T,
        }
    if not plot:
        return _ret_tuple

    fig = plt.figure(figsize=(14, 9), dpi=120)
    grid = fig.add_gridspec(
        3, 2,
        height_ratios=(3.5, 1.5, 3.5),
        left=0.12, right=0.98, top=0.96, bottom=0.12,
        hspace=0.44, wspace=0.18
    )
    axes = np.array([
        fig.add_subplot(grid[0, :]),
        fig.add_subplot(grid[2, :]),
    ])
    axes[1].sharex(axes[0])
    detail_axes = [fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]
    t_axis = np.arange(T)

    # 9) 计算误差统计量
    end_time = min(end_time, T)
    smf_err = xhat_hist[1:T+1][start_time:end_time] - X_true[start_time:end_time]
    '''print(f"SMF 估计误差均值: 偏差 {np.mean(smf_err[:,0]):.3e}, 偏斜 {np.mean(smf_err[:,1]):.3e}")
    print(f"SMF 估计误差标准差: 偏差 {np.std(smf_err[:,0]):.3e}, 偏斜 {np.std(smf_err[:,1]):.3e}")'''

    # ========== 新增：计算测量误差和估计误差的标准差、均方误差 ==========
    # 1. 测量误差（测量值 - 真实值）
    measure_err_offset = Z[start_time:end_time, 0] - X_true[start_time:end_time, 0]  # offset测量误差
    measure_err_skew = Z[start_time:end_time, 1] - X_true[start_time:end_time, 1]    # skew测量误差
    # 2. 估计误差（估计值 - 真实值，复用smf_err）
    estimate_err_offset = smf_err[:, 0]  # offset估计误差
    estimate_err_skew = smf_err[:, 1]    # skew估计误差

    # 计算标准差（std）和均方误差（MSE）
    # 测量误差统计
    measure_std_offset = np.std(measure_err_offset)
    measure_mse_offset = np.mean(np.square(measure_err_offset))
    measure_std_skew = np.std(measure_err_skew)
    measure_mse_skew = np.mean(np.square(measure_err_skew))

    # 估计误差统计
    estimate_std_offset = np.std(estimate_err_offset)
    estimate_mse_offset = np.mean(np.square(estimate_err_offset))
    estimate_std_skew = np.std(estimate_err_skew)
    estimate_mse_skew = np.mean(np.square(estimate_err_skew))

    # 打印新增的统计结果
    print("\n===== 测量误差（测量值-真实值）统计 =====")
    print(f"Offset（偏差）: 标准差 {measure_std_offset:.3e}, 均方误差 {measure_mse_offset:.3e}")
    print(f"Skew（偏斜）: 标准差 {measure_std_skew:.3e}, 均方误差 {measure_mse_skew:.3e}")

    print("\n===== 估计误差（估计值-真实值）统计 =====")
    print(f"Offset（偏差）: 标准差 {estimate_std_offset:.3e}, 均方误差 {estimate_mse_offset:.3e}")
    print(f"Skew（偏斜）: 标准差 {estimate_std_skew:.3e}, 均方误差 {estimate_mse_skew:.3e}")
    # ========== 新增结束 ==========

    # ========== 新增：报告 Algorithm 2 输出椭球的真实状态覆盖率 ==========
    # 对齐约定与上方误差统计一致：xhat_hist[k+1] 为第 k 步的滤波估计，
    # P_hist[k+1] 为对应输出椭球，X_true[k] 为第 k 步真实状态。
    # 注意：SDP 用 SCS 求解，P 可能含微小负特征值（数值误差），
    # 需先投影到半正定锥再做 Mahalanobis 距离，否则结果无意义。
    def _psd_project(P, min_eig=0.0):
        P = symmetrize(P)
        w, V = np.linalg.eigh(P)
        w = np.maximum(w, min_eig)
        return (V * w) @ V.T

    mahal = np.full(T, np.nan)
    in_ellipsoid = np.zeros(T, dtype=bool)
    P_diag_cov = np.zeros((T, 2))
    n_nonpsd = 0
    for k in range(T):
        e_k = X_true[k] - xhat_hist[k + 1]
        P_raw = symmetrize(P_hist[k + 1])
        if np.linalg.eigvalsh(P_raw)[0] < 0.0:
            n_nonpsd += 1
        P_k = _psd_project(P_raw)
        P_diag_cov[k] = np.diag(P_k)
        try:
            mahal[k] = float(e_k @ np.linalg.pinv(P_k) @ e_k)
        except Exception:
            mahal[k] = np.nan
        in_ellipsoid[k] = mahal[k] <= 1.0

    coverage_ell = np.mean(in_ellipsoid) * 100.0

    # 分量级覆盖率（|误差| <= sqrt(P 对角线)）
    comp_in = np.abs(X_true - xhat_hist[1:T + 1]) <= np.sqrt(np.maximum(P_diag_cov, 0.0))
    coverage_offset = np.mean(comp_in[:, 0]) * 100.0
    coverage_skew = np.mean(comp_in[:, 1]) * 100.0

    # 最长连续越界时长（步）
    max_outage = 0
    cur = 0
    for ok in in_ellipsoid:
        if not ok:
            cur += 1
            max_outage = max(max_outage, cur)
        else:
            cur = 0

    mean_trace = np.mean(np.sum(P_diag_cov, axis=1))

    print("\n===== Algorithm 2 输出椭球真实状态覆盖率 =====")
    print(f"[诊断] P 非半正定的步数: {n_nonpsd}/{T}（数值问题，非算法缺陷）")
    print(f"椭球覆盖率（Mahalanobis <= 1，投影后）: {coverage_ell:.2f}%   （越界 {100.0 - coverage_ell:.2f}%）")
    print(f"分量级覆盖率: offset {coverage_offset:.2f}%，skew {coverage_skew:.2f}%")
    print(f"最长连续越界时长: {max_outage} 步")
    print(f"输出椭球平均大小 trace(P)（投影后）: {mean_trace:.3e}")
    # ========== 新增结束 ==========

    t_plot = t_axis[start_time:end_time]
    offset_origin = xhat_theta[start_time]
    offset_plot_series = [
        (X_true[start_time:end_time, 0] - offset_origin) * 1e6,
        (Z[start_time:end_time, 0] - offset_origin) * 1e6,
        (xhat_theta[start_time:end_time] - offset_origin) * 1e6,
    ]
    axes[0].plot(t_plot, offset_plot_series[0], 'k-', lw=2, label='True offset')
    axes[0].plot(t_plot, offset_plot_series[1], color='orange', lw=1.5, alpha=0.8, label='Measured offset')
    axes[0].plot(t_plot, offset_plot_series[2], 'b-', lw=1.8, label='SMF estimate')
    axes[0].plot(t_plot, (ub_theta_display[start_time:end_time] - offset_origin) * 1e6,
                 color='green', lw=1.4, linestyle='--', alpha=0.8, label='_nolegend_')
    axes[0].plot(t_plot[valid_theta[start_time:end_time]],
                 (ub_theta[start_time:end_time][valid_theta[start_time:end_time]] - offset_origin) * 1e6,
                 color='green', lw=2.2, zorder=5, label='Upper bound')
    axes[0].plot(t_plot, (lb_theta_display[start_time:end_time] - offset_origin) * 1e6,
                 color='red', lw=1.4, linestyle='--', alpha=0.8, label='_nolegend_')
    axes[0].plot(t_plot[valid_theta[start_time:end_time]],
                 (lb_theta[start_time:end_time][valid_theta[start_time:end_time]] - offset_origin) * 1e6,
                 color='red', lw=2.2, zorder=5, label='Lower bound')
    axes[0].set_ylabel('Offset deviation (us)', fontsize=12, labelpad=8)
    axes[0].set_xlabel('Time (s)')
    axes[0].tick_params(axis='x', labelbottom=True)
    axes[0].legend(loc='upper right', ncol=2, framealpha=0.9)
    axes[0].grid(True)

    skew_plot_series = [
        X_true[start_time:end_time, 1] * 1e6,
        Z[start_time:end_time, 1] * 1e6,
        xhat_gamma[start_time:end_time] * 1e6,
    ]
    offset_detail_series = [series * 1e3 for series in offset_plot_series]
    skew_detail_series = [series * 1e3 for series in skew_plot_series]
    axes[1].plot(t_plot, skew_plot_series[0], 'k-', lw=2, label='True skew')
    axes[1].plot(t_plot, skew_plot_series[1], color='orange', lw=1.5, alpha=0.8, label='Measured skew')
    axes[1].plot(t_plot, skew_plot_series[2], 'b-', lw=1.8, label='SMF estimate')
    axes[1].plot(t_plot, ub_gamma_display[start_time:end_time] * 1e6,
                 color='green', lw=1.4, linestyle='--', alpha=0.8, label='_nolegend_')
    axes[1].plot(t_plot[valid_gamma[start_time:end_time]],
                 ub_gamma[start_time:end_time][valid_gamma[start_time:end_time]] * 1e6,
                 color='green', lw=2.2, zorder=5, label='Upper bound')
    axes[1].plot(t_plot, lb_gamma_display[start_time:end_time] * 1e6,
                 color='red', lw=1.4, linestyle='--', alpha=0.8, label='_nolegend_')
    axes[1].plot(t_plot[valid_gamma[start_time:end_time]],
                 lb_gamma[start_time:end_time][valid_gamma[start_time:end_time]] * 1e6,
                 color='red', lw=2.2, zorder=5, label='Lower bound')
    axes[1].set_ylabel('Skew (ppm)', fontsize=12, labelpad=8)
    axes[1].set_xlabel('Time (s)')
    axes[1].legend(loc='upper right', ncol=2, framealpha=0.9)
    axes[1].grid(True)

    def add_local_detail(axis, detail_axis, plotted_series, title):
        zoom_width = min(len(t_plot), max(5, len(t_plot) // 2))
        zoom_start = max(0, (len(t_plot) - zoom_width) // 2)
        zoom_slice = slice(zoom_start, zoom_start + zoom_width)
        zoom_times = t_plot[zoom_slice]
        zoom_series = [series[zoom_slice] for series in plotted_series]
        finite_values = np.concatenate(zoom_series)
        finite_values = finite_values[np.isfinite(finite_values)]
        if not finite_values.size or not zoom_times.size:
            return

        axis.axvspan(zoom_times[0], zoom_times[-1], color='0.5', alpha=0.08, zorder=0)
        styles = [('k-', 1.1), ('-', 1.0), ('b-', 1.1)]
        for index, (series, (style, linewidth)) in enumerate(zip(zoom_series, styles)):
            if index == 1:
                detail_axis.plot(zoom_times, series, color='orange', lw=linewidth)
            else:
                detail_axis.plot(zoom_times, series, style, lw=linewidth)

        y_min = finite_values.min()
        y_max = finite_values.max()
        y_margin = max((y_max - y_min) * 0.15, np.finfo(float).eps * max(1.0, abs(y_min), abs(y_max)))
        detail_axis.set_xlim(zoom_times[0], zoom_times[-1])
        detail_axis.set_ylim(y_min - y_margin, y_max + y_margin)
        detail_axis.set_title(title, fontsize=10, pad=3)
        detail_axis.set_xlabel('Time (s)', fontsize=9, labelpad=2)
        detail_axis.tick_params(axis='both', labelsize=8)
        detail_axis.grid(True, alpha=0.3)

        source_y = axis.get_ylim()[0] if axis is axes[0] else axis.get_ylim()[1]
        target_y = 1 if axis is axes[0] else 0
        for source_x, target_x in zip((zoom_times[0], zoom_times[-1]), (0, 1)):
            connector = ConnectionPatch(
                xyA=(source_x, source_y), xyB=(target_x, target_y),
                coordsA='data', coordsB='axes fraction',
                axesA=axis, axesB=detail_axis,
                arrowstyle='->', mutation_scale=9,
                color='0.4', linewidth=0.8, clip_on=False, zorder=10
            )
            fig.add_artist(connector)

    add_local_detail(axes[0], detail_axes[0], offset_detail_series, 'Offset detail (ns)')
    add_local_detail(axes[1], detail_axes[1], skew_detail_series, 'Skew detail (ppb)')

    fig.text(0.98, 0.025, 'Dashed bound segments are linearly interpolated for display only.',
             ha='right', va='bottom', fontsize=9)
    plt.show()

    return _ret_tuple


'''if __name__ == "__main__":
    run_smf(duration=200, sigma_eta=1e-8,
                        up_propagation=1e-5, down_propagation=1e-5,
                        delta_t=1/32, solver="SCS", verbose=False)'''

