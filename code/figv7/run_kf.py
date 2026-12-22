import numpy as np
import generate_ptp_data
import matplotlib.pyplot as plt
import kalman_filter
from collections import deque

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 13
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 15
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 10.5

def run_kf(duration=200, sigma_eta=1e-7,
            up_propagation=1e-5, down_propagation=1e-5,
            delta_t=1/32, start_time=0, end_time=200,
            plot=True, return_full=False,
            sigma_process=1e-3, sigma_observe=1e-3):
    # 生成数据
    record_master, record_slave, true_offset, estimate_offset, estimate_skew, true_skew = generate_ptp_data.generate_data(
        duration=duration, sigma_eta=sigma_eta, delta_t=delta_t
    )
    
    # Corrected PTP generator: estimate_offset[k] is the observation of packet
    # k (there is no dummy entry).  Keep all n_steps packets.
    n_steps = len(estimate_offset)
    true_offset = true_offset[:n_steps]
    true_skew = true_skew[:n_steps]  # ensure the same length as the state grid
    
    # 设置预热期（100秒，按采样率换算为步数）
    warmup_period = int(100 / delta_t)
    if warmup_period >= n_steps:
        warmup_period = n_steps - 1
    
    # 初始化卡尔曼滤波器参数
    n_states = 2  # 状态维度：[offset, skew]
    n_obs = 2     # 观测维度：[estimate_offset, estimate_skew]
    # sigma_process / sigma_observe are keyword arguments (default: reference values)

    # 状态转移矩阵
    C = np.array([[1, delta_t], [0, 1]])
    
    # 观测矩阵
    A = np.eye(n_states)
    
    # 未知输入矩阵
    B = np.array([[1], [0]])  # 仅影响offset
    
    # 过程噪声协方差
    Q = np.diag([delta_t * sigma_process**2, delta_t * sigma_process**2])
    Q_2 = np.array([
        [(sigma_process**2) * (delta_t**3) / 3, (sigma_process**2) * (delta_t**2) / 2],
        [(sigma_process**2) * (delta_t**2) / 2, (sigma_process**2) * delta_t]
    ])
    
    # 观测噪声协方差
    R = np.array([
        [sigma_observe**2, (sigma_observe**2) / delta_t],
        [(sigma_observe**2) / delta_t, 2 * (sigma_observe / delta_t)**2]
    ])
    
    # 存储结果
    x_est = np.zeros((n_steps, n_states))      # 状态估计（原始R3SRKF）
    r_est = np.zeros((n_steps, n_states))
    x_est_2 = np.zeros((n_steps, n_states))    # 第二个滤波器的状态估计（改进Q矩阵）
    r_est_2 = np.zeros((n_steps, n_states))

    u_est = np.zeros(n_steps)
    u_est_2 = np.zeros(n_steps)
    P_est = np.zeros((n_steps, n_states))      # 协方差对角线
    P_est_2 = np.zeros((n_steps, n_states))
    
    # 预热期：直接使用estimate值，不应用卡尔曼滤波
    for k in range(warmup_period):
        x_est[k] = [estimate_offset[k], estimate_skew[k]]
        x_est_2[k] = [estimate_offset[k], estimate_skew[k]]
 
        P_est[k] = [1, 1]  # 初始协方差
        P_est_2[k] = [1, 1]
        u_est[k] = 2e-6
        u_est_2[k] = 2e-6
        r_est[k] = [-2e-6, 0]
        r_est_2[k] = [-2e-6, 0]
        
    
    # 初始化卡尔曼滤波器状态（使用预热期结束时的值）
    x0 = np.array([[estimate_offset[warmup_period]], [estimate_skew[warmup_period]]])
    P0 = np.diag([1, 1])  # 初始不确定性较大
    
    x_prev = x0
    x_prev_2 = x0
    P_prev = P0
    P_prev_2 = P0
    
    x_est[warmup_period] = x0.flatten()
    x_est_2[warmup_period] = x0.flatten()

    P_est[warmup_period] = np.diag(P0)
    P_est_2[warmup_period] = np.diag(P0)
    
    # R3SRKF主循环（从预热期结束后开始）
    for k in range(warmup_period + 1, n_steps):
        # 1. 预测步骤
        x_prior, P_prior = kalman_filter.r3srkf_predict(x_prev, P_prev, C, Q)
        
        # 2. 获取当前观测值
        z_k = np.array([[estimate_offset[k]], [estimate_skew[k]]])
        
        # 3. 估计未知输入
        u_hat, S_k, M_k, V_k, r, V_k_inv = kalman_filter.r3srkf_estimate_unknown_input(
            z_k, x_prior, P_prior, A, B, R
        )
        u_est[k] = u_hat
        
        # 4. 更新状态
        x_post, P_post, L_k = kalman_filter.r3srkf_update(
            x_prior, P_prior, z_k, u_hat, A, B, V_k, R, M_k, V_k_inv
        )
        
        # 存储原始R3SRKF结果
        x_est[k] = x_post.flatten()
        r_est[k] = r.flatten()
        P_est[k] = np.diag(P_post)
        
        # 更新状态
        x_prev = x_post
        P_prev = P_post
        
        # 第二个滤波器（使用Q_2）
        x_prior_2, P_prior_2 = kalman_filter.r3srkf_predict(x_prev_2, P_prev_2, C, Q_2)
        u_hat_2, S_k_2, M_k_2, V_k_2, r_2, V_k_inv_2 = kalman_filter.r3srkf_estimate_unknown_input(
            z_k, x_prior_2, P_prior_2, A, B, R
        )
        u_est_2[k] = u_hat_2
        x_post_2, P_post_2, L_k_2 = kalman_filter.r3srkf_update(
            x_prior_2, P_prior_2, z_k, u_hat_2, A, B, V_k_2, R, M_k_2, V_k_inv_2
        )
        
        x_est_2[k] = x_post_2.flatten()
        r_est_2[k] = r_2.flatten()
        P_est_2[k] = np.diag(P_post_2)
        
        x_prev_2 = x_post_2
        P_prev_2 = P_post_2
    
    # ========== 将 start_time/end_time 从“物理秒”换算为数组索引（与采样率无关） ==========
    start_time = int(start_time / delta_t)
    end_time = int(end_time / delta_t)
    # ========== 换算结束 ==========

    # 性能评估（仅用于返回/绘图；误差统计由 run_exp2_v6.py 在共同发布时间上计算）
    end_time = min(end_time, n_steps)

    
    # 误差比较
    if not plot:
        if return_full:
            return {
                'record_master': record_master,
                'x_est': x_est,            # 32 Hz：[offset, skew]
                'true_offset': true_offset,
                'true_skew': true_skew,
                'estimate_offset': estimate_offset,
                'estimate_skew': estimate_skew,
                'warmup_period': warmup_period,
                'delta_t': delta_t,
                'n_steps': n_steps,
            }
        return (record_master[start_time:end_time],
                x_est[:, 0][start_time:end_time],
                x_est[:, 1][start_time:end_time])

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), dpi=120)
    axes[0].plot(record_master[start_time:end_time], true_offset[start_time:end_time],
             label='true_offset', linewidth=2, color='black', linestyle='-')
    axes[0].plot(record_master[start_time:end_time], x_est[:,0][start_time:end_time],
             label='R3SRKF_est_offset', linewidth=2, color='red', linestyle='-')
    axes[0].set_ylabel('Clock offset (s)')
    axes[0].set_title('Clock offset estimation')
    axes[0].ticklabel_format(axis='y', style='sci', scilimits=(-3, 3), useMathText=False)
    axes[0].legend(loc='upper right', framealpha=0.9)
    axes[0].grid(True, alpha=0.3)
    
    # skew估计比较
    axes[1].plot(record_master[start_time:end_time], true_skew[start_time:end_time] * 1e6,
             label='true_skew', linewidth=2, color='black', linestyle='-')
    axes[1].plot(record_master[start_time:end_time], estimate_skew[start_time:end_time] * 1e6,
             label='PTP_est_skew', linewidth=2, color='blue', linestyle='--')
    axes[1].plot(record_master[start_time:end_time], x_est[:,1][start_time:end_time] * 1e6,
             label='R3SRKF_est_skew', linewidth=2, color='red', linestyle='-')

    axes[1].set_ylabel('Relative frequency offset (ppm)')
    axes[1].set_xlabel('Master clock time (s)')
    axes[1].set_title('Clock skew estimation')
    axes[1].legend(loc='upper right', framealpha=0.9)
    axes[1].grid(True, alpha=0.3)
    
    fig.subplots_adjust(left=0.12, right=0.98, top=0.96, bottom=0.13, hspace=0.32)
    plt.show()
    
    return record_master[start_time:end_time], x_est[:,0][start_time:end_time], x_est[:,1][start_time:end_time]
