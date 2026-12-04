"""闭式椭球集员递推（标准 SMF 更新），对应论文 §III-A-4 / Prop. 1 / Alg. 2。

第三轮审稿后的修正版本：
  * 观测模型是**异步**的：第 k 个观测在它自己的时刻 t_k = T[k]（本秒最小 RTT 样本
    的发送时刻）处更新，估计与真值都在该时刻比较；相邻观测的实际间隔进入状态转移。
    这样就消除了“观测时刻到秒末的年龄”这项此前未被建模的误差。
  * λ 在**闭区间 [0,1]** 上优化，并有明确的端点判据与退化（同形）规则：
        D = (P⁻)⁻¹ − R⁻¹；
        D = 0（同形）           -> λ = 1/2（确定性的 tie-break）
        f'(0) ≥ 0               -> λ = 0（取观测）
        f'(1) ≤ 0               -> λ = 1（取预测）
        否则                    -> 唯一内点 f'(λ)=0（二分）
    其中 f(λ) = tr(P(λ))，f'(λ) = −tr(P(λ) D P(λ))。W = I（两坐标已统一到 µs 尺度，
    等价于 SI 下 W = diag(1, T0²)、T0 = 1 s）。

预测：
    x̂⁻ = A(Δt) x̂,   P⁻ = (1+ρ)·A P Aᵀ + (1+1/ρ)·Q ，  ρ = sqrt(tr(Q)/tr(A P Aᵀ))
更新（与测量椭球 E(y,R) 求交）：
    P(λ)⁻¹ = λ·P⁻⁻¹ + (1−λ)·R⁻¹
    x̂(λ)  = P(λ)·[λ·P⁻⁻¹·x̂⁻ + (1−λ)·R⁻¹·y]
"""

import numpy as np

import generate_ntp_data as gnd

DT = 1 / 32
C_SCALE = 1e6          # 状态尺度（µs / µs·s^-1），只为数值良态；相似变换不改变最优 λ


def _outer_sum(A, P, Q):
    """E(0,APAᵀ) ⊕ E(0,Q) 的最小迹外椭球（Minkowski 和）。"""
    P1 = A @ P @ A.T
    t1, t2 = np.trace(P1), np.trace(Q)
    if t1 <= 0 or t2 <= 0:
        return P1 + Q
    rho = np.sqrt(t2 / t1)
    return (1 + rho) * P1 + (1 + 1 / rho) * Q


def _outer_intersection(x_pred, P_pred, y, R, tol=1e-12, n_bisect=90):
    """E(x_pred,P_pred) ∩ E(y,R) 的最小迹外椭球：闭区间 [0,1] 上的精确最小点。

    返回 (中心, P, lambda)。lam=0 即观测集合本身，lam=1 即预测椭球本身。
    """
    Pi = np.linalg.inv(P_pred)
    Ri = np.linalg.inv(R)
    D = Pi - Ri
    scale = max(np.max(np.abs(Pi)), np.max(np.abs(Ri)))

    def P_of(lam):
        return np.linalg.inv(lam * Pi + (1.0 - lam) * Ri)

    def fprime(lam):
        P = P_of(lam)
        return -float(np.trace(P @ D @ P))

    if np.max(np.abs(D)) <= tol * scale:
        lam = 0.5                      # 同形：目标函数沿 λ 恒定，按固定规则取中点
    else:
        f0, f1 = fprime(0.0), fprime(1.0)
        if f0 >= 0.0:
            lam = 0.0
        elif f1 <= 0.0:
            lam = 1.0
        else:
            lo, hi = 0.0, 1.0          # f 凸 => f' 单调增 => 二分求唯一零点
            for _ in range(n_bisect):
                mid = 0.5 * (lo + hi)
                if fprime(mid) < 0.0:
                    lo = mid
                else:
                    hi = mid
            lam = 0.5 * (lo + hi)
    P = P_of(lam)
    c = P @ (lam * Pi @ x_pred + (1.0 - lam) * Ri @ y)
    return c, P, lam


def run_smf_cf(duration=200, q_val=2.5e-13, q_gamma=None, u_scale=1.0, r_factor=2.0,
               p0_factor=2.0, window_size=20):
    t, offs, ub, sks, sb, t_off, t_sk = gnd.generate_ntp_data(
        duration=duration, delta_t=DT, window_size=window_size)
    T = len(t)
    Z = np.column_stack([offs, sks])
    tt = 1.0 + np.arange(len(t_sk)) * DT
    X_true = np.column_stack([np.asarray(t_off[:T]),
                              np.interp(np.asarray(t, float), tt, np.asarray(t_sk, float))])

    c = C_SCALE
    # 异步观测：相邻观测的实际时间间隔进入状态转移
    A_list = [np.eye(2)]
    for k in range(1, T):
        A_list.append(np.array([[1.0, t[k] - t[k - 1]], [0.0, 1.0]]))

    q_g = q_val if q_gamma is None else q_gamma
    Q = c ** 2 * np.diag([q_val, q_g])
    Rs = [c ** 2 * r_factor * np.diag([(u_scale * ub[k]) ** 2, (u_scale * sb[k]) ** 2])
          for k in range(T)]
    P0 = c ** 2 * p0_factor * np.diag([ub[0] ** 2, sb[0] ** 2])

    xhat = c * Z[0].copy()
    P = P0
    xh_hist = [xhat.copy()]
    P_hist = [P.copy()]
    lam_hist = [np.nan]
    for k in range(1, T):
        A = A_list[k]
        x_pred = A @ xhat
        P_pred = _outer_sum(A, P, Q)
        xhat, P, lam = _outer_intersection(x_pred, P_pred, c * Z[k], Rs[k])
        P = 0.5 * (P + P.T)
        xh_hist.append(xhat.copy())
        P_hist.append(P.copy())
        lam_hist.append(lam)

    xh = np.array(xh_hist) / c
    Ph = np.array(P_hist) / c ** 2
    return dict(times=np.asarray(t, float), xhat=xh, P=Ph, X_true=X_true, Z=Z,
                offset_bounds=np.asarray(ub, float), skew_bounds=np.asarray(sb, float),
                lam=np.asarray(lam_hist, float))
