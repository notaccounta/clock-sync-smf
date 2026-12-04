import numpy as np

def r3srkf_predict(x_prev, P_prev, C, Q):#文章会不会高估了观测误差R
    """
    R3SRKF 预测步骤（与传统KF预测相同）
    根据前一时刻的状态估计和协方差，预测当前时刻的先验状态和协方差。

    Parameters:
        x_prev (numpy.ndarray): 上一时刻的后验状态估计 (n_x, 1)
        P_prev (numpy.ndarray): 上一时刻的后验估计误差协方差矩阵 (n_x, n_x)
        C (numpy.ndarray): 状态转移矩阵 (n_x, n_x)
        Q (numpy.ndarray): 过程噪声协方差矩阵 (n_x, n_x)

    Returns:
        x_prior (numpy.ndarray): 预测的先验状态估计 (n_x, 1)
        P_prior (numpy.ndarray): 预测的先验估计误差协方差矩阵 (n_x, n_x)
    """
    # 预测状态: x_{k|k-1} = C * x_{k-1|k-1}
    x_prior = np.dot(C, x_prev)

    # 预测协方差: P_{k|k-1} = C * P_{k-1|k-1} * C^T + Q
    P_prior = np.dot(np.dot(C, P_prev), C.T) + Q

    return x_prior, P_prior


def r3srkf_estimate_unknown_input(z, x_prior, P_prior, A, B, R):
    """
    R3SRKF 未知输入估计步骤
    根据测量值和新息，计算未知输入 u_k 的无偏最优估计及其协方差。

    Parameters:
        z (numpy.ndarray): 当前时刻的测量值 (n_z, 1)
        x_prior (numpy.ndarray): 当前时刻的先验状态估计 (n_x, 1)
        P_prior (numpy.ndarray): 当前时刻的先验估计误差协方差矩阵 (n_x, n_x)
        A (numpy.ndarray): 观测矩阵 (n_z, n_x)
        B (numpy.ndarray): 未知输入矩阵 (n_z, n_u)。文献中B是单位阵，u_k = [λ_k/2, 0]^T
        R (numpy.ndarray): 观测噪声协方差矩阵 (n_z, n_z)

    Returns:
        u_hat (numpy.ndarray): 未知输入 u_k 的无偏最优估计 (n_u, 1)
        S_k (numpy.ndarray): 输入估计误差协方差矩阵 (n_u, n_u)
        M_k (numpy.ndarray): 用于估计输入的增益矩阵 (n_u, n_z)
        V_k (numpy.ndarray): 新息协方差矩阵 (n_z, n_z)
        r (numpy.ndarray): 测量残差/新息 (n_z, 1)
    """
    # 计算测量残差/新息: r_k = z_k - A * x_{k|k-1}
    r = z - np.dot(A, x_prior)

    # 计算新息协方差: V_k = A * P_{k|k-1} * A^T + R
    V_k = np.dot(np.dot(A, P_prior), A.T) + R

    # !! 使用伪逆(pinv)代替逆(inv)以获得更好的数值稳定性 !!
    V_k_inv = np.linalg.pinv(V_k) # 主要修改在这里

    # 计算输入估计增益矩阵 M_k: (B^T * V_k^{-1} * B)^{-1} * B^T * V_k^{-1}
    # 计算中间项 B^T * V_k^{-1}
    B_T_Vk_inv = np.dot(B.T, V_k_inv) # 使用计算好的V_k_inv
    # 计算 (B^T * V_k^{-1} * B)
    middle_term = np.dot(B_T_Vk_inv, B)
    # !! 对middle_term也使用伪逆 !!
    if np.isscalar(middle_term):
        middle_term_inv = 1.0 / middle_term
    else:
        middle_term_inv = np.linalg.pinv(middle_term)
    # 计算 M_k = middle_term_inv * B_T_Vk_inv
    M_k = np.dot(middle_term_inv, B_T_Vk_inv)

    # 估计未知输入: \hat{u}_k = M_k * r_k
    u_hat = np.dot(M_k, r)

    # 计算输入估计误差协方差: S_k = (B^T * V_k^{-1} * B)^{-1}
    S_k = middle_term_inv # 直接使用上面已经计算好的伪逆

    return u_hat, S_k, M_k, V_k, r, V_k_inv


def r3srkf_update(x_prior, P_prior, z, u_hat, A, B, V_k, R, M_k, V_k_inv):
    """
    R3SRKF 状态更新步骤
    使用估计的未知输入 u_hat 来修正状态更新，得到后验状态估计和协方差。

    Parameters:
        x_prior (numpy.ndarray): 当前时刻的先验状态估计 (n_x, 1)
        P_prior (numpy.ndarray): 当前时刻的先验估计误差协方差矩阵 (n_x, n_x)
        z (numpy.ndarray): 当前时刻的测量值 (n_z, 1)
        u_hat (numpy.ndarray): 估计的未知输入 (n_u, 1)
        A (numpy.ndarray): 观测矩阵 (n_z, n_x)
        B (numpy.ndarray): 未知输入矩阵 (n_z, n_u)
        V_k (numpy.ndarray): 新息协方差矩阵 (n_z, n_z)，来自estimate_unknown_input函数
        R (numpy.ndarray): 观测噪声协方差矩阵 (n_z, n_z)

    Returns:
        x_post (numpy.ndarray): 更新后的后验状态估计 (n_x, 1)
        P_post (numpy.ndarray): 更新后的后验估计误差协方差矩阵 (n_x, n_x)
        L_k (numpy.ndarray): 状态更新增益矩阵 (n_x, n_z)
    """
    n_x = x_prior.shape[0]
    n_z = z.shape[0]

    # 计算状态更新增益矩阵 L_k
    # 首先计算中间项 P_{k|k-1} * A^T * V_k^{-1}
    P_prior_AT = np.dot(P_prior, A.T)
    intermediate = np.dot(P_prior_AT, V_k_inv)

    # 计算 M_k (需要再次计算，或者可以从estimate_unknown_input传入以避免重复计算)
    # 这里选择重新计算M_k中与B相关的部分用于构建L_k


    # 计算 L_k = P_{k|k-1} * A^T * V_k^{-1} * (I - B * M_k)
    # 构建单位矩阵 I (n_z, n_z)
    I_z = np.eye(n_z)
    # 计算 (I - B * M_k)
    I_minus_BM = I_z - np.dot(B, M_k)
    # 计算 L_k = intermediate * (I - B * M_k)
    L_k = np.dot(intermediate, I_minus_BM)

    # 计算后验状态估计: x_{k|k} = x_{k|k-1} + L_k * (z_k - A * x_{k|k-1} - B * \hat{u}_k)
    innovation = z - np.dot(A, x_prior) - np.dot(B, u_hat)
    x_post = x_prior + np.dot(L_k, innovation)

    # 计算后验估计误差协方差: P_{k|k} = P_{k|k-1} - L_k * (V_k - B * S_k * B^T) * L_k^T
    # 注意：文献公式(48)更为复杂。一个常见且等价的简化形式是：
    # P_{k|k} = (I - L_k * A) * P_{k|k-1} * (I - L_k * A)^T + L_k * R * L_k^T
    # 这通常更数值稳定。这里采用简化形式。
    # --- 数值稳定的后验协方差计算 (Joseph Form) ---
    I = np.eye(P_prior.shape[0])
    # 计算 (I - L_k * A)
    I_minus_LkA = I - np.dot(L_k, A)
    # Joseph Form: P_post = (I - L_k A) * P_prior * (I - L_k A)^T + L_k * R * L_k^T
    # 这个形式能保证P_post始终是对称半正定的，数值上更稳定。
    term1 = np.dot(I_minus_LkA, P_prior)
    term1 = np.dot(term1, I_minus_LkA.T)
    term2 = np.dot(np.dot(L_k, R), L_k.T)
    P_post = term1 + term2

    return x_post, P_post, L_k


    