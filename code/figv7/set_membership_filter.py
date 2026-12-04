import numpy as np
import cvxpy as cp
from numpy.linalg import cholesky
import matplotlib.pyplot as plt

# ===========================
# 工具函数
# ===========================
def symmetrize(P):
    return 0.5 * (P + P.T)

def safe_cholesky(P, eps=1e-9, max_tries=5):
    """Cholesky 分解的数值稳健版本，必要时做对称化+正则化。"""
    P = symmetrize(P)
    for _ in range(max_tries):
        try:
            return cholesky(P)
        except np.linalg.LinAlgError:
            P = P + eps * np.eye(P.shape[0])
            eps *= 10
    raise np.linalg.LinAlgError("Cholesky failed — matrix not numerically SPD.")

# ===========================
# 无状态约束集员滤波类（严格按文档 OP3）
# ===========================
class SMFUnconstrainedDocExact:
    """
    无状态约束的集员滤波器（严格按文档 OP3 实现）

    模型:
        x_{k+1} = A_k x_k + F_k u_k + B_k w_k
        y_{k+1} = C_{k+1} x_{k+1} + D_{k+1} v_{k+1}
    噪声集合:
        w_k ∈ E(0, Q_k), v_{k+1} ∈ E(0, R_{k+1})
    初始集合:
        x_0 ∈ E(xhat_0, P_0)

    设计:
        - 决策变量：P_{k+1}, G_k, L_k, t1, t2, t3
        - LMI： [ -P_{k+1}, II; II^T, -O ] ⪯ 0
        - O = diag(1 - t1 - t2 - t3, t1 I_n, t2 Q^{-1}, t3 R^{-1})
        - II = [ b, (I - L C) A E_k, (I - L C) B, -L D ]
          其中 b = (I - L C) A x̂_k - G_k x̂_k - L C F u_k （n×1）
        - 目标：min trace(P_{k+1})
        - 更新：x̂_{k+1} = G_k x̂_k + F_k u_k + L_k y_{k+1}
    """

    def __init__(self, A, B, C, D, F, Q, R, x0_hat, P0,
                 solver="SCS", verbose=False, g_mode="free", scs_eps=1e-8, scs_iters=25000):
        self.A = A
        self.B = B
        self.C = C
        self.D = D
        self.F = F
        self.Q = Q
        self.R = R
        self.g_mode = g_mode
        self.scs_eps = scs_eps
        self.scs_iters = scs_iters

        self.n = P0.shape[0]
        self.xhat = np.array(x0_hat).reshape(self.n,)
        self.P = symmetrize(P0)
        self.solver = solver
        self.verbose = verbose

        # 历史记录
        self.xhat_hist = [self.xhat.copy()]
        self.P_hist = [self.P.copy()]
        self.trace_hist = [np.trace(self.P)]
        self.G_hist = []  # 可选记录
        self.L_hist = []
        self.tau_hist = []

    def _get(self, M, k):
        if isinstance(M, (list, tuple)):
            return M[k]
        return M

    def step(self, y_next, u_k, k):
        # 统一测量为 (m,)
        y_next = np.array(y_next).reshape(-1)

        A_k = self._get(self.A, k)
        B_k = self._get(self.B, k)
        C_next = self._get(self.C, k+1)
        D_next = self._get(self.D, k+1)
        F_k = self._get(self.F, k)
        Q_k = self._get(self.Q, k)
        R_next = self._get(self.R, k+1)

        n = self.n
        m = C_next.shape[0]
        dw = B_k.shape[1]
        dv = D_next.shape[1]

        # Cholesky
        E_k = safe_cholesky(self.P)

        # 决策变量（严格按文档）
        P_next = cp.Variable((n, n), symmetric=True)
        _gm = getattr(self, 'g_mode', 'free')
        if _gm == 'A':
            G_k = A_k                      # 固定为预测器，只优化 L
        elif _gm == 'row1':
            # 模型一致：skew 行固定为 [0,1]（gamma_k = gamma_{k-1} + w），只放开 offset 行
            _d = cp.Variable((1, n))
            G_k = cp.vstack([A_k[0:1, :] + _d, A_k[1:2, :]])
        else:
            G_k = cp.Variable((n, n))
        L_k = cp.Variable((n, m))
        t1 = cp.Variable(nonneg=True)
        t2 = cp.Variable(nonneg=True)
        t3 = cp.Variable(nonneg=True)

        # 构造 II 四个块列（按文档式(7)）
        I_n = np.eye(n)
        Abar = (I_n - L_k @ C_next) @ A_k          # (n x n)
        Bbar = (I_n - L_k @ C_next) @ B_k          # (n x dw)
        Dbar = - L_k @ D_next                      # (n x dv)

        # 标量列 b = (I - L C) A x̂_k - G_k x̂_k - L C F u_k  （n×1）
        b = Abar @ self.xhat.reshape(n, 1) - (G_k @ self.xhat.reshape(n, 1)) - (L_k @ (C_next @ (F_k @ u_k)).reshape(m,1))

        # z 通道：(I - L C) A E_k  （n×n）
        II_ze = Abar @ E_k

        # w 通道：(I - L C) B  （n×dw）
        II_w  = Bbar

        # v 通道：− L D  （n×dv）
        II_v  = Dbar

        # II 拼接： (n x (1 + n + dw + dv))
        II = cp.hstack([b, II_ze, II_w, II_v])

        # O = diag(1 - t1 - t2 - t3, t1 I_n, t2 Q^{-1}, t3 R^{-1})
        Q_inv = np.linalg.inv(symmetrize(Q_k))
        R_inv = np.linalg.inv(symmetrize(R_next))

        O11 = cp.reshape(1 - t1 - t2 - t3, (1, 1))
        O22 = t1 * np.eye(n)
        O33 = t2 * Q_inv
        O44 = t3 * R_inv

        # 用显式零块构造 O
        Z01 = cp.Constant(np.zeros((1, n)))
        Z02 = cp.Constant(np.zeros((1, dw)))
        Z03 = cp.Constant(np.zeros((1, dv)))

        Z10 = cp.Constant(np.zeros((n, 1)))
        Z12 = cp.Constant(np.zeros((n, dw)))
        Z13 = cp.Constant(np.zeros((n, dv)))

        Z20 = cp.Constant(np.zeros((dw, 1)))
        Z21 = cp.Constant(np.zeros((dw, n)))
        Z23 = cp.Constant(np.zeros((dw, dv)))

        Z30 = cp.Constant(np.zeros((dv, 1)))
        Z31 = cp.Constant(np.zeros((dv, n)))
        Z32 = cp.Constant(np.zeros((dv, dw)))

        O = cp.bmat([
            [O11, Z01, Z02, Z03],
            [Z10, O22, Z12, Z13],
            [Z20, Z21, O33, Z23],
            [Z30, Z31, Z32, O44]
        ])

        # Schur 约束： [ -P_next, II; II^T, -O ] ⪯ 0

        M = cp.bmat([
            [-P_next, II],
            [II.T, -O]
        ])

        constraints = [
            P_next >> 1e-12 * np.eye(n),  # 加强正定约束
            M << 0
        ]

        objective = cp.Minimize(cp.trace(P_next))
        prob = cp.Problem(objective, constraints)

        try:
            if str(self.solver).upper() == "SCS":
                prob.solve(solver=cp.SCS, verbose=self.verbose, eps=self.scs_eps, max_iters=self.scs_iters)
            else:
                prob.solve(solver=getattr(cp, str(self.solver).upper()), verbose=self.verbose)
        except Exception:
            try:
                prob.solve(solver=cp.CLARABEL, verbose=self.verbose)
            except Exception:
                prob.solve(solver=cp.SCS, verbose=self.verbose, eps=self.scs_eps, max_iters=self.scs_iters)

        if prob.status not in ["optimal", "optimal_inaccurate"]:
            raise RuntimeError(f"SDP not solved: status={prob.status}")


        # 取解
        P_next_val = symmetrize(P_next.value)
        G_k_val = A_k if not isinstance(G_k, cp.Variable) else G_k.value
        L_k_val = L_k.value

        # 更新中心：x̂_{k+1} = G_k x̂_k + F_k u_k + L_k y_{k+1}
        xhat_next = G_k_val @ self.xhat + self._get(self.F, k) @ u_k + L_k_val @ y_next

        # 存储
        self.xhat = xhat_next
        self.P = P_next_val
        self.xhat_hist.append(self.xhat.copy())
        self.P_hist.append(self.P.copy())
        self.trace_hist.append(np.trace(self.P))
        self.G_hist.append(G_k_val.copy())
        self.L_hist.append(L_k_val.copy())
        self.tau_hist.append((float(t1.value), float(t2.value), float(t3.value)))

        return self.xhat, self.P

    def run(self, Y, U, display_interval=200):
        T = len(U)
        for k in range(T):
            _ = self.step(Y[k], U[k], k)
            if (k+1) % display_interval == 0 or (k+1) == T:
                print(f"Progress: {k+1}/{T}")
        return np.array(self.xhat_hist), np.array(self.P_hist), np.array(self.trace_hist)

'''# ===========================
# 仿真代码
# ===========================
if __name__ == "__main__":
    # 系统参数（二维状态，单通道测量）
    A = np.array([[0.9, 0.1],
                  [0.1, 0.8]])
    B = np.eye(2)                  # w_k ∈ R^2
    C = np.array([[1.0, 0.5]])     # y ∈ R^1
    D = np.array([[0.1]])          # v ∈ R^1
    F = np.zeros((2,2))
    Q = 0.01 * np.eye(2)
    R = 0.01 * np.eye(1)

    # 初始真值和估计
    x_true = np.array([1.0, -1.0])
    x0_hat = np.array([0.0, 0.0])
    P0 = np.eye(2)

    T = 300
    true_hist = []
    y_hist = []
    U = [np.zeros(2) for _ in range(T)]  # 控制输入为零

    # 生成真实轨迹和测量
    rng = np.random.default_rng(42)
    for k in range(T):
        w = rng.multivariate_normal(mean=np.zeros(2), cov=Q)
        x_true = A @ x_true + w
        v = rng.normal(0.0, np.sqrt(R[0,0]))
        y = (C @ x_true + D * v).reshape(-1)  # (m,)
        true_hist.append(x_true.copy())
        y_hist.append(y.copy())

    true_hist = np.array(true_hist)          # (T, n)
    y_hist = np.array(y_hist).reshape(T, -1) # (T, m)

    # 运行滤波器（严格按文档）
    filt = SMFUnconstrainedDocExact(A, B, C, D, F, Q, R, x0_hat, P0, solver="SCS", verbose=False)
    xhat_hist, P_hist, trace_hist = filt.run(Y=y_hist, U=U, display_interval=100)

    # 计算上下界（分量投影）
    upper_hist = []
    lower_hist = []
    for k in range(len(xhat_hist)):
        bounds = 2*np.sqrt(np.diag(P_hist[k]))  # 可视化用
        upper_hist.append(xhat_hist[k] + bounds)
        lower_hist.append(xhat_hist[k] - bounds)
    upper_hist = np.array(upper_hist)
    lower_hist = np.array(lower_hist)

    # 图1：估计值 vs 真实值 vs 测量值（展示第一个状态分量 x1）
    plt.figure(figsize=(12,5))
    plt.plot(true_hist[:,0], label="True state x1")
    plt.plot(xhat_hist[:,0], label="Estimate x1")
    plt.plot(y_hist[:,0], label="Measurement y")
    plt.legend()
    plt.title("估计 vs 真实 vs 测量")
    plt.xlabel("Time step")
    plt.ylabel("Value")
    plt.grid(True)
    plt.show()

    # 图2：估计值 vs 真实值 vs 上下界（展示第一个状态分量 x1）
    plt.figure(figsize=(12,5))
    plt.plot(true_hist[:,0], label="True state x1")
    plt.plot(xhat_hist[:,0], label="Estimate x1")
    plt.plot(upper_hist[:,0], 'r--', label="Upper bound")
    plt.plot(lower_hist[:,0], 'g--', label="Lower bound")
    plt.legend()
    plt.title("估计与上下界（集员滤波椭球投影）")
    plt.xlabel("Time step")
    plt.ylabel("Value")
    plt.grid(True)
    plt.show()
'''