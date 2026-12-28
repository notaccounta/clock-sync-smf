import numpy as np
from scipy.stats import lognorm


def _noise_components(kind, rng, times):
    """按论文 Section V 的四种噪声模型生成单向随机延迟（单位：s）。

    kind:
        'normal'   N(0, 2^2)
        'gamma'    |Gamma(k=1, theta=4)|
        'laplace'  |Laplace(mu=4, b=4)|
        'mixed'    N(0,2^2) + 0.5*(|Gamma| + |Laplace|)
                   与既有 Mixed 数据同构造（三项直接相加会使延迟量级翻倍，
                   与实验数据汇总中的旧数据不符）。
    """
    if kind == 'normal':
        return rng.normal(0, 2, times) * 1e-6
    if kind == 'gamma':
        return np.abs(rng.gamma(1, 4, times)) * 1e-6
    if kind == 'laplace':
        return np.abs(rng.laplace(4, 4, times)) * 1e-6
    if kind == 'mixed':
        return (rng.normal(0, 2, times)
                + 0.5 * np.abs(rng.gamma(1, 4, times))
                + 0.5 * np.abs(rng.laplace(4, 4, times))) * 1e-6
    raise ValueError(f'unknown noise kind: {kind}')


def generate_random_new(times, delta_t=1/32, sigma_eta=1e-7, up_propagation=1e-5,
                        down_propagation=1e-5, noise='mixed', seed=None,
                        path='random_sync_data.txt', skew_model='white',
                        skew_tau=5.0):
    """
    skew 的生成方式：
      'white'（默认，与既有数据一致）：γ_k ~ N(0, sigma_eta²)，逐点独立
      'ar1'  ：一阶马尔可夫（慢变），γ_k = φ·γ_{k-1} + η_k，
               φ = exp(-Δ/τ)，σ_η = sigma_eta·√(1-φ²)，τ = skew_tau 秒
               —— 稳态标准差仍为 sigma_eta，但相关时间 ~τ，更接近真实晶振漂移

    noise : 'mixed'（默认）| 'normal' | 'gamma' | 'laplace'
    seed  : None 时保持原行为（每次不同）；给定时可复现
    path  : 输出文件名（默认 random_sync_data.txt）
    """
    rng = np.random.default_rng(seed) if seed is not None else np.random

    if skew_model == 'white':
        skew_series = rng.normal(0.0, sigma_eta, times)
    elif skew_model == 'ar1':
        phi = np.exp(-delta_t / max(skew_tau, delta_t))
        eta = rng.normal(0.0, sigma_eta * np.sqrt(max(1 - phi ** 2, 1e-12)), times)
        skew_series = np.zeros(times)
        # Stationary initial value BEFORE the recursion: the chain must start
        # from its stationary distribution, not from zero.
        skew_series[0] = eta[0] / np.sqrt(max(1 - phi ** 2, 1e-12))
        for k in range(1, times):
            skew_series[k] = phi * skew_series[k - 1] + eta[k]
    else:
        raise ValueError(f'unknown skew_model: {skew_model}')

    # 为保持返回结构一致，仍然生成一个 "increments" 列（此处设为零）
    increments = np.zeros(times)

    # 上下行噪声：默认 'mixed' = N(0,2^2) + 0.5*(|Gamma| + |Laplace|)，
    # 与论文 Section V 的表述及既有 Mixed 实验数据一致
    up_noise = _noise_components(noise, rng, times)
    down_noise = _noise_components(noise, rng, times)

    up_delay = up_propagation + up_noise
    down_delay = down_propagation + down_noise

    # 按列拼接并保存（保持与原函数相同的文件名和列顺序）
    save_data = np.column_stack((increments, skew_series, up_delay, down_delay))
    np.savetxt(path, save_data, fmt='%.15f', delimiter='\t')
    print(f"✅ 随机数据已保存：{path}（共{times}行，noise={noise}，seed={seed}）")

    return increments, skew_series, up_delay, down_delay


# 主函数：运行本文件直接生成数据并保存（无需其他调用）
if __name__ == "__main__":
    # 这里的参数需要和NTP/PTP最终调用的参数一致！！！
    # 示例：按PTP的默认参数生成（duration=2000 → times_ntp=2000/(1/32)=64000）
    # 若用NTP默认duration=100 → times=3200，按需修改
    generate_random_new(
        times=6400,    # 核心：times = duration/(1/32)
        delta_t=1/32,
        sigma_eta=5e-7,  # 按PTP默认1e-9，若用NTP则改为1e-7
        up_propagation=1e-5,
        down_propagation=1e-5
    )
