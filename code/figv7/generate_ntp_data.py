import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['SimHei'] # 显示中文
from collections import deque
# -------------------------- 删去原代码：import generate_random --------------------------

def generate_ntp_data(duration=100, delta_t=1/32, sigma_eta=1e-7,
                      up_propagation=1e-5, down_propagation=1e-5,
                      window_size=20, init_hist_size=2000):
    times = int(duration / delta_t)
    # -------------------------- 核心修改：读取文本文件，替换generate_random调用 --------------------------
    try:
        # 从同文件夹读取数据，按列拆分（与保存顺序一致：increments, skew_series, up_delay, down_delay）
        load_data = np.loadtxt('random_sync_data.txt', delimiter='\t')
        increments = load_data[:, 0]  # 第1列：increments
        skew = load_data[:, 1]        # 第2列：skew_series（原代码变量名是skew，直接匹配）
        up_delay = load_data[:, 2]    # 第3列：up_delay
        down_delay = load_data[:, 3]  # 第4列：down_delay
        # 校验数据长度是否匹配，避免报错
        assert len(increments) == times, f"数据长度不匹配！文本文件有{len(increments)}行，需要{times}行"
        print("✅ 成功从random_sync_data.txt读取NTP随机数据")
    except FileNotFoundError:
        raise FileNotFoundError("❌ 未找到random_sync_data.txt！请先运行同文件夹的generate_random.py生成数据")
    except AssertionError as e:
        raise ValueError(e)
    # --------------------------------------------------------------------------------------

    processing_delay = 1e-6
    # 主从时钟
    record_master = np.zeros(times)
    record_slave = np.zeros(times)
    record_master[0] = 1.0
    record_slave[0] = 1.5
    for i in range(1, times):
        record_master[i] = record_master[0] + i * delta_t
        record_slave[i] = record_slave[i-1] + delta_t * (1 + skew[i-1])

    # NTP报文交换
    t1 = record_slave[:-1]
    t2 = record_master[:-1] + up_delay[:-1]
    t3 = t2 + processing_delay
    t4 = record_slave[:-1] + up_delay[:-1] + down_delay[:-1] + processing_delay

    RTT = (t4 - t1) - (t3 - t2)
    # 修正offset公式
    offset_est = ((t4 - t3) - (t2 - t1)) / 2

    # 初始化直方图
    hist_samples = RTT[:init_hist_size]
    q5 = np.percentile(hist_samples, 5)
    q30 = np.percentile(hist_samples, 30)

    window = deque(maxlen=window_size)
    toggle = 0  # 控制交替剔除策略

    # 输出记录
    times_out, offsets, offset_bounds, skews, skew_bounds, true_offsets = [], [], [], [], [], []

    # 主循环
    for sec in range(duration):
        start = sec * 32
        end = (sec+1) * 32
        if end > len(RTT): break

        rtt_sec = RTT[start:end]
        offset_sec = offset_est[start:end]

        # 更新直方图
        hist_samples = np.concatenate([hist_samples, rtt_sec])
        q5 = np.percentile(hist_samples, 5)
        q30 = np.percentile(hist_samples, 30)

        # 入窗过滤 + 更新逻辑
        for i in range(len(rtt_sec)):
            if q5 < rtt_sec[i] < q30:
                window.append((record_master[start+i], offset_sec[i], rtt_sec[i]))
                if len(window) > window_size:  # 超过窗口大小时手动剔除
                    if toggle % 2 == 0:
                        # 剔除最早进入的点
                        window.popleft()
                    else:
                        # 剔除RTT最大的点
                        max_idx = np.argmax([p[2] for p in window])
                        window.remove(window[max_idx])
                    toggle += 1

        if len(window) == window_size:
            # 选取该秒内大于q5的最小RTT点
            valid_idx = np.where(rtt_sec > q5)[0]
            if len(valid_idx) == 0:
                continue
            idx_sec = valid_idx[np.argmin(rtt_sec[valid_idx])]
            offset_obs = offset_sec[idx_sec]
            time_obs = record_master[start+idx_sec]

            # 窗口内最小RTT
            rtt_win = [p[2] for p in window]
            rtt_win_min = np.min(rtt_win)
            rtt_sec_min = np.min(rtt_sec[valid_idx])

            # epsilon估计
            rtt_sorted = np.sort(rtt_win)
            diffs = np.diff(rtt_sorted)
            epsilon_hat = np.max(diffs)

            delta = rtt_sec_min - rtt_win_min
            U_offset = delta + epsilon_hat

            # skew估计：横坐标改为主时钟时间
            t_vals = np.array([p[0] for p in window])
            y_vals = np.array([p[1] for p in window])
            A = np.vstack([t_vals, np.ones(len(t_vals))]).T
            m, b = np.linalg.lstsq(A, y_vals, rcond=None)[0]

            M = epsilon_hat
            skew_bound = M * np.sum(np.abs(t_vals - np.mean(t_vals))) / np.sum((t_vals - np.mean(t_vals))**2)

            times_out.append(time_obs)
            offsets.append(offset_obs)
            offset_bounds.append(U_offset)
            skews.append(m)
            skew_bounds.append(skew_bound)
            true_offsets.append(record_slave[start+idx_sec] - record_master[start+idx_sec])

    return times_out, offsets, offset_bounds, skews, skew_bounds, true_offsets, skew

# main函数
if __name__ == "__main__":
    times_out, offsets, offset_bounds, skews, skew_bounds, true_offsets, true_skew = generate_ntp_data()

    # 图1: offset对比
    plt.figure(figsize=(10,5))
    plt.plot(times_out, true_offsets, 'k-', label='真实offset')
    plt.plot(times_out, offsets, 'b-', label='估计offset')
    plt.plot(times_out, np.array(offsets)+np.array(offset_bounds), 'r--', label='offset上界')
    plt.plot(times_out, np.array(offsets)-np.array(offset_bounds), 'g--', label='offset下界')
    plt.xlabel('时间')
    plt.ylabel('offset')
    plt.legend()
    plt.title('真实offset与估计offset及上下界')
    plt.grid(True)
    plt.show()

    # 图2: skew对比
    plt.figure(figsize=(10,5))
    plt.plot(times_out, true_skew[:len(times_out)], 'k-', label='真实skew')
    plt.plot(times_out, skews, 'b-', label='估计skew')
    plt.plot(times_out, np.array(skews)+np.array(skew_bounds), 'r--', label='skew上界')
    plt.plot(times_out, np.array(skews)-np.array(skew_bounds), 'g--', label='skew下界')
    plt.xlabel('时间')
    plt.ylabel('skew')
    plt.legend()
    plt.title('真实skew与估计skew及上下界')
    plt.grid(True)
    plt.show()