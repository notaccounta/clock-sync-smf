import numpy as np
import matplotlib.pyplot as plt
# -------------------------- 删去原代码：import generate_random --------------------------

def generate_data(duration=2000, sigma_eta=1e-9, up_propagation=1e-5, 
                  down_propagation=1e-5, delta_t=1):

    # 计算时间步数
    times_ntp = int(duration / (1/32))
    # -------------------------- 核心修改：读取文本文件，替换generate_random调用 --------------------------
    try:
        # 从同文件夹读取数据，按列拆分（与保存顺序一致：increments, skew_series, up_delay, down_delay）
        load_data = np.loadtxt('random_sync_data.txt', delimiter='\t')
        increments = load_data[:, 0]  # 第1列：increments
        skew_series = load_data[:, 1] # 第2列：skew_series
        up_delay = load_data[:, 2]    # 第3列：up_delay
        down_delay = load_data[:, 3]  # 第4列：down_delay
        # 校验数据长度是否匹配，避免报错
        assert len(increments) == times_ntp, f"数据长度不匹配！文本文件有{len(increments)}行，需要{times_ntp}行"
        print("✅ 成功从random_sync_data.txt读取PTP随机数据")
    except FileNotFoundError:
        raise FileNotFoundError("❌ 未找到random_sync_data.txt！请先运行同文件夹的generate_random.py生成数据")
    except AssertionError as e:
        raise ValueError(e)
    # --------------------------------------------------------------------------------------

    times = int(duration / delta_t)
    # 原始数据固定为 32 Hz（1/32 s）。当 delta_t=1 s（1 Hz）时抽取每 32 个样本，
    # 当 delta_t=1/32 s（32 Hz）时使用全部样本，实现同频率公平对比。
    sample_step = max(1, int(round(delta_t / (1.0 / 32.0))))
    skew_ptp = skew_series[::sample_step] 
    up_delay_ptp = up_delay[::sample_step] 
    down_delay_ptp = down_delay[::sample_step]
    # 初始化记录数组
    times_ptp = int(duration / delta_t) 
    record_master = np.arange(1, times_ptp+1) * delta_t 
    record_slave = np.zeros(times_ptp)
    # 设置初始值
    record_master[0] = 1.0
    record_slave[0] = 1.5
    record_master = np.zeros(times + 1)
    record_slave = np.zeros(times + 1)
    estimate_offset = np.zeros(times + 1)
    estimate_skew = np.zeros(times + 1)

    # 设置初始值
    record_master[0] = 1.0
    record_slave[0] = 1.5
    estimate_offset[0] = 0.4
    estimate_skew[0] = 0.0

    # 向量化计算
    # 生成master时间序列
    record_master[1:] = record_master[0] + np.arange(1, times + 1) * delta_t

    # 计算slave时间序列
    # slave[i] = slave[i-1] + delta_t * (skew[i-1] + 1)
    # 使用累积和实现
    record_slave[1:] = record_slave[0] + np.cumsum(delta_t * (skew_ptp[:times] + 1))

    processing_delay = 1e-6
    # 计算中间变量
    master_send = record_master[:-1]  # 所有发送时刻的master时间
    slave_receive = record_slave[:-1] + up_delay_ptp[:times]  # slave接收时刻

    # 注意：这里0.1的处理时间需要根据实际情况调整
    slave_send = slave_receive + processing_delay # slave发送时刻

    # 计算master接收时刻
    # 注意：这里需要处理分母为0的情况
    master_receive = master_send + up_delay_ptp[:times] + down_delay_ptp[:times] + processing_delay

    # 计算offset估计
    temp_offset = (slave_receive - master_send - (master_receive - slave_send)) / 2
    estimate_offset[1:] = temp_offset

    # 计算skew估计
    # temp_skew = (temp_offset - estimate_offset[:-1]) / delta_t
    temp_skew = (temp_offset - estimate_offset[:times]) / delta_t
    estimate_skew[1:] = temp_skew

    record_master = record_master[0:times]
    record_slave = record_slave[0:times]
    true_offset = record_slave - record_master

    return record_master,record_slave,true_offset,estimate_offset,estimate_skew,skew_ptp

# 可选：保留原验证代码（若需要）
if __name__ == "__main__":
    ptp_master, ptp_slave, ptp_true_offset, ptp_est_offset, ptp_est_skew, ptp_skew = generate_data()
    print(f"PTP数据生成完成，主时钟长度：{len(ptp_master)}，真实offset长度：{len(ptp_true_offset)}")