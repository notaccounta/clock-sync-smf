# Fig. 2–4 复现包（V9）

本目录是论文 Fig. 2–4 的原始出图脚本。绘图版式沿用 V7/V8：图内字号
46/38/36、画布 14×9 in、配色、线宽、面板标题、共享图例条。

## V9 的变化

- **Fig. 2**：Algorithm 1 的窗口改为 96，RTT 历史从空开始、每个包只入史一次；
  四幅图用 V9 数据重画；图例由 `make_alg1_legend.py` 单独生成。
- **Fig. 3**：由旧版 `alg2_*_diff` 跟踪图改为四面板突发机制图：
  (a) 额外单向时延；(b) \(U_\theta\) 与 \(\lambda\)；(c) 时偏误差；(d) 频偏误差。
  四个面板为 `alg2_burst_a.png`–`alg2_burst_d.png`，顶部共享图例为一行，包含
  downlink/uplink extra 与 Mean/OLS/R3SRKF/Alg. 2；横轴缩放到 111–162 s（前三个突发）。
  为降低拥挤，(c) 显示 Mean/OLS/R3SRKF/Alg. 2，(d) 显示 OLS/R3SRKF/Alg. 2；完整比较见
  Table III 和 5.4。数据来自 `run_burst_v9.py` 保存的 `results/burst_example.npz`
  （Gamma，seed 2000）。
- **Fig. 4**：由 KDE 平滑 CDF 改为阶梯经验 CDF，按 10 个 seed 合并（每类 900 点）；
  浅色线为逐 seed 曲线，竖向点线为 pooled P95。脚本 `main_cdf_v9.py`。
- 评估区间为 111–200 s（90 个发布点）；SMF 在 \(t_k\) 更新后传播到
  \(t_{\rm pub}=\lfloor t_k\rfloor+1\)，R3SRKF 读取 \(t_{\rm pub}\) 前最后一个报文。
- 仅走闭式 SMF 路径（`SMF_CF=1`）；历史 SDP 分支不用于论文图。

## 使用的 seed

- **Fig. 2**（Alg. 1 观测与包络，α = 2，窗长 96）：normal 2006、gamma 2007、
  laplace 2201、mixed 2035。
- **Fig. 3**（突发机制，α = 4）：gamma 2000，短时单向突发。
- **Fig. 4**（经验 CDF，α = 4）：seeds 1000–1009，每类 10 个 seed 合并。

Fig. 2 的报文由 `generate_random_new(... seed=...)` 现场生成；Fig. 4 使用
`../../data/random_sync_<noise>_seed<k>.txt`。

## 运行

```bash
cd code/figv7
python main_alg1.py          # 或由 ../run_exp1_cf.py 统一生成 Fig. 2
python main_burst_v9.py      # Fig. 3
python main_cdf_v9.py        # Fig. 4
python make_alg1_legend.py   # Fig. 2 图例条
python make_graphical_abstract.py
```

各脚本的 `FIG_SAVE_DIR` 可指定输出目录；论文图最终复制到
`../../Elsevier version/`。

依赖：numpy、scipy、matplotlib。本目录保留 V8/V9 的
`run_kf.py`、`generate_ptp_data.py`、`generate_ntp_data.py`、`run_smf_cf.py`
等模块，以及历史 `run_smf.py`、`set_membership_filter.py`。
