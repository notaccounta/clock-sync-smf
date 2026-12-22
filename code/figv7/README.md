# Fig. 2–4 复现包（V8）

本目录是论文 Fig. 2–4 的原始出图脚本。绘图版式（图内字号 46/38/36、画布
14×9 in / 10×6 in、配色、线宽、面板标题、图例条）与 V7 相同；曲线由 V8 的
修正协议重新生成。

## 与 V7 的差别

- **Fig. 3 / 4**：SMF 与 R3SRKF 都在共同发布时间
  `t_pub = floor(t_k) + 1` 上评估。SMF 的观测在 `t_k` 更新后传播到 `t_pub`；
  R3SRKF 读取 `t_pub` 前最后一个报文。PTP 生成器使用与 NTP 相同的物理方向和
  包索引（`estimate_offset[k]` 对应 packet k）。
- **Fig. 2**：Algorithm 1 的观测与包络逻辑不变；只增加了 `generate_ntp_data.py`
  中的正下限（1 ns / 1 ns/s），这四组 seed 均未触发，因此 Fig. 2 与 V7 逐字节一致。
- 评估区间从 110–200 s 改为 111–200 s（90 个发布时间点）。
- 图形脚本只走闭式 SMF 路径（`SMF_CF=1`）；历史 SDP 分支不再用于论文图。

## 使用的 seed（与 V6/V7 相同）

- **Fig. 2**（Alg. 1 观测与包络，α = 2）：normal 2006、gamma 2007、laplace 2201、mixed 2035
- **Fig. 3 / 4**（SMF vs R3SRKF，α = 4）：normal 1001、gamma 1000、laplace 1001、mixed 1000

Fig. 2 的报文由 `generate_random_new(... seed=...)` 现场生成；Fig. 3/4 直接使用
`../../data/random_sync_<noise>_seed<k>.txt`。

## 运行

```bash
cd code/figv7
python run_figs.py
```

输出在 `figv7/figs_out/`。脚本运行时会打印每个图例的“建议插入宽度”：

- `alg1_legend.png`：约 1.14\columnwidth（论文取 0.98）
- `alg2_diff_legend.png`：0.86\columnwidth
- `alg2_cdf_legend.png`：0.32\columnwidth

依赖：numpy、scipy、matplotlib。本目录自带 V8 同版本的
`run_kf.py`、`generate_ptp_data.py`、`generate_ntp_data.py`、`run_smf_cf.py`
等模块，以及历史 `run_smf.py`、`set_membership_filter.py`。
