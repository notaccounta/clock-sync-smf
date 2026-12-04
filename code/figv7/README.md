# Fig. 2–4 复现包（V7）

本目录是论文 Fig. 2–4 的**原始出图脚本**（V6 版），只改了图内字号与子图边距，曲线、配色、线宽、坐标范围、面板标题与 V6 完全一致。

## 与 V6 的唯一差别

| 项目 | V6 | 本目录 |
|---|---|---|
| 图内字号（`main.py` / `main_alg1.py`） | 25 / 28 / 32 | **46 / 46 / 36**（坐标刻度 38） |
| 两行子图边距 | `left=0.105, top=0.93, bottom=0.11, hspace=0.65` | `left=0.165, top=0.86, bottom=0.19, hspace=1.00` |
| CDF 子图边距 | `left=0.12, top=0.96, bottom=0.18` | `left=0.20, top=0.94, bottom=0.26` |

画布仍为 14×9 in（CDF 为 10×6），因此版面占位不变。

## 使用的 seed（与 V6 完全相同）

- **Fig. 2**（Alg. 1 观测与包络，α = 2）：normal 2006、gamma 2007、laplace 2201、mixed 2035
- **Fig. 3 / 4**（SMF vs R3SRKF，α = 4）：normal 1001、gamma 1000、laplace 1001、mixed 1000

其中 Fig. 2 的报文由 `generate_random_new(... seed=...)` 现场生成；Fig. 3/4 直接使用 `../../data/random_sync_<noise>_seed<k>.txt`（与 V6 出图时逐字节相同）。

## 运行

```bash
cd code/figv7
python run_figs.py
```

输出在 `figv7/figs_out/`。脚本运行时会打印每个图例的“建议插入宽度”，论文里按该宽度插图例即可使图例字号与子图一致：

- `alg1_legend.png`：约 1.14\columnwidth（论文取 0.98，略小于子图字号）
- `alg2_diff_legend.png`：0.86\columnwidth
- `alg2_cdf_legend.png`：0.32\columnwidth

依赖：numpy、scipy、matplotlib（本目录自带 `run_kf.py`、`run_smf_cf.py`、`run_smf.py`、`set_membership_filter.py` 等 V6 同版本模块）。
