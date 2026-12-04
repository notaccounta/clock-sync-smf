"""实验二（第三轮审稿后的修正版）：异步观测 + 闭区间 λ 规则。

变化（相对 exp2_cf）：
  1. 观测在它自己的时刻更新（异步观测模型），不再把观测当作"秒末"的值；
  2. λ 在 [0,1] 上精确求最小，含端点判据与同形 tie-break；
  3. KF 仍在同一批报文上 32 Hz 递推，并在同一时刻读取比较；
  4. 统计窗 t >= 110 s（即 110–200 s，共 90 个输出点）。

报文流复用 exp2_cf/data 下的同一批 seed（不重新生成，保证与上一版可比）。
输出：第三次修改/第三次修改的实验结果/exp2_async/
"""

import csv
import os
import shutil

import numpy as np

import run_kf
import run_smf_cf

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.normpath(os.path.join(HERE, '..', 'results'))
os.makedirs(RES, exist_ok=True)
os.makedirs(os.path.join(RES, 'data'), exist_ok=True)

DUR, DT = 200, 1 / 32
BURN = 110.0
KINDS = ('normal', 'gamma', 'laplace', 'mixed')
SEEDS = tuple(range(1000, 1010))
ALPHAS = (1, 2, 4)


def cov_stats(e, P):
    n = len(e)
    mah, diagP, eigmin = [], [], []
    for k in range(n):
        Pk = 0.5 * (P[k] + P[k].T)
        w, V = np.linalg.eigh(Pk)
        eigmin.append(w[0])
        w = np.maximum(w, 0)
        Pps = (V * w) @ V.T
        diagP.append(np.diag(Pps))
        mah.append(float(e[k] @ np.linalg.pinv(Pps) @ e[k]))
    mah = np.array(mah)
    diagP = np.array(diagP)
    comp = np.abs(e) <= np.sqrt(np.maximum(diagP, 0))
    in_el = mah <= 1
    max_out, cur = 0, 0
    for ok in in_el:
        cur = 0 if ok else cur + 1
        max_out = max(max_out, cur)
    return (100 * np.mean(in_el), 100 * np.mean(comp[:, 0]), 100 * np.mean(comp[:, 1]),
            max_out, float(np.mean([np.trace(p) for p in P])), float(np.min(eigmin)),
            int(in_el.sum()), int(n))


rows = []
for kind in KINDS:
    for seed in SEEDS:
        src = os.path.join(SRC, 'data', f'random_sync_{kind}_seed{seed}.txt')
        shutil.copyfile(src, 'random_sync_data.txt')
        kf = run_kf.run_kf(duration=DUR, sigma_eta=2e-7, delta_t=DT,
                           start_time=0, end_time=DUR, plot=False, return_full=True)
        for alpha in ALPHAS:
            r = run_smf_cf.run_smf_cf(duration=DUR, q_val=4e-12, q_gamma=1e-16,
                                      r_factor=2.0 * alpha ** 2, window_size=96)
            t = r['times']
            m = t >= BURN
            e = r['xhat'][m] - r['X_true'][m]
            idx = np.clip(np.round((t[m] - 1.0) / DT).astype(int), 0, kf['n_steps'] - 1)
            ek = kf['x_est'][idx] - r['X_true'][m]
            cj, po, ps, outage, tr, mineig, nin, ntot = cov_stats(e, r['P'][m])
            lam = r['lam'][m]
            row = dict(noise=kind, seed=seed, alpha=alpha, n_eval=int(m.sum()),
                       smf_std_offset=np.std(e[:, 0]), smf_mse_offset=np.mean(e[:, 0] ** 2),
                       smf_std_skew=np.std(e[:, 1]), smf_mse_skew=np.mean(e[:, 1] ** 2),
                       kf_std_offset=np.std(ek[:, 0]), kf_mse_offset=np.mean(ek[:, 0] ** 2),
                       kf_std_skew=np.std(ek[:, 1]), kf_mse_skew=np.mean(ek[:, 1] ** 2),
                       alg1_std_offset=np.std((r['Z'][m] - r['X_true'][m])[:, 0]),
                       alg1_std_skew=np.std((r['Z'][m] - r['X_true'][m])[:, 1]),
                       c_joint=cj, proj_offset=po, proj_skew=ps, max_outage=outage,
                       trace_mean=tr, min_eig=mineig, n_in_encl=nin,
                       lam_mean=float(np.nanmean(lam)),
                       lam_at0=100 * float(np.mean(lam <= 1e-9)),
                       lam_at1=100 * float(np.mean(lam >= 1 - 1e-9)))
            rows.append(row)
            if alpha == 2:
                np.savez_compressed(os.path.join(RES, f'run_{kind}_s{seed}.npz'),
                                    t=t, xhat=r['xhat'], P=r['P'], X_true=r['X_true'],
                                    Z=r['Z'], lam=r['lam'], kf_idx=idx, kf_x=kf['x_est'])
            print(f"[{kind:8s} {seed} a={alpha}] SMF {row['smf_std_offset']:.3e}/"
                  f"{row['smf_std_skew']:.3e}  KF {row['kf_std_offset']:.3e}/"
                  f"{row['kf_std_skew']:.3e}  Cj={cj:5.1f}% out={outage:3d} "
                  f"tr={tr:.2e} lam0={row['lam_at0']:.0f}% lam1={row['lam_at1']:.0f}%",
                  flush=True)

with open(os.path.join(RES, 'exp2_v6_runs.csv'), 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print("\n=== 汇总：3 seed 均值（α=2 为主报告配置）===")
for kind in KINDS:
    for alpha in ALPHAS:
        sub = [r for r in rows if r['noise'] == kind and r['alpha'] == alpha]
        g = lambda k: float(np.mean([s[k] for s in sub]))
        print(f"{kind:8s} a={alpha}  MSE0={g('smf_mse_offset'):.3e} STD0={g('smf_std_offset'):.3e}"
              f" MSE1={g('smf_mse_skew'):.2e} STD1={g('smf_std_skew'):.2e}"
              f"  Cj={g('c_joint'):.1f}% out={g('max_outage'):.1f} tr={g('trace_mean'):.2e}"
              f"  lam0={g('lam_at0'):.0f}% lam1={g('lam_at1'):.0f}%")
print("\nKF（同一批报文/同一时刻，与 α 无关）:")
for kind in KINDS:
    sub = [r for r in rows if r['noise'] == kind and r['alpha'] == 2]
    g = lambda k: float(np.mean([s[k] for s in sub]))
    print(f"{kind:8s}  KF MSE0={g('kf_mse_offset'):.3e} STD0={g('kf_std_offset'):.3e}"
          f"  MSE1={g('kf_mse_skew'):.2e} STD1={g('kf_std_skew'):.3e}"
          f"  | Alg1 STD0={g('alg1_std_offset'):.3e} STD1={g('alg1_std_skew'):.2e}")
print("\nwrote", os.path.join(RES, 'exp2_v6_runs.csv'))
