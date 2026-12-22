"""Experiment 2 (V8): asynchronous observations, closed-form SMF, and a
common-publication-time comparison with R3SRKF.

Protocol
--------
* One observation per second, produced by Algorithm 1.  The observation refers
  to t_k (the send time of the minimum-RTT packet of that second) but is
  published at the end of the second, t_pub = floor(t_k) + 1.
* The SMF update is performed at t_k.  Its state and ellipsoid are then
  propagated to t_pub with A(t_pub - t_k) and Q.
* R3SRKF is read at the last packet before t_pub, so both estimators see the
  same packet record up to the common information cutoff.
* Metrics are evaluated at t_pub over 111--200 s (90 publication instants).
* lambda is optimized over [0, 1] with the endpoint/tie-break rules of the
  manuscript.  The positive floors on U_theta and U_gamma are applied in
  generate_ntp_data.py before the alpha scaling.

The archived V6/V7 protocol read R3SRKF at t_k with an off-by-one generator
index; this file is the corrected protocol used in the manuscript.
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

DUR, DT = 200, 1 / 32
BURN = 111.0                      # first common publication time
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

        # common publication times and the common truth on the 32 Hz grid
        true_grid = kf['record_master']
        true_off_32 = kf['true_offset']
        true_sk_32 = kf['true_skew']

        for alpha in ALPHAS:
            r = run_smf_cf.run_smf_cf(duration=DUR, q_val=4e-12, q_gamma=1e-16,
                                      r_factor=2.0 * alpha ** 2, window_size=96)
            t_k = r['times']
            t_pub = np.floor(t_k + 1e-9) + 1.0
            delta = t_pub - t_k

            # Propagate the SMF state and ellipsoid to the common publication
            # time.  The point estimate keeps the skew component; the offset
            # is advanced by delta * skew.
            x_pub = np.column_stack([r['xhat'][:, 0] + delta * r['xhat'][:, 1],
                                     r['xhat'][:, 1]])
            P_pub = np.empty_like(r['P'])
            Qm = np.diag([4e-12, 1e-16])
            for k in range(len(t_k)):
                A = np.array([[1.0, delta[k]], [0.0, 1.0]])
                P_pub[k] = run_smf_cf._outer_sum(A, r['P'][k], Qm)

            true_off_pub = np.interp(t_pub, true_grid, true_off_32)
            true_sk_pub = np.interp(t_pub, true_grid, true_sk_32)

            idx = np.clip(np.round((t_pub - 1.0) / DT).astype(int) - 1,
                          0, kf['n_steps'] - 1)
            e_all = x_pub - np.column_stack([true_off_pub, true_sk_pub])
            ek_all = kf['x_est'][idx] - np.column_stack([true_off_pub, true_sk_pub])
            alg1_pub = np.column_stack([r['Z'][:, 0] + delta * r['Z'][:, 1],
                                        r['Z'][:, 1]])
            e1_all = alg1_pub - np.column_stack([true_off_pub, true_sk_pub])

            m = (t_pub >= BURN) & (t_pub <= DUR)
            e = e_all[m]
            ek = ek_all[m]
            cj, po, ps, outage, tr, mineig, nin, ntot = cov_stats(e, P_pub[m])
            lam = r['lam'][m]
            row = dict(noise=kind, seed=seed, alpha=alpha, n_eval=int(m.sum()),
                       eval_start=float(np.min(t_pub[m])),
                       eval_end=float(np.max(t_pub[m])),
                       publication_delay_mean=float(np.mean(delta[m])),
                       publication_delay_max=float(np.max(delta[m])),
                       max_packet_index=int(np.max(idx[m])),
                       cutoff_time=float(np.max(t_pub[m])),
                       smf_std_offset=np.std(e[:, 0]),
                       smf_mse_offset=np.mean(e[:, 0] ** 2),
                       smf_std_skew=np.std(e[:, 1]),
                       smf_mse_skew=np.mean(e[:, 1] ** 2),
                       kf_std_offset=np.std(ek[:, 0]),
                       kf_mse_offset=np.mean(ek[:, 0] ** 2),
                       kf_std_skew=np.std(ek[:, 1]),
                       kf_mse_skew=np.mean(ek[:, 1] ** 2),
                       alg1_std_offset=np.std(e1_all[m, 0]),
                       alg1_std_skew=np.std(e1_all[m, 1]),
                       c_joint=cj, proj_offset=po, proj_skew=ps,
                       max_outage=outage, trace_mean=tr, min_eig=mineig,
                       n_in_encl=nin,
                       lam_mean=float(np.nanmean(lam)),
                       lam_at0=100 * float(np.mean(lam <= 1e-9)),
                       lam_at1=100 * float(np.mean(lam >= 1 - 1e-9)))
            rows.append(row)
            if alpha == 4:
                np.savez_compressed(
                    os.path.join(RES, f'run_{kind}_s{seed}.npz'),
                    t_k=t_k, t_pub=t_pub, xhat=r['xhat'], P=r['P'],
                    x_pub=x_pub, P_pub=P_pub, X_true=r['X_true'], Z=r['Z'],
                    lam=r['lam'], kf_idx=idx, kf_x=kf['x_est'],
                    true_off=true_off_pub, true_sk=true_sk_pub)
            print(f"[{kind:8s} {seed} a={alpha}] SMF {row['smf_std_offset']:.3e}/"
                  f"{row['smf_std_skew']:.3e}  KF {row['kf_std_offset']:.3e}/"
                  f"{row['kf_std_skew']:.3e}  Cj={cj:5.1f}% out={outage:3d} "
                  f"tr={tr:.2e} lam0={row['lam_at0']:.0f}% lam1={row['lam_at1']:.0f}%",
                  flush=True)

with open(os.path.join(RES, 'exp2_v6_runs.csv'), 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print("\n=== summary: 10 seeds, alpha=4 (publication-time evaluation) ===")
for kind in KINDS:
    for alpha in ALPHAS:
        sub = [r for r in rows if r['noise'] == kind and r['alpha'] == alpha]
        g = lambda k: float(np.mean([s[k] for s in sub]))
        print(f"{kind:8s} a={alpha}  MSE0={g('smf_mse_offset'):.3e} STD0={g('smf_std_offset'):.3e}"
              f" MSE1={g('smf_mse_skew'):.2e} STD1={g('smf_std_skew'):.2e}"
              f"  Cj={g('c_joint'):.1f}% out={g('max_outage'):.1f} tr={g('trace_mean'):.2e}"
              f"  lam0={g('lam_at0'):.0f}% lam1={g('lam_at1'):.0f}%")
print("\nKF (same packets, read at the common publication times):")
for kind in KINDS:
    sub = [r for r in rows if r['noise'] == kind and r['alpha'] == 4]
    g = lambda k: float(np.mean([s[k] for s in sub]))
    print(f"{kind:8s}  KF MSE0={g('kf_mse_offset'):.3e} STD0={g('kf_std_offset'):.3e}"
          f"  MSE1={g('kf_mse_skew'):.2e} STD1={g('kf_std_skew'):.2e}")
print("\nwrote", os.path.join(RES, 'exp2_v6_runs.csv'))
