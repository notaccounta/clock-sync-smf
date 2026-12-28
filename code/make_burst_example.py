"""Regenerate the single burst example used by the mechanism figure."""
import os, shutil, tempfile
import numpy as np
import generate_random_new as grn
import run_kf, run_smf_cf
import v9_common as common

RES = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
law, seed, cond = 'gamma', 2000, 'short'
tmp = tempfile.mkdtemp(prefix='burst_example_')
old = os.getcwd()
try:
    os.chdir(tmp)
    grn.generate_random_new(times=6400, delta_t=1/32, sigma_eta=2e-7,
                            noise=law, seed=seed, skew_model='ar1',
                            skew_tau=8.0, path='base.txt')
    raw = np.loadtxt('base.txt')
    sch = common.make_schedule(seed, cond)
    raw_b = common.apply_schedule(raw, sch)
    np.savetxt('random_sync_data.txt', raw_b, fmt='%.15f', delimiter='\t')
    r = run_smf_cf.run_smf_cf(duration=200, q_val=4e-12, q_gamma=1e-16,
                              r_factor=32.0, window_size=96)
    kf = run_kf.run_kf(duration=200, sigma_eta=2e-7, delta_t=1/32,
                       start_time=0, end_time=200, plot=False, return_full=True)
    t_pub, delta, x_pub, P_pub, alg1 = common.smf_project(r, alpha=4.0)
    m = (t_pub >= 111) & (t_pub <= 200)
    assert np.array_equal(t_pub[m], common.T_PUB)
    t = t_pub[m]
    t_k = r['times']
    idx = np.round((t_k - 1.0) * 32).astype(int)
    extra_down = (raw_b[idx, 3] - raw[idx, 3])[m]
    extra_up = (raw_b[idx, 2] - raw[idx, 2])[m]
    Uth = r['offset_bounds'][m]
    lam = r['lam'][m]
    xk, Pk = common.kf_on_alg1(r, alpha=4.0)
    xk_pub = np.column_stack([xk[:, 0] + delta * xk[:, 1], xk[:, 1]])[m]
    kf_idx = np.round((t_pub - 1.0) * 32).astype(int) - 1
    kf_x = kf['x_est'][kf_idx][m]
    true_off, true_sk = common.truth_at_pub(raw, common.T_PUB)
    ols = common.ols_estimate(raw_b, t)
    np.savez_compressed(os.path.join(RES, 'burst_example.npz'),
        t_pub=t, extra_down=extra_down, extra_up=extra_up, Uth=Uth, lam=lam,
        mean_off=common.mean_offset(raw_b, t), ols_off=ols[:, 0],
        alg1_off=alg1[m, 0], alg2_off=x_pub[m, 0], r3srkf_off=kf_x[:, 0],
        kf_alg1_off=xk_pub[:, 0], true_off=true_off, true_sk=true_sk,
        mean_sk=np.full(len(t), np.nan), ols_sk=ols[:, 1],
        alg1_sk=alg1[m, 1], alg2_sk=x_pub[m, 1], r3srkf_sk=kf_x[:, 1],
        kf_alg1_sk=xk_pub[:, 1], schedule=np.array(sch, dtype=object))
    print('wrote', os.path.join(RES, 'burst_example.npz'))
finally:
    os.chdir(old)
    shutil.rmtree(tmp, ignore_errors=True)
