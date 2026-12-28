"""Shared helpers for the V9 stationary/burst/ablation experiments."""
from __future__ import annotations

import numpy as np

DT = 1.0 / 32.0
C_SCALE = 1e6
T_PUB = np.arange(111.0, 201.0)
J_PUB = (32 * (T_PUB - 1)).astype(int)


def theta_from_raw(raw):
    """True offset at packet times; packet 0 is at t=1.0 with offset 0.5."""
    return 0.5 + np.r_[0.0, np.cumsum(raw[:-1, 1] / 32.0)]


def truth_at_pub(raw, t_pub=T_PUB):
    theta = theta_from_raw(raw)
    j = np.round((np.asarray(t_pub) - 1.0) * 32).astype(int)
    return theta[j], raw[j, 1]


def mean_offset(raw, t_pub=T_PUB):
    theta = theta_from_raw(raw)
    j = np.round((np.asarray(t_pub) - 1.0) * 32).astype(int)
    z = theta + (raw[:, 3] - raw[:, 2]) / 2.0
    return z[j[:, None] - np.arange(1, 33)].mean(1)


def ols_estimate(raw, t_pub=T_PUB):
    theta = theta_from_raw(raw)
    j = np.round((np.asarray(t_pub) - 1.0) * 32).astype(int)
    z = theta + (raw[:, 3] - raw[:, 2]) / 2.0
    t = np.arange(-192, 0) / 32.0
    return np.linalg.lstsq(np.c_[np.ones(192), t],
                           z[j[:, None] - np.arange(192, 0, -1)].T,
                           rcond=None)[0].T


def smf_project(r, alpha=4.0):
    """Project Algorithm-2 state/ellipsoid from t_k to t_pub.

    Returns t_pub, delta, x_pub, P_pub and the observation arrays.  The caller
    masks to 111--200 s.
    """
    t_k = r['times']
    t_pub = np.floor(t_k + 1e-9) + 1.0
    delta = t_pub - t_k
    x_pub = np.column_stack([r['xhat'][:, 0] + delta * r['xhat'][:, 1],
                             r['xhat'][:, 1]])
    P_pub = np.empty_like(r['P'])
    Qm = np.diag([4e-12, 1e-16])
    import run_smf_cf
    for k in range(len(t_k)):
        A = np.array([[1.0, delta[k]], [0.0, 1.0]])
        P_pub[k] = run_smf_cf._outer_sum(A, r['P'][k], Qm)
    alg1 = np.column_stack([r['Z'][:, 0] + delta * r['Z'][:, 1],
                            r['Z'][:, 1]])
    return t_pub, delta, x_pub, P_pub, alg1


def kf_on_alg1(r, alpha=4.0):
    """Ordinary KF using the same Algorithm-1 observations and R_k.

    Standard covariance prediction (A P A^T + Q); no ellipsoidal intersection.
    Returns state estimates and covariances at the update instants.
    """
    T = len(r['times'])
    z = C_SCALE * r['Z']
    u = r['offset_bounds']
    v = r['skew_bounds']
    Q = C_SCALE ** 2 * np.diag([4e-12, 1e-16])
    P = C_SCALE ** 2 * 2.0 * np.diag([u[0] ** 2, v[0] ** 2])
    x = z[0].copy()
    xs = np.empty_like(z)
    Ps = np.empty((T, 2, 2))
    xs[0], Ps[0] = x, P
    for k in range(1, T):
        A = np.array([[1.0, r['times'][k] - r['times'][k - 1]], [0.0, 1.0]])
        xp = A @ x
        Pp = A @ P @ A.T + Q
        R = C_SCALE ** 2 * 2.0 * alpha ** 2 * np.diag([u[k] ** 2, v[k] ** 2])
        K = Pp @ np.linalg.pinv(Pp + R)
        x = xp + K @ (z[k] - xp)
        P = (np.eye(2) - K) @ Pp
        P = 0.5 * (P + P.T)
        xs[k], Ps[k] = x, P
    return xs / C_SCALE, Ps / C_SCALE ** 2


def make_schedule(seed, cond):
    """Return [(start_s, length_s, direction), ...] for a controlled burst.

    The schedule is deterministic from the seed and the condition.  Short
    bursts are 5 s every 20 s; long bursts are 20 s; symmetric bursts act on
    both directions; persistent is a fixed downlink offset for the whole run.
    """
    if cond == 'none':
        return []
    if cond == 'persistent':
        return [(0.0, 220.0, 'down')]
    rng = np.random.default_rng(seed + 100000)
    if cond == 'short':
        out = []
        for cycle in (111.0, 131.0, 151.0, 171.0):
            start = cycle + 2.0 + rng.integers(0, 9)
            out.append((float(start), 5.0,
                        'down' if rng.random() < 0.5 else 'up'))
        return out
    if cond == 'long':
        out = []
        for lo, hi in ((115.0, 135.0), (155.0, 175.0)):
            start = lo + rng.integers(0, int(hi - lo) + 1)
            out.append((float(start), 20.0,
                        'down' if rng.random() < 0.5 else 'up'))
        return out
    if cond == 'symmetric':
        out = []
        for cycle in (111.0, 131.0, 151.0, 171.0):
            start = cycle + 2.0 + rng.integers(0, 9)
            out.append((float(start), 5.0, 'both'))
        return out
    raise ValueError(cond)


def apply_schedule(raw, schedule, amplitude=20e-6):
    t = 1.0 + np.arange(len(raw)) * DT
    raw = raw.copy()
    for start, length, direction in schedule:
        m = (t >= start) & (t < start + length)
        if direction in ('down', 'both'):
            raw[m, 3] += amplitude
        if direction in ('up', 'both'):
            raw[m, 2] += amplitude
    return raw


def burst_mask(t, schedule):
    m = np.zeros(len(t), dtype=bool)
    for start, length, _ in schedule:
        m |= (np.asarray(t) >= start) & (np.asarray(t) < start + length)
    return m


def metrics(err):
    err = np.asarray(err, float)
    return dict(bias=float(np.mean(err)),
                rmse=float(np.sqrt(np.mean(err ** 2))),
                p95=float(np.percentile(np.abs(err), 95)))


def recovery_time(t_pub, err, schedule, threshold=5e-6, hold=3,
                  horizon=20.0):
    """Mean time after each burst end until |err| <= threshold for `hold`
    consecutive publication instants (within `horizon` seconds).

    Bursts with no valid recovery within the horizon contribute `horizon`.
    Returns NaN when there is no finite burst.
    """
    if not schedule or any(start == 0.0 and length >= 200.0
                           for start, length, _ in schedule):
        return np.nan
    recoveries = []
    for start, length, _ in schedule:
        end = start + length
        candidates = np.where((t_pub >= end) & (t_pub <= end + horizon))[0]
        if len(candidates) == 0:
            continue
        hit = None
        for i in candidates:
            if i + hold > len(t_pub):
                break
            if np.all(np.abs(err[i:i + hold]) <= threshold):
                hit = t_pub[i] - end
                break
        recoveries.append(horizon if hit is None else hit)
    return float(np.mean(recoveries)) if recoveries else np.nan
