"""Recompute the V9 tables from the archived CSV files.

No simulation is run.  The script only aggregates

    results/exp1_alg1_coverage_summary.csv     (Table I)
    results/exp2_v9_runs.csv                   (Tables II and IV)
    results/exp3_v9_burst.csv                  (Table III)
    results/exp4_v9_ablation.csv               (KF ablation)

exactly as described in the manuscript.  Run it from `code/`.
"""
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, '..', 'results'))

NOISES = ('normal', 'gamma', 'laplace', 'mixed')
LABEL = {'normal': 'Normal', 'gamma': 'Gamma', 'laplace': 'Laplace', 'mixed': 'Mixed'}


def load(name):
    with open(os.path.join(RES, name), encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def mean(xs):
    return sum(xs) / len(xs)


def std(xs):
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5


def table1():
    rows = load('exp1_alg1_coverage_summary.csv')
    print('\n=== Table I: Algorithm-1 empirical coverage (%) ===')
    print(f"{'Noise':<8}{'alpha':>6}{'offset':>22}{'skew':>18}{'U<=0':>6}")
    for kind in NOISES:
        for a in ('1', '2', '4'):
            r = [x for x in rows if x['noise'] == kind and
                 abs(float(x['alpha']) - float(a)) < 1e-9][0]
            print(f"{LABEL[kind]:<8}{a:>6}"
                  f"{float(r['offset_mean']):>14.2f} +- {float(r['offset_std']):<4.2f}"
                  f"{float(r['skew_mean']):>10.2f} +- {float(r['skew_std']):<4.2f}"
                  f"{r['u_nonpos']:>6}")


def table2():
    rows = load('exp2_v9_runs.csv')
    print('\n=== Table II: stationary comparison, alpha=4, 10 seeds (STD/MSE) ===')
    print(f"{'Noise':<8}{'method':<8}{'STD_off':>16}{'MSE_off':>16}"
          f"{'STD_sk':>14}{'MSE_sk':>14}")
    for kind in NOISES:
        sub = [r for r in rows if r['noise'] == kind and r['alpha'] == '4']
        for pre, tag in (('mean', 'Mean'), ('ols', 'OLS'), ('alg1', 'Alg.1'),
                         ('smf', 'Alg.2'), ('kf', 'R3SRKF')):
            def f(k):
                return [float(r[k]) for r in sub]
            off = (f"{mean(f(pre+'_std_offset'))*1e6:>8.3f} +- "
                   f"{std(f(pre+'_std_offset'))*1e6:<4.3f}")
            off_mse = (f"{mean(f(pre+'_mse_offset'))*1e12:>8.3f} +- "
                       f"{std(f(pre+'_mse_offset'))*1e12:<4.3f}")
            if pre == 'mean':
                sk = f"{'---':>14}{'---':>14}"
            else:
                sk = (f"{mean(f(pre+'_std_skew'))*1e6:>8.3f} +- "
                      f"{std(f(pre+'_std_skew'))*1e6:<4.3f}"
                      f"{mean(f(pre+'_mse_skew'))*1e12:>8.3f} +- "
                      f"{std(f(pre+'_mse_skew'))*1e12:<4.3f}")
            print(f"{LABEL[kind]:<8}{tag:<8}{off:>16}{off_mse:>16}{sk:>28}")


def table3():
    rows = load('exp3_v9_burst.csv')
    print('\n=== Table III: short unilateral burst, offset RMSE (us), 20 seeds ===')
    print(f"{'Noise':<8}{'Mean':>10}{'OLS':>10}{'Alg.1':>10}{'Alg.2':>10}{'R3SRKF':>10}")
    for kind in NOISES:
        vals = []
        for method in ('mean', 'ols', 'alg1', 'alg2', 'r3srkf'):
            sub = [r for r in rows if r['law'] == kind and r['cond'] == 'short'
                   and r['method'] == method]
            vals.append(mean([float(r['off_rmse']) for r in sub]) * 1e6)
        print(f"{LABEL[kind]:<8}" + ''.join(f'{v:>10.3f}' for v in vals))


def table4():
    rows = load('exp2_v9_runs.csv')
    print('\n=== Table IV: coverage/alpha (mean over 10 seeds) ===')
    print(f"{'Noise':<8}{'alpha':>6}{'MSE':>10}{'C_upd':>9}{'C_pub':>9}"
          f"{'out':>7}{'trace':>10}")
    for kind in NOISES:
        for a in ('1', '2', '4'):
            sub = [r for r in rows if r['noise'] == kind and r['alpha'] == a]
            g = lambda k: mean([float(r[k]) for r in sub])  # noqa: E731
            print(f"{LABEL[kind]:<8}{a:>6}{g('smf_mse_offset')*1e12:>10.3f}"
                  f"{g('c_joint_update'):>9.1f}{g('c_joint'):>9.1f}"
                  f"{g('max_outage'):>7.1f}{g('trace_mean')*1e12:>10.2f}")


def table5():
    rows = load('exp4_v9_ablation.csv')
    print('\n=== KF(Alg.1) ablation: point error and coverage (10 seeds) ===')
    print(f"{'Noise':<8}{'cond':<12}{'Alg2 STD':>11}{'KF STD':>10}"
          f"{'Alg2 cov':>10}{'KF cov':>10}")
    for kind in NOISES:
        for cond in ('stationary', 'short'):
            sub = [r for r in rows if r['law'] == kind and r['cond'] == cond]
            g = lambda k: mean([float(r[k]) for r in sub])  # noqa: E731
            print(f"{LABEL[kind]:<8}{cond:<12}{g('alg2_std_off')*1e6:>11.3f}"
                  f"{g('kf_std_off')*1e6:>10.3f}{g('alg2_cov'):>10.1f}"
                  f"{g('kf_cov_std'):>10.1f}")


if __name__ == '__main__':
    table1()
    table2()
    table3()
    table4()
    table5()
