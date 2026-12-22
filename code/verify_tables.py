"""Recompute the numbers of Tables I--III from the archived CSV files.

No simulation is run: the script only aggregates

    results/exp1_alg1_coverage_per_realization.csv   (100 realizations x 4 noises x alpha)
    results/exp2_v6_runs.csv                         (4 noises x 10 seeds x alpha)

exactly as described in the manuscript.  Run it from `code/`:

    python verify_tables.py

The printed values are the ones that appear in Table I, Table II and Table III.
"""
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, '..', 'results'))

NOISES = ('normal', 'gamma', 'laplace', 'mixed')
LABEL = {'normal': 'Normal', 'gamma': 'Gamma', 'laplace': 'Laplace', 'mixed': 'Mixed'}


def mean(xs):
    return sum(xs) / len(xs)


def std(xs):
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5


def load(name):
    with open(os.path.join(RES, name), encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def table1():
    rows = load('exp1_alg1_coverage_per_realization.csv')
    print('\n=== Table I: empirical coverage of the Algorithm-1 bounds (%) ===')
    print(f"{'Noise':<8}{'alpha':>6}{'offset (%)':>22}{'skew (%)':>18}{'U<=0':>6}")
    for kind in NOISES:
        for a in ('1', '2', '4'):
            hit = [r for r in rows if r['noise'] == kind and abs(float(r['alpha']) - float(a)) < 1e-9]
            if not hit:
                continue
            r = hit[0]
            print(f"{LABEL[kind]:<8}{a:>6}"
                  f"{float(r['offset_mean']):>14.2f} +- {float(r['offset_std']):<4.2f}"
                  f"{float(r['skew_mean']):>10.2f} +- {float(r['skew_std']):<4.2f}"
                  f"{r['u_nonpos']:>6}")


def table2():
    rows = load('exp2_v6_runs.csv')
    print('\n=== Table II: Algorithm 2 vs R3SRKF (alpha=4, mean +- sd over 10 seeds; '
          'publication-time evaluation 111--200 s) ===')
    print(f"{'Noise':<8}{'method':<9}{'STD_off(us)':>16}{'MSE_off(us^2)':>17}"
          f"{'STD_sk(us/s)':>17}{'MSE_sk':>12}")
    for kind in NOISES:
        sub = [r for r in rows if r['noise'] == kind and r['alpha'] == '4']
        if not sub:
            continue
        for tag, pre in (('Alg.2', 'smf'), ('R3SRKF', 'kf')):
            f = lambda k: [float(r[k]) for r in sub]          # noqa: E731
            print(f'{LABEL[kind]:<8}{tag:<9}'
                  f'{mean(f(pre+"_std_offset"))*1e6:>9.3f} +- {std(f(pre+"_std_offset"))*1e6:<4.3f}'
                  f'{mean(f(pre+"_mse_offset"))*1e12:>9.3f} +- {std(f(pre+"_mse_offset"))*1e12:<5.3f}'
                  f'{mean(f(pre+"_std_skew"))*1e6:>9.3f} +- {std(f(pre+"_std_skew"))*1e6:<4.3f}'
                  f'{mean(f(pre+"_mse_skew"))*1e12:>11.3f}')


def table3():
    rows = load('exp2_v6_runs.csv')
    print('\n=== Table III: sensitivity to the bound scale alpha (mean over 10 seeds; '
          'publication-time evaluation 111--200 s) ===')
    print(f"{'Noise':<8}{'alpha':>6}{'MSE_off(us^2)':>15}{'C_joint(%)':>12}"
          f"{'outage':>8}{'tr(WP)(us^2)':>14}")
    for kind in NOISES:
        for a in ('1', '2', '4'):
            sub = [r for r in rows if r['noise'] == kind and r['alpha'] == a]
            if not sub:
                continue
            g = lambda k: mean([float(r[k]) for r in sub])     # noqa: E731
            print(f'{LABEL[kind]:<8}{a:>6}{g("smf_mse_offset")*1e12:>15.3f}'
                  f'{g("c_joint"):>12.1f}{g("max_outage"):>8.1f}'
                  f'{g("trace_mean")*1e12:>14.2f}')
    a4 = [r for r in rows if r['alpha'] == '4']
    print(f'max over the ten realizations of the mean outage at alpha=4: '
          f'{max(float(r["max_outage"]) for r in a4):.0f}')


if __name__ == '__main__':
    table1()
    table2()
    table3()
