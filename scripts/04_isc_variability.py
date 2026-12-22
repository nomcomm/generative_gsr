"""Inter-subject synchrony of real vs. synthetic audiences, and what drives the gap.

All synthetic data use matched preprocessing (0.05 Hz high-pass, z-score), as in
03_validation_correspondence.py (mode "matched").

1. ISC of the real audience vs. the published synthetic configuration
   (split-half, leave-one-out, mean pairwise)
2. Individual level: each real viewer vs. the real leave-one-out mean and vs. the synthetic mean
3. Variability grid: attentional dropout x idiosyncratic sudomotor noise
   -> ISC and correspondence with the real audience mean
4. Calibrated configuration (ISC matched to the real audience): correspondence, ISC distribution

Writes results/04_isc_variability/.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import butter, filtfilt

import gsr_model as gm

np.random.seed(2027)
rng = np.random.default_rng(2027)
OUT = Path(__file__).resolve().parents[1] / 'results' / '04_isc_variability'
OUT.mkdir(parents=True, exist_ok=True)
FS, DUR = gm.FS, gm.DURATION
HP_B, HP_A = butter(2, 0.05 / (FS / 2), 'high')

real = gm.load_real()
n = min(real.shape[1], DUR * FS)
real = real[:, :n]
real_mean = real.mean(0)


def corr(a, b):
    return np.corrcoef(a, b)[0, 1]


def audience(**kw):
    _, mat = gm.generate_synthetic_audience(96, DUR, FS, gm.MOVIE_EVENTS, **kw)
    mat = filtfilt(HP_B, HP_A, mat[:, :n], axis=1)
    return (mat - mat.mean(1, keepdims=True)) / mat.std(1, keepdims=True)


def zrows(m):
    return (m - m.mean(1, keepdims=True)) / m.std(1, keepdims=True)


def isc_metrics(mat, k=200):
    z = zrows(mat)
    N = z.shape[0]
    tot = z.sum(0)
    loo = np.array([corr(z[i], (tot - z[i]) / (N - 1)) for i in range(N)])
    C = np.corrcoef(z)
    pair = C[np.triu_indices(N, 1)].mean()
    sh = []
    for _ in range(k):
        p = rng.permutation(N)
        sh.append(corr(z[p[:N // 2]].mean(0), z[p[N // 2:]].mean(0)))
    return dict(split_half=np.mean(sh), loo_mean=loo.mean(), pairwise=pair), loo


S = {}
# ------------------------------------------------------------------ 1 real vs published
real_m, real_loo = isc_metrics(real, 1000)
pub = [audience() for _ in range(20)]
pub_ms = [isc_metrics(m)[0] for m in pub]
pub_m = {k: np.mean([x[k] for x in pub_ms]) for k in pub_ms[0]}
pub_loo = isc_metrics(pub[0])[1]
S['real'] = real_m
S['synthetic_published'] = pub_m
S['synthetic_published']['r_with_real_mean'] = np.mean([corr(m.mean(0), real_mean) for m in pub])

# ------------------------------------------------------------------ 2 individual level
syn_mean = pub[0].mean(0)
tot = zrows(real).sum(0)
ind_real = np.array([corr(real[i], (tot - zrows(real)[i]) / 95) for i in range(96)])
ind_syn = np.array([corr(real[i], syn_mean) for i in range(96)])
S['individual'] = dict(real_vs_real_loo_mean=ind_real.mean(), real_vs_synth_mean=ind_syn.mean(),
                       ratio=ind_syn.mean() / ind_real.mean(),
                       n_viewers_positive_with_synth=int((ind_syn > 0).sum()))

# ------------------------------------------------------------------ 3 variability grid
DROPS = [(0.0, 0.0), (0.0, 0.5), (0.25, 0.75), (0.5, 1.0)]
NOISE = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]
rows = []
for dr in DROPS:
    for ns in NOISE:
        ms, rs = [], []
        for _ in range(15):
            m = audience(dropout_range=dr, noise_sd=ns)
            ms.append(isc_metrics(m, 50)[0]); rs.append(corr(m.mean(0), real_mean))
        rows.append(dict(dropout_mean=np.mean(dr), noise_sd=ns,
                         split_half=np.mean([x['split_half'] for x in ms]),
                         loo=np.mean([x['loo_mean'] for x in ms]),
                         pairwise=np.mean([x['pairwise'] for x in ms]),
                         r_with_real_mean=np.mean(rs), r_sd=np.std(rs)))
grid = pd.DataFrame(rows)
grid.to_csv(OUT / 'variability_grid.csv', index=False)
grid['dist'] = (grid.loo - real_m['loo_mean']).abs() + (grid.split_half - real_m['split_half']).abs()
best = grid.sort_values('dist').iloc[0]
S['grid_best_match'] = best.drop('dist').to_dict()

# ------------------------------------------------------------------ 4 calibrated configuration
cal_kw = dict(dropout_range=DROPS[[np.mean(d) for d in DROPS].index(best.dropout_mean)], noise_sd=best.noise_sd)
cal = [audience(**cal_kw) for _ in range(200)]
cal_r = np.array([corr(m.mean(0), real_mean) for m in cal])
cal_ms = [isc_metrics(m, 50)[0] for m in cal[:20]]
cal_m = {k: np.mean([x[k] for x in cal_ms]) for k in cal_ms[0]}
cal_loo = isc_metrics(cal[0])[1]
S['synthetic_calibrated'] = dict(config=dict(dropout_mean=float(best.dropout_mean), noise_sd=float(best.noise_sd)),
                                 **cal_m, r_with_real_mean=cal_r.mean(), r_sd=cal_r.std(),
                                 r_2p5=np.percentile(cal_r, 2.5), r_97p5=np.percentile(cal_r, 97.5))

# ------------------------------------------------------------------ figures
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
bins = np.linspace(-0.2, 1, 50)
ax[0].hist(real_loo, bins, alpha=.6, color='dimgrey', label='real')
ax[0].hist(pub_loo, bins, alpha=.6, color='dodgerblue', label='synthetic (published)')
ax[0].hist(cal_loo, bins, alpha=.6, color='darkorange', label='synthetic (calibrated)')
ax[0].set_xlabel('leave-one-out ISC per viewer'); ax[0].legend(fontsize=8)
piv = grid.pivot(index='dropout_mean', columns='noise_sd', values='loo')
im = ax[1].imshow(piv.values, origin='lower', cmap='viridis', aspect='auto')
ax[1].set_xticks(range(len(NOISE)), NOISE); ax[1].set_yticks(range(len(DROPS)), piv.index)
ax[1].set_xlabel('idiosyncratic noise SD'); ax[1].set_ylabel('mean dropout'); ax[1].set_title(f'LOO ISC (real = {real_m["loo_mean"]:.2f})')
for (yy, xx), v in np.ndenumerate(piv.values):
    ax[1].text(xx, yy, f'{v:.2f}\nr={grid.pivot(index="dropout_mean", columns="noise_sd", values="r_with_real_mean").values[yy, xx]:.2f}',
               ha='center', va='center', fontsize=7, color='w')
fig.tight_layout(); fig.savefig(OUT / 'fig_isc.png', dpi=150)


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return round(float(o), 4)
    if isinstance(o, np.integer):
        return int(o)
    return o


json.dump(clean(S), open(OUT / 'summary.json', 'w'), indent=2)
print(json.dumps(clean(S), indent=2))
print(grid.round(3).to_string())
