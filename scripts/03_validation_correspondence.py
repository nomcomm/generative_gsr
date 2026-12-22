"""Validation of the correspondence between synthetic and real audience GSR.

1. Reference: published configuration across 1,000 synthetic audiences; noise ceiling
2. Global lagged cross-correlation (+/- 10 s)
3. Co-timed (zero-lag) windowed correlation (30-s windows, 5-s steps) against circular-shift surrogates
4. (removed: dynamic time warping; lag-flexible methods do not fit a stimulus-locked design)
5. Event timing: AI-annotated onsets vs. 1,000 random onset timelines
6. Model variants (sensitivity, nothing fitted)
7. Event-level responses of the real audience
8. Largest real-audience peaks traced back to the film (superseded by 07_peak_correspondence.py)

Run twice:  python 03_validation_correspondence.py matched    (primary)
            python 03_validation_correspondence.py published  (synthetic signals not filtered)
"matched" applies the real data's 0.05 Hz high-pass filter to the synthetic signals,
so both audiences go through the same preprocessing. Writes results/03_validation/<mode>/.
"""
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import butter, filtfilt, find_peaks
from scipy.stats import spearmanr, ttest_1samp

import gsr_model as gm

np.random.seed(2026)
MODE = sys.argv[1] if len(sys.argv) > 1 else 'matched'
assert MODE in ('matched', 'published')
OUT = Path(__file__).resolve().parents[1] / 'results' / '03_validation' / MODE
OUT.mkdir(parents=True, exist_ok=True)
FS, DUR = gm.FS, gm.DURATION
N_AUD = 1000        # synthetic audiences for the reference distribution
N_VAR = 200         # audiences per model variant
N_PERM = 1000

real = gm.load_real()
n = min(real.shape[1], DUR * FS)
real = real[:, :n]
real_mean = real.mean(0)
t = np.arange(n) / FS


def corr(a, b):
    return np.corrcoef(a, b)[0, 1]


HP_B, HP_A = butter(2, 0.05 / (FS / 2), 'high')   # same cutoff as the real-data preprocessing


def audience(events=gm.MOVIE_EVENTS, **kw):
    m, mat = gm.generate_synthetic_audience(96, DUR, FS, events, **kw)
    m, mat = m[:n], mat[:, :n]
    if MODE == 'matched':
        mat = filtfilt(HP_B, HP_A, mat, axis=1)
        mat = (mat - mat.mean(1, keepdims=True)) / mat.std(1, keepdims=True)
        m = mat.mean(0)
    return m, mat


def shifted(x, rng):
    return np.roll(x, rng.integers(FS * 15, n - FS * 15))


rng = np.random.default_rng(2026)
S = {'mode': MODE}

# ---------------------------------------------------------------- 1 reference
ref_r = []
for k in range(N_AUD):
    m, mat = audience()
    if k == 0:
        synth_mean, synth_mat = m, mat
    ref_r.append(corr(m, real_mean))
ref_r = np.array(ref_r)
synth_r = corr(synth_mean, real_mean)
null = np.array([corr(real_mean, shifted(synth_mean, rng)) for _ in range(N_PERM)])


def split_half(mat, k=1000):
    out = []
    for _ in range(k):
        p = rng.permutation(mat.shape[0])
        h = mat.shape[0] // 2
        out.append(corr(mat[p[:h]].mean(0), mat[p[h:]].mean(0)))
    return np.mean(out)


sh_real, sh_syn = split_half(real), split_half(synth_mat)
rel_real, rel_syn = 2 * sh_real / (1 + sh_real), 2 * sh_syn / (1 + sh_syn)
ceiling = np.sqrt(rel_real * rel_syn)
S['reference'] = dict(
    r_example=synth_r, p_circular_shift=float(np.mean(null >= synth_r)),
    null_95th=float(np.percentile(null, 95)),
    r_mean_1000=ref_r.mean(), r_sd_1000=ref_r.std(), r_2p5=np.percentile(ref_r, 2.5),
    r_97p5=np.percentile(ref_r, 97.5),
    splithalf_real=sh_real, splithalf_synth=sh_syn,
    reliability_real_mean_SB=rel_real, reliability_synth_mean_SB=rel_syn,
    noise_ceiling=ceiling, r_over_ceiling=ref_r.mean() / ceiling)

# ---------------------------------------------------------------- 2 global lag
def lagged(a, b, L):
    if L >= 0:
        return corr(a[L:], b[:len(b) - L])
    return corr(a[:L], b[-L:])


lags = np.arange(-10 * FS, 10 * FS + 1)
xc = np.array([lagged(real_mean, synth_mean, L) for L in lags])   # L>0: real lags synth
S['global_lag'] = dict(r_lag0=xc[lags == 0][0], r_max=xc.max(), lag_at_max_s=lags[xc.argmax()] / FS)

# ---------------------------------------------------------------- 3 co-timed windowed correlation
W, STEP = 30 * FS, 5 * FS
starts = np.arange(0, n - W + 1, STEP)


def wcorr(a, b):
    return np.array([corr(a[s0:s0 + W], b[s0:s0 + W]) for s0 in starts])


wl = wcorr(real_mean, synth_mean)
wl_null = np.array([wcorr(real_mean, shifted(synth_mean, rng)) for _ in range(1000)])
thr = np.percentile(wl_null, 95, axis=0)
sig = wl > thr
centers = (starts + W / 2) / FS
pd.DataFrame(dict(window_center_s=centers, r=wl, null95=thr, significant=sig)).to_csv(OUT / 'windowed_cotimed_corr.csv', index=False)
S['windowed_cotimed'] = dict(n_windows=len(starts), median_r=np.median(wl), frac_windows_positive=float(np.mean(wl > 0)),
                             frac_windows_above_null95=sig.mean(), expected_frac_by_chance=0.05,
                             significant_window_centers_s=centers[sig].round(1).tolist())

# ---------------------------------------------------------------- 5 random event timelines
amps = [a for _, a in gm.MOVIE_EVENTS]
rand_r = []
rand_events = []
for _ in range(N_PERM):
    on = np.sort(rng.uniform(5, 300, len(amps)))
    ev = list(zip(on, rng.permutation(amps)))
    rand_events.append(ev)
    rand_r.append(corr(audience(ev)[0], real_mean))
rand_r = np.array(rand_r)
S['random_timelines'] = dict(r_mean=rand_r.mean(), r_95th=np.percentile(rand_r, 95),
                             p_ai_vs_random=float(np.mean(rand_r >= ref_r.mean())))

# arrays for the figures (10_figures.py): example audience, distribution, random timelines
np.savez_compressed(OUT / 'arrays.npz', synth_mat=synth_mat.astype('float32'), synth_mean=synth_mean,
                    ref_r=ref_r, rand_r=rand_r, null_example=null)

# ---------------------------------------------------------------- 6 model variants
variants = {
    'published': dict(),
    'unweighted (all intensities = 1)': dict(events=[(o, 1.0) for o, _ in gm.MOVIE_EVENTS]),
    'strong events only (intensity >= 2, 7 events)': dict(events=[e for e in gm.MOVIE_EVENTS if e[1] >= 2]),
    'peak events only (intensity = 3, 2 events)': dict(events=[e for e in gm.MOVIE_EVENTS if e[1] >= 3]),
    'no spontaneous responses': dict(spont=False),
    'faster IRF (rise 0.5 s, decay 2 s)': dict(tau_rise=0.5, tau_decay=2.0),
    'slower IRF (rise 1.0 s, decay 5 s)': dict(tau_rise=1.0, tau_decay=5.0),
}
rows = []
for name, kw in variants.items():
    rs = [corr(audience(**kw)[0], real_mean) for _ in range(N_VAR)]
    rows.append(dict(variant=name, r_mean=np.mean(rs), r_sd=np.std(rs)))
var = pd.DataFrame(rows)
var.to_csv(OUT / 'model_variants.csv', index=False)
S['variants'] = var.round(3).to_dict('records')

# ---------------------------------------------------------------- 7 event-level real responses
ev_rows = []
for on, amp in gm.MOVIE_EVENTS:
    pre = real[:, int((on - 2) * FS):int(on * FS)].mean(1)
    post = real[:, int((on + 1) * FS):int((on + 6) * FS)].mean(1)
    d = post - pre
    tt = ttest_1samp(d, 0)
    ev_rows.append(dict(onset_s=on, intensity=amp, real_change_z=d.mean(), t=tt.statistic, p=tt.pvalue))
ev = pd.DataFrame(ev_rows)
ev['p_fdr_sig'] = False
order = np.argsort(ev.p.values)
m_ = len(ev)
for rank, i in enumerate(order, 1):
    if ev.p.values[i] <= 0.05 * rank / m_:
        ev.loc[ev.index[order[:rank]], 'p_fdr_sig'] = True
ev.to_csv(OUT / 'event_level_real_responses.csv', index=False)
rho = spearmanr(ev.intensity, ev.real_change_z)
S['event_level'] = dict(n_events=len(ev), n_positive=int((ev.real_change_z > 0).sum()),
                        n_sig_fdr_positive=int((ev.p_fdr_sig & (ev.real_change_z > 0)).sum()),
                        spearman_intensity_vs_response=rho.statistic, p=rho.pvalue)

# ---------------------------------------------------------------- 8 peaks traced back
pk, _ = find_peaks(real_mean, distance=10 * FS)
top = np.sort(pk[np.argsort(real_mean[pk])[-8:]])
back = top / FS - 4.5   # typical stimulus-to-peak delay (latency + rise)
onsets = np.array([o for o, _ in gm.MOVIE_EVENTS])
near = np.array([np.min(np.abs(onsets - x)) for x in back])
hits = int((near <= 5).sum())
null_hits = [int(sum(np.min(np.abs(np.array([o for o, _ in e]) - x)) <= 5 for x in back)) for e in rand_events]
S['peaks_traced_back'] = dict(peak_times_s=(top / FS).round(1).tolist(), traced_to_s=back.round(1).tolist(),
                              nearest_event_dist_s=near.round(1).tolist(), hits_within_5s=hits,
                              random_timelines_mean_hits=float(np.mean(null_hits)),
                              p=float(np.mean(np.array(null_hits) >= hits)))

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, gridspec_kw=dict(height_ratios=[1.4, 1]))
ax[0].plot(t, real_mean / real_mean.std(), color='dimgrey', lw=1.6, label='Real audience (mean, z)')
ax[0].plot(t, synth_mean / synth_mean.std(), color='dodgerblue', lw=1.6, label='Synthetic audience (mean, z)')
for o, amp in gm.MOVIE_EVENTS:
    for a_ in ax:
        a_.axvline(o, color='k', ls='--', lw=0.4 + 0.5 * amp, alpha=0.35)
ax[0].legend(loc='upper left', fontsize=8); ax[0].set_ylabel('z')
ax[1].bar(centers, wl, width=4, color=np.where(sig, 'crimson', 'lightgrey'))
ax[1].plot(centers, thr, color='k', lw=0.8, label='95th percentile, shifted surrogates')
ax[1].axhline(0, color='k', lw=0.5)
ax[1].set_ylabel('r (30-s window, zero lag)'); ax[1].set_xlabel('Time (s)'); ax[1].legend(fontsize=8, loc='lower left')
fig.tight_layout(); fig.savefig(OUT / 'fig_windowed_cotimed.png', dpi=150)

fig, ax = plt.subplots(1, 1, figsize=(6, 4))
ax.hist(rand_r, bins=40, color='lightgrey', label='random event timelines')
ax.hist(ref_r, bins=40, color='dodgerblue', alpha=0.7, label='AI-annotated timeline')
ax.set_xlabel('r (synthetic vs. real audience mean)'); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / 'fig_ai_vs_random_timelines.png', dpi=150)


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return round(float(o), 4)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ---------------------------------------------------------------- 9 checks (run last: nothing above depends on them)
if MODE == 'matched':
    # (a) high-pass cutoff applied to the synthetic data: the real-data pipeline used 0.05 Hz
    #     (second-order Butterworth, forward-backward); other cutoffs for comparison only
    cut = {}
    auds = [gm.generate_synthetic_audience(96, DUR, FS, gm.MOVIE_EVENTS)[1][:, :n] for _ in range(N_VAR)]
    for fc in (0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2):
        b_, a_ = butter(2, fc / (FS / 2), 'high')
        rs = []
        for mat in auds:
            f_ = filtfilt(b_, a_, mat, axis=1)
            f_ = (f_ - f_.mean(1, keepdims=True)) / f_.std(1, keepdims=True)
            rs.append(corr(f_.mean(0), real_mean))
        cut[f'{fc} Hz'] = float(np.mean(rs))
    cut['no filter'] = float(np.mean([corr(mat.mean(0), real_mean) for mat in auds]))
    # (b) split-half correlation of the real audience with many random splits (Monte Carlo error < .001)
    zr = (real - real.mean(1, keepdims=True)) / real.std(1, keepdims=True)
    sh = []
    for _ in range(20000):
        p = rng.permutation(96)
        sh.append(corr(zr[p[:48]].mean(0), zr[p[48:]].mean(0)))
    S['checks'] = dict(r_mean_by_highpass_cutoff=cut, n_audiences_cutoff=N_VAR,
                       splithalf_real_20000_splits=float(np.mean(sh)))

json.dump(clean(S), open(OUT / 'summary.json', 'w'), indent=2)
print(json.dumps(clean(S), indent=2))
