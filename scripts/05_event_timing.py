"""Validation of the AI-annotated event timeline.

Uses low-level audiovisual features of the film at 20 Hz (film_features.py; the film itself
is not part of the repository, the features are cached in data/00_real_data/film_features_20hz.npz):
audio loudness onsets (log-RMS rise) and visual change (frame difference, luminance).

1. Do the AI onsets coincide with audiovisual transients? (vs. random times)
2. Timing offset of each AI event relative to the nearest strong transient
3. Per-event latency of the real audience response
4. Low-level salience baselines (no AI): top transients as events; continuous features
5. AI timeline snapped to the nearest strong transient (uses the film only, not GSR)
All synthetic audiences use matched preprocessing (0.05 Hz high-pass).
Writes results/05_event_timing/.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import butter, filtfilt, find_peaks, convolve
from scipy.ndimage import uniform_filter1d

import gsr_model as gm
import film_features as ff

np.random.seed(2028)
rng = np.random.default_rng(2028)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / '05_event_timing'
OUT.mkdir(parents=True, exist_ok=True)
FS, DUR = gm.FS, gm.DURATION
HP_B, HP_A = butter(2, 0.05 / (FS / 2), 'high')

real = gm.load_real()
n = min(real.shape[1], DUR * FS)
real = real[:, :n]
real_mean = real.mean(0)
AI = gm.MOVIE_EVENTS
ai_on = np.array([o for o, _ in AI], float)


def corr(a, b):
    return np.corrcoef(a, b)[0, 1]


def z(x):
    return (x - x.mean()) / x.std()


# ------------------------------------------------------------------ features
F = ff.features()
logrms, aud_on, lum, vis_ch = F['logrms'], F['aud_on'], F['lum'], F['vis']

L = min(n, len(aud_on), len(vis_ch))
aud_on, vis_ch, lum, logrms = aud_on[:L], vis_ch[:L], lum[:L], logrms[:L]
trans = np.maximum(z(aud_on), z(vis_ch))          # combined audiovisual transient strength
t = np.arange(L) / FS
S = dict(n_samples_features=L, film_duration_s=round(L / FS, 2))

# ------------------------------------------------------------------ 1 AI onsets vs transients
def strength_at(on, win=1.0):
    i0, i1 = int(max(0, (on - win) * FS)), int(min(L, (on + win) * FS))
    return trans[i0:i1].max()


ai_str = np.array([strength_at(o) for o in ai_on])
rand_str = np.array([[strength_at(o) for o in rng.uniform(5, 310, len(ai_on))] for _ in range(2000)]).mean(1)
S['ai_vs_transients'] = dict(mean_transient_z_at_ai_onsets=ai_str.mean(), random_mean=rand_str.mean(),
                             random_95th=np.percentile(rand_str, 95), p=float(np.mean(rand_str >= ai_str.mean())))

# ------------------------------------------------------------------ 2 offset to nearest strong transient
pk, _ = find_peaks(trans, height=3, distance=2 * FS)        # strong transients (z > 3)
pk_t = pk / FS
rows = []
for (on, amp), s_ in zip(AI, ai_str):
    near = pk_t[np.abs(pk_t - on) <= 10]
    off = (near[np.argmin(np.abs(near - on))] - on) if len(near) else np.nan
    rows.append(dict(onset_s=on, intensity=amp, transient_z_within_1s=s_, nearest_strong_transient_offset_s=off))
ev = pd.DataFrame(rows)

# ------------------------------------------------------------------ 3 per-event latency in real data
irf = gm.bateman_irf(np.linspace(0, 15, 15 * FS))
lat = []
for on in ai_on:
    seg0, seg1 = int((on - 5) * FS), int(min(n, (on + 20) * FS))
    seg = real_mean[seg0:seg1]
    best = (-2, np.nan)
    for d in np.arange(-5, 12.01, 0.25):  # onset-to-response delay
        tmpl = np.zeros(seg1 - seg0)
        k = int((5 + d) * FS)
        if 0 <= k < len(tmpl):
            tmpl[k] = 1
            tmpl = convolve(tmpl, irf)[:len(tmpl)]
            r = corr(seg, tmpl)
            if r > best[0]:
                best = (r, d)
    lat.append(best)
ev['real_best_delay_s'] = [b[1] for b in lat]
ev['real_fit_r'] = [b[0] for b in lat]
ev.to_csv(OUT / 'event_timing.csv', index=False)
S['per_event'] = dict(n_events_with_strong_transient_within_2s=int((ev.nearest_strong_transient_offset_s.abs() <= 2).sum()),
                      n_events_with_strong_transient_within_10s=int(ev.nearest_strong_transient_offset_s.notna().sum()),
                      median_abs_offset_s=float(ev.nearest_strong_transient_offset_s.abs().median()),
                      real_delay_median_s=float(ev.real_best_delay_s.median()),
                      real_delay_IQR_s=[float(ev.real_best_delay_s.quantile(.25)), float(ev.real_best_delay_s.quantile(.75))],
                      model_assumed_delay_s='latency 2.5 s (SD 1.5) + rise of the impulse response')


# ------------------------------------------------------------------ 4/5 alternative timelines
def audience_r(events, k=100):
    out = []
    for _ in range(k):
        _, mat = gm.generate_synthetic_audience(96, DUR, FS, events)
        mat = filtfilt(HP_B, HP_A, mat[:, :n], axis=1)
        mat = (mat - mat.mean(1, keepdims=True)) / mat.std(1, keepdims=True)
        out.append(corr(mat.mean(0)[:L], real_mean[:L]))
    return np.mean(out), np.std(out)


top, _ = find_peaks(trans, distance=5 * FS)
top15 = np.sort(top[np.argsort(trans[top])[-15:]]) / FS
lowlevel_events = [(float(o), 1.0) for o in top15]

snapped = []
for on, amp in AI:
    near = [p for p in pk_t if abs(p - on) <= 5]
    snapped.append((float(min(near, key=lambda p: abs(p - on))) if near else on, amp))

timelines = {
    'AI timeline (as published)': AI,
    'AI timeline, equal weights': [(o, 1.0) for o, _ in AI],
    'low-level: 15 strongest audiovisual transients': lowlevel_events,
    'AI + low-level (union, equal weights)': [(o, 1.0) for o, _ in AI] + lowlevel_events,
    'AI timeline snapped to nearest strong transient (<= 5 s)': snapped,
}
tl = pd.DataFrame([dict(timeline=k, r_mean=v[0], r_sd=v[1]) for k, v in
                   ((k, audience_r(e)) for k, e in timelines.items())])


def cont_r(x):
    p = convolve(x, irf)[:L]
    p = filtfilt(HP_B, HP_A, p)
    return corr(p, real_mean[:L])


tl = pd.concat([tl, pd.DataFrame([
    dict(timeline='continuous: audio onsets convolved', r_mean=cont_r(aud_on), r_sd=0),
    dict(timeline='continuous: visual change convolved', r_mean=cont_r(vis_ch), r_sd=0),
    dict(timeline='continuous: audio loudness convolved', r_mean=cont_r(logrms - logrms.mean()), r_sd=0),
])])
tl.to_csv(OUT / 'timeline_comparison.csv', index=False)
S['timelines'] = tl.round(3).to_dict('records')
S['lowlevel_top15_onsets_s'] = top15.round(1).tolist()
S['snapped_changes'] = [dict(ai=o, snapped=s) for (o, _), (s, _) in zip(AI, snapped) if abs(o - s) > 0]

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
ax[0].plot(t, z(real_mean[:L]), color='dimgrey', lw=1.2, label='real audience (mean, z)')
ax[0].legend(fontsize=8, loc='upper left')
ax[1].plot(t, z(aud_on), color='teal', lw=.7, label='audio onsets (z)')
ax[1].plot(t, z(vis_ch), color='purple', lw=.7, alpha=.7, label='visual change (z)')
ax[1].plot(pk_t, trans[pk], 'k.', ms=4, label='strong transients (z > 3)')
ax[1].legend(fontsize=8, loc='upper left')
ax[2].bar(ev.onset_s, ev.real_best_delay_s, width=2.5, color='crimson')
ax[2].axhline(4, color='k', ls=':', lw=.8)
ax[2].set_ylabel('best delay of real\nresponse (s)')
for o, a in AI:
    for a_ in ax:
        a_.axvline(o, color='k', ls='--', lw=.3 + .4 * a, alpha=.35)
ax[2].set_xlabel('time (s)')
fig.tight_layout(); fig.savefig(OUT / 'fig_event_timing.png', dpi=150)


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else round(float(o), 4)
    if isinstance(o, np.integer):
        return int(o)
    return o


json.dump(clean(S), open(OUT / 'summary.json', 'w'), indent=2)
print(json.dumps(clean(S), indent=2))
print(ev.round(2).to_string())
