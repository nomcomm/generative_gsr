"""Figures for the comparison of synthetic and real audience GSR (matched preprocessing).

Reads the outputs of 03_validation_correspondence.py (mode "matched") and recomputes the
split-half ISC with the seeds and call order of 04_isc_variability.py, so that all values
shown in the figures are the ones written to the results/*/summary.json files.

  fig_example_audience     real carpet plot, synthetic carpet plot, group means with 95% CI
  fig_distribution         r(synthetic mean, real mean): 1,000 synthetic audiences from the
                           AI-annotated timeline vs. 1,000 random event timelines
  fig_cotimed_windows      group means and co-timed (zero-lag) correlation in 30-s windows
  fig_splithalf_isc        split-half time courses and distribution of split-half ISC
  fig_reverse_correlation  largest real-audience peaks traced back to the film vs. AI events

Colour: real audience = grey, synthetic audience = blue, in every figure.
Writes results/10_figures/ (PNG, 300 dpi, and PDF).
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
from scipy.signal import butter, filtfilt, find_peaks

import gsr_model as gm

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
OUT = RES / '10_figures'
OUT.mkdir(parents=True, exist_ok=True)
FS, DUR = gm.FS, gm.DURATION
REAL_C, SYN_C, INK, MUTED = '#555555', '#1F77D0', '#111111', '#8A8A8A'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                     'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'axes.edgecolor': '#444444',
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})

real = gm.load_real()
n = min(real.shape[1], DUR * FS)
real = real[:, :n]
real_mean = real.mean(0)
t = np.arange(n) / FS
A = np.load(RES / '03_validation' / 'matched' / 'arrays.npz')
S03 = json.load(open(RES / '03_validation' / 'matched' / 'summary.json'))
syn = A['synth_mat'].astype(float)
syn_mean = A['synth_mean']
EVENTS = gm.MOVIE_EVENTS


def corr(a, b):
    return np.corrcoef(a, b)[0, 1]


def fmt(r):
    return f'{r:.2f}'.replace('0.', '.', 1)


def save(fig, name):
    fig.savefig(OUT / f'{name}.png')
    fig.savefig(OUT / f'{name}.pdf')
    plt.close(fig)


def event_lines(ax, alpha=0.35):
    for o, amp in EVENTS:
        ax.axvline(o, color=INK, ls=(0, (4, 3)), lw=0.35 + 0.3 * amp, alpha=alpha, zorder=0)


def event_ticks(ax):
    """Small markers above a panel at the annotated event onsets."""
    for o, amp in EVENTS:
        ax.plot(o, 1.02, marker='v', ms=2.5 + amp, color=INK, transform=ax.get_xaxis_transform(), clip_on=False, lw=0)


def panel_label(ax, s):
    ax.text(-0.055, 1.04, s, transform=ax.transAxes, fontsize=12, fontweight='bold', va='bottom', ha='left')


# ------------------------------------------------------------------ example audience
r_ex, p_ex = S03['reference']['r_example'], S03['reference']['p_circular_shift']
assert abs(corr(syn_mean, real_mean) - r_ex) < 1e-3   # summary values are rounded
VMIN, VMAX = -1.5, 2.5   # colour range of the carpet plots, as in the original figure
fig, ax = plt.subplots(3, 1, figsize=(7.5, 7.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 1.35], hspace=0.28))
for a_, mat, ttl in ((ax[0], real, f'Real audience, individual viewers (N = {real.shape[0]})'),
                     (ax[1], syn, f'Synthetic audience, individual agents (N = {syn.shape[0]})')):
    im = a_.imshow(mat, aspect='auto', cmap='RdBu_r', vmin=VMIN, vmax=VMAX, extent=[0, n / FS, mat.shape[0], 0],
                   interpolation='none', rasterized=True)
    a_.set_title(ttl, pad=9)
    a_.set_ylabel('Viewer' if mat is real else 'Agent')
    a_.set_yticks([1, 24, 48, 72, 96])
    event_ticks(a_)
cb = fig.colorbar(im, ax=ax[:2], fraction=0.018, pad=0.015)
cb.set_label('GSR (z)'); cb.outline.set_linewidth(0.4)
ci = lambda m: 1.96 * m.std(0, ddof=1) / np.sqrt(m.shape[0])
a_ = ax[2]
event_lines(a_)
a_.fill_between(t, real_mean - ci(real), real_mean + ci(real), color=REAL_C, alpha=0.22, lw=0)
a_.fill_between(t, syn_mean - ci(syn), syn_mean + ci(syn), color=SYN_C, alpha=0.22, lw=0)
a_.plot(t, real_mean, color=REAL_C, lw=1.3, label='Real audience (mean)')
a_.plot(t, syn_mean, color=SYN_C, lw=1.3,
        label=f'Synthetic audience (mean); r = {fmt(r_ex)}, p {"< .001" if p_ex < .001 else "= " + fmt(p_ex)}')
a_.set_title('Group averages with 95% confidence intervals', pad=9)
a_.set_xlabel('Time (s)'); a_.set_ylabel('GSR (z)'); a_.set_xlim(0, n / FS)
a_.legend(loc='upper left', fontsize=8, ncol=2, handlelength=1.6, columnspacing=1.4, borderaxespad=0.2, frameon=True, facecolor='white', edgecolor='none', framealpha=0.9)
a_.set_ylim(a_.get_ylim()[0], a_.get_ylim()[1] * 1.18)
# align the bottom panel with the carpet plots (the colour bar narrows them)
pos0, pos2 = ax[0].get_position(), ax[2].get_position()
ax[2].set_position([pos0.x0, pos2.y0, pos0.width, pos2.height])
for a_, s in zip(ax, 'ABC'):
    panel_label(a_, s)
save(fig, 'fig_example_audience')

# ------------------------------------------------------------------ distribution over 1,000 audiences
ref_r, rand_r = A['ref_r'], A['rand_r']
fig, a_ = plt.subplots(figsize=(5.2, 3.3))
bins = np.linspace(-0.45, 0.45, 61)
a_.hist(rand_r, bins=bins, color='#C9C9C9', edgecolor='white', lw=0.4, label='Random event timelines (1,000)')
a_.hist(ref_r, bins=bins, color=SYN_C, edgecolor='white', lw=0.4, label='AI-annotated timeline (1,000 synthetic audiences)')
a_.axvline(ref_r.mean(), color=INK, lw=0.9)
a_.axvline(np.percentile(rand_r, 95), color=MUTED, lw=0.9, ls=(0, (4, 3)))
ymax = a_.get_ylim()[1]
a_.set_ylim(0, ymax * 1.28)
a_.text(ref_r.mean() + 0.012, ymax * 1.04, f'mean r = {fmt(ref_r.mean())}', ha='left', va='bottom', fontsize=8, color=INK)
a_.text(np.percentile(rand_r, 95) - 0.012, ymax * 1.04, '95th percentile,\nrandom timelines', ha='right', va='bottom',
        fontsize=8, color='#555555')
a_.set_xlabel('Correlation between synthetic and real audience GSR (r)'); a_.set_ylabel('Number of simulations')
a_.legend(loc='upper left', fontsize=8, handlelength=1.2, bbox_to_anchor=(0, 1.2), borderaxespad=0)
save(fig, 'fig_distribution')

# ------------------------------------------------------------------ co-timed windows
W = pd.read_csv(RES / '03_validation' / 'matched' / 'windowed_cotimed_corr.csv')
fig, ax = plt.subplots(2, 1, figsize=(7.5, 4.8), sharex=True, gridspec_kw=dict(height_ratios=[1.25, 1], hspace=0.34))
for a_ in ax:
    event_lines(a_, 0.28)
ax[0].plot(t, real_mean / real_mean.std(), color=REAL_C, lw=1.2, label='Real audience (mean)')
ax[0].plot(t, syn_mean / syn_mean.std(), color=SYN_C, lw=1.2, label='Synthetic audience (mean)')
ax[0].set_ylabel('GSR (z)'); ax[0].legend(loc='upper left', fontsize=8, ncol=2, handlelength=1.6, borderaxespad=0.2, frameon=True, facecolor='white', edgecolor='none', framealpha=0.9)
ax[0].set_ylim(ax[0].get_ylim()[0], ax[0].get_ylim()[1] * 1.15)
sig = W.significant.values
ax[1].bar(W.window_center_s[~sig], W.r[~sig], width=4, color='#C9C9C9', label='Not significant')
ax[1].bar(W.window_center_s[sig], W.r[sig], width=4, color=SYN_C, label='Above 95% of shifted surrogates')
ax[1].plot(W.window_center_s, W.null95, color=INK, lw=0.8, ls=(0, (4, 3)), label='95th percentile, shifted surrogates')
ax[1].axhline(0, color='#444444', lw=0.6)
ax[1].set_ylabel('r (30-s window, zero lag)'); ax[1].set_xlabel('Time (s)'); ax[1].set_xlim(0, n / FS)
ax[1].legend(loc='lower left', bbox_to_anchor=(0.04, 1.0), fontsize=7.5, ncol=3, handlelength=1.3, columnspacing=1.2, borderaxespad=0)
for a_, s in zip(ax, 'AB'):
    panel_label(a_, s)
save(fig, 'fig_cotimed_windows')

# ------------------------------------------------------------------ split-half ISC (as in 04_isc_variability.py)
np.random.seed(2027)
rng = np.random.default_rng(2027)
HP_B, HP_A = butter(2, 0.05 / (FS / 2), 'high')
zrows = lambda m: (m - m.mean(1, keepdims=True)) / m.std(1, keepdims=True)


def audience():
    _, mat = gm.generate_synthetic_audience(96, DUR, FS, EVENTS)
    mat = filtfilt(HP_B, HP_A, mat[:, :n], axis=1)
    return zrows(mat)


def splits(mat, k):
    z = zrows(mat); N = z.shape[0]; out = []
    for _ in range(k):
        p = rng.permutation(N)
        out.append(corr(z[p[:N // 2]].mean(0), z[p[N // 2:]].mean(0)))
    return np.array(out)


sh_real = splits(real, 1000)
pub = [audience() for _ in range(20)]
sh_syn = np.concatenate([splits(m, 200) for m in pub])
S04 = json.load(open(RES / '04_isc_variability' / 'summary.json'))
assert abs(sh_real.mean() - S04['real']['split_half']) < 1e-3, sh_real.mean()
assert abs(sh_syn.mean() - S04['synthetic_published']['split_half']) < 1e-3, sh_syn.mean()

fig = plt.figure(figsize=(7.5, 6.6))
gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.25], hspace=0.62)
a0 = fig.add_subplot(gs[0]); a1 = fig.add_subplot(gs[1], sharex=a0); a2 = fig.add_subplot(gs[2])
for a_, mat, c, name in ((a0, real, REAL_C, 'Real audience'), (a1, pub[0], SYN_C, 'Synthetic audience')):
    h1, h2 = mat[:48].mean(0), mat[48:].mean(0)
    a_.plot(t, h1, color=c, lw=1.1, label='Viewers 1–48' if mat is real else 'Agents 1–48')
    a_.plot(t, h2, color=c, lw=1.1, alpha=0.5, label='Viewers 49–96' if mat is real else 'Agents 49–96')
    a_.set_title(f'{name}: averages of the two halves (r = {fmt(corr(h1, h2))} for this split)', pad=6)
    a_.set_ylabel('GSR (z)'); a_.set_ylim(-1.6, 2.3); a_.set_xlim(0, n / FS)
    a_.legend(loc='upper right', fontsize=7.5, ncol=2, handlelength=1.4, borderaxespad=0.1)
plt.setp(a0.get_xticklabels(), visible=False)
a1.set_xlabel('Time (s)')
bins = np.linspace(0.4, 1.0, 61)
a2.hist(sh_real, bins=bins, weights=np.full(len(sh_real), 100 / len(sh_real)), color=REAL_C, alpha=0.75, edgecolor='white', lw=0.4)
a2.hist(sh_syn, bins=bins, weights=np.full(len(sh_syn), 100 / len(sh_syn)), color=SYN_C, alpha=0.85, edgecolor='white', lw=0.4)
ym = a2.get_ylim()[1]
a2.set_ylim(0, ym * 1.3)
for vals, c, name in ((sh_real, REAL_C, 'Real audience'), (sh_syn, SYN_C, 'Synthetic audience')):
    a2.axvline(vals.mean(), color=INK, lw=0.9)
    a2.text(vals.mean() - 0.008, ym * 1.06, f'{name}\nmean r = {fmt(vals.mean())}', ha='right', va='bottom', fontsize=8, color=INK)
a2.set_title('Split-half ISC across random splits', pad=6)
a2.set_xlabel('Split-half correlation (r)'); a2.set_ylabel('Splits (%)'); a2.set_xlim(0.4, 1.0)
for a_, s in zip((a0, a1, a2), 'ABC'):
    panel_label(a_, s)
save(fig, 'fig_splithalf_isc')

# ------------------------------------------------------------------ reverse correlation (as in 07_peak_correspondence.py)
z = (real_mean - real_mean.mean()) / real_mean.std()
smooth = pd.Series(z).rolling(FS, center=True).mean().fillna(pd.Series(z)).values
pk, _ = find_peaks(smooth, height=1.8, prominence=2.5, distance=10 * FS)
peak_t, trig_t = pk / FS, pk / FS - 4.5
ai = np.array([o for o, _ in EVENTS], float)
hit = np.array([np.min(np.abs(ai - x)) <= 2 for x in trig_t])
S07 = json.load(open(RES / '07_peak_correspondence' / 'summary.json'))
assert f'{hit.sum()}/{len(hit)}' == S07['window_pm2s']['peaks_with_ai_event']
fig, a_ = plt.subplots(figsize=(7.5, 3.3))
event_lines(a_, 0.4)
a_.plot(t, smooth, color=REAL_C, lw=1.2)
top = smooth.max() + 0.55
for x, px, h in zip(trig_t, peak_t, hit):
    a_.annotate('', xy=(x, top), xytext=(px, smooth[int(px * FS)] + 0.12),
                arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.6, shrinkA=0, shrinkB=2))
    a_.plot(px, smooth[int(px * FS)], 'o', ms=4.5, mfc='white', mec=INK, mew=0.9, zorder=4)
    a_.plot(x, top, marker='v', ms=7, mfc=SYN_C if h else 'white', mec=SYN_C if h else INK, mew=0.9, zorder=4, lw=0)
a_.set_ylim(smooth.min() - 0.3, top + 0.6); a_.set_xlim(0, n / FS)
a_.set_xlabel('Time (s)'); a_.set_ylabel('Real audience GSR (z, 1-s average)')
handles = [Line2D([], [], color=REAL_C, lw=1.2, label='Real audience (mean)'),
           Line2D([], [], color=INK, ls=(0, (4, 3)), lw=0.8, alpha=0.6, label='AI-annotated event'),
           Line2D([], [], marker='o', ms=4.5, mfc='white', mec=INK, lw=0, label='Peak'),
           Line2D([], [], marker='v', ms=7, mfc=SYN_C, mec=SYN_C, lw=0, label=f'Traced back 4.5 s: AI event within 2 s ({hit.sum()} of {len(hit)})'),
           Line2D([], [], marker='v', ms=7, mfc='white', mec=INK, lw=0, label='Traced back: no AI event within 2 s')]
a_.legend(handles=handles, loc='lower left', bbox_to_anchor=(0, 1.01), ncol=2, fontsize=7.5, handlelength=1.5, columnspacing=2.0, borderaxespad=0)
save(fig, 'fig_reverse_correlation')

json.dump(dict(example_r=r_ex, mean_r_1000=float(ref_r.mean()), random_95th=float(np.percentile(rand_r, 95)),
               splithalf_real=float(sh_real.mean()), splithalf_synth=float(sh_syn.mean()),
               splithalf_example_real=float(corr(real[:48].mean(0), real[48:].mean(0))),
               splithalf_example_synth=float(corr(pub[0][:48].mean(0), pub[0][48:].mean(0))),
               peaks_hit=f'{hit.sum()}/{len(hit)}', windows_significant=f'{int(sig.sum())}/{len(sig)}'),
          open(OUT / 'figure_values.json', 'w'), indent=2)
print(open(OUT / 'figure_values.json').read())
