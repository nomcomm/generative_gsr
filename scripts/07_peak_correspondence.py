"""Reverse correlation: do the real audience's GSR peaks coincide with the AI-annotated events?

Peak detection follows the reverse-correlation analysis of the same dataset
(group-average GSR, z-scored, 1-s moving average; scipy find_peaks with height 1.8,
prominence 2.5, minimum distance 10 s); each peak is traced back by 4.5 s
(typical delay from stimulus to SCR peak).
Correspondence is tested in both directions against 10,000 random timelines
(15 onsets drawn uniformly between 5 and 300 s):
  backward: share of peaks whose traced-back time lies within +/- W s of an AI event
  forward:  share of AI events followed by a peak whose traced-back time lies within +/- W s
Writes results/07_peak_correspondence/.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import find_peaks

import gsr_model as gm

rng = np.random.default_rng(2030)
OUT = Path(__file__).resolve().parents[1] / 'results' / '07_peak_correspondence'
OUT.mkdir(parents=True, exist_ok=True)
FS = gm.FS
real = gm.load_real()
m = real.mean(0)
z = (m - m.mean()) / m.std()
smooth = pd.Series(z).rolling(FS, center=True).mean().fillna(pd.Series(z)).values
pk, props = find_peaks(smooth, height=1.8, prominence=2.5, distance=10 * FS)
peak_t = pk / FS
trig_t = peak_t - 4.5
ai = np.array([o for o, _ in gm.MOVIE_EVENTS], float)


def back(onsets, W):
    return np.mean([np.min(np.abs(onsets - x)) <= W for x in trig_t])


def fwd(onsets, W):
    return np.mean([np.min(np.abs(trig_t - o)) <= W for o in onsets])


S = dict(n_peaks=len(pk), peak_times_s=peak_t.round(1).tolist(), traced_back_s=trig_t.round(1).tolist(),
         nearest_ai_event=[float(ai[np.argmin(np.abs(ai - x))]) for x in trig_t],
         distance_to_nearest_ai_event_s=[round(float(np.min(np.abs(ai - x))), 1) for x in trig_t])
rand = [np.sort(rng.uniform(5, 300, len(ai))) for _ in range(10000)]
for W in (2, 3, 5):
    b, f = back(ai, W), fwd(ai, W)
    rb = np.array([back(r, W) for r in rand]); rf = np.array([fwd(r, W) for r in rand])
    S[f'window_pm{W}s'] = dict(peaks_with_ai_event=f'{int(round(b * len(pk)))}/{len(pk)}', backward_share=round(b, 3),
                               backward_random_mean=round(rb.mean(), 3), backward_p=float(np.mean(rb >= b)),
                               ai_events_with_peak=f'{int(round(f * len(ai)))}/{len(ai)}', forward_share=round(f, 3),
                               forward_random_mean=round(rf.mean(), 3), forward_p=float(np.mean(rf >= f)))
json.dump(S, open(OUT / 'summary.json', 'w'), indent=2)
print(json.dumps(S, indent=2))
