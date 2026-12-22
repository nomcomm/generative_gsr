"""Content vs. timing: do the AI runs pick the right moments but place them imprecisely?

For every valid annotation run (data/02_ai_annotations/*_run*.json) three timelines are compared,
all with the run's own events and intensities (only the onsets change):
  as_is      : onsets as returned by the model
  snapped    : each onset moved to the strongest audiovisual transient (film_features, z > 3)
               within +/- 3 s; unchanged if there is none   (uses the film only, never the GSR)
  verified   : each onset replaced by the onset of the nearest event of the published annotation
               (run00, whose timing was verified against the film) if one lies within +/- 6 s;
               unchanged otherwise
Outcome: mean correspondence with the real audience (N_AUD synthetic audiences, matched preprocessing)
and reverse-correlation peak hits (+/- 2 s). Also reports, per run, how far the onsets lie from the
published onsets (content match within 6 s) and from the nearest strong transient.
Writes results/09_timing_refinement/.
"""
import glob, json, sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import butter, filtfilt, find_peaks

import gsr_model as gm
import film_features as ff

ROOT = Path(__file__).resolve().parents[1]
ANNOT = ROOT / 'data' / '02_ai_annotations'
OUT = ROOT / 'results' / '09_timing_refinement'
OUT.mkdir(parents=True, exist_ok=True)
N_AUD = int(sys.argv[1]) if len(sys.argv) > 1 else 50
np.random.seed(2032)
FS, DUR = gm.FS, gm.DURATION
HP_B, HP_A = butter(2, 0.05 / (FS / 2), 'high')
real = gm.load_real()
n = min(real.shape[1], DUR * FS)
real_mean = real[:, :n].mean(0)
zm = (real_mean - real_mean.mean()) / real_mean.std()
sm = pd.Series(zm).rolling(FS, center=True).mean().fillna(pd.Series(zm)).values
pk, _ = find_peaks(sm, height=1.8, prominence=2.5, distance=10 * FS)
trig = pk / FS - 4.5
TR = ff.transients(FS, n)
strong, _ = find_peaks(TR, height=3, distance=FS)
strong_t = strong / FS
pub = [(e['timestamp_sec'], e['intensity']) for e in json.load(open(ANNOT / 'gemini-3.1-pro_P1_run00.json'))['events']]
pub_t = np.array([o for o, _ in pub], float)


def r_aud(events):
    rs = []
    for _ in range(N_AUD):
        _, mat = gm.generate_synthetic_audience(96, DUR, FS, events)
        mat = filtfilt(HP_B, HP_A, mat[:, :n], axis=1)
        mat = (mat - mat.mean(1, keepdims=True)) / mat.std(1, keepdims=True)
        rs.append(np.corrcoef(mat.mean(0), real_mean)[0, 1])
    return float(np.mean(rs))


def hits(events):
    on = np.array([o for o, _ in events])
    return int(sum(np.min(np.abs(on - x)) <= 2 for x in trig))


def snap_transient(o):
    c = strong_t[np.abs(strong_t - o) <= 3]
    if not len(c):
        return o
    return float(c[np.argmax(TR[(c * FS).astype(int)])])


def snap_verified(o):
    d = np.abs(pub_t - o)
    return float(pub_t[d.argmin()]) if d.min() <= 6 else o


rows = []
for f in sorted(ANNOT.glob('*_run*.json')):
    if f.name == 'gemini-3.1-pro_P1_run00.json':
        continue
    ev = [(float(e['timestamp_sec']), float(e['intensity'])) for e in json.load(open(f))['events']]
    on = np.array([o for o, _ in ev])
    d_pub = np.array([np.min(np.abs(pub_t - o)) for o in on])
    d_tr = np.array([np.min(np.abs(strong_t - o)) for o in on])
    snapped = [(snap_transient(o), a) for o, a in ev]
    verified = [(snap_verified(o), a) for o, a in ev]
    rows.append(dict(run=f.stem, n_events=len(ev),
                     content_match_6s=float(np.mean(d_pub <= 6)), exact_within_1s=float(np.mean(d_pub <= 1)),
                     median_offset_to_published_s=float(np.median(d_pub[d_pub <= 6])) if (d_pub <= 6).any() else np.nan,
                     median_offset_to_transient_s=float(np.median(d_tr)),
                     r_as_is=r_aud(ev), r_snapped=r_aud(snapped), r_verified=r_aud(verified),
                     hits_as_is=hits(ev), hits_snapped=hits(snapped), hits_verified=hits(verified)))
    print(rows[-1], flush=True)
df = pd.DataFrame(rows)
df.to_csv(OUT / 'runs.csv', index=False)
df['model'] = df.run.str.extract(r'^(.+?)_P')
summ = df.groupby('model')[['n_events', 'content_match_6s', 'exact_within_1s', 'median_offset_to_published_s',
                             'r_as_is', 'r_snapped', 'r_verified', 'hits_as_is', 'hits_snapped', 'hits_verified']].mean()
summ.to_csv(OUT / 'summary_by_model.csv')
S = dict(published_r=r_aud(pub), published_hits=hits(pub), n_audiences=N_AUD,
         by_model=summ.round(3).reset_index().to_dict('records'))
pd.set_option('display.width', 250)
print(df.round(3).to_string(index=False)); print(); print(summ.round(3).to_string())

# ---------------------------------------------------------------- coverage
# Two brief orienting moments of the published annotation, the opening of the film (10 s) and
# the cut to the dark cloud (55 s), to which the real audience responded: which runs contain
# them (an event within +/- 2 s), and how does the correspondence change when they are added
# (with their published intensity) to the runs that lack them? Computed after everything above,
# so the values above do not depend on this block.
ADD = [e for e in pub if e[0] in (10, 55)]
cov = []
for f in sorted(ANNOT.glob('*_run*.json')):
    if f.name == 'gemini-3.1-pro_P1_run00.json':
        continue
    ev = [(float(e['timestamp_sec']), float(e['intensity'])) for e in json.load(open(f))['events']]
    on = np.array([o for o, _ in ev])
    has = [bool(np.min(np.abs(on - a)) <= 2) for a, _ in ADD]
    missing = [e for e, h in zip(ADD, has) if not h]
    cov.append(dict(run=f.stem, has_opening_10s=has[0], has_dark_cloud_55s=has[1],
                    r_as_is=r_aud(ev), r_with_added=r_aud(sorted(ev + missing)) if missing else np.nan))
    print(cov[-1], flush=True)
cv = pd.DataFrame(cov)
cv.to_csv(OUT / 'coverage.csv', index=False)
cv['model'] = cv.run.str.extract(r'^(.+?)_P')
S['coverage'] = [dict(model=m, n_runs=int(len(g)), n_runs_with_opening=int(g.has_opening_10s.sum()),
                      n_runs_with_dark_cloud=int(g.has_dark_cloud_55s.sum()),
                      r_as_is=round(float(g.r_as_is.mean()), 3),
                      r_with_added=None if g.r_with_added.isna().all() else round(float(g.r_with_added.mean()), 3))
                 for m, g in cv.groupby('model')]
json.dump(S, open(OUT / 'summary.json', 'w'), indent=2)
print(json.dumps(S['coverage'], indent=1))
