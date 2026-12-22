"""Reliability and validity of repeated / comparative annotations of the film.

Reads every <model>_<prompt>_run<NN>.json in data/02_ai_annotations (format: see the
README in that folder) and computes
  per run:   n events; F1 agreement with the published annotation (match within +/- 2 s);
             Spearman correlation of intensities of matched events; correspondence of a
             synthetic audience driven by the run with the real audience (mean r over 100
             audiences, matched preprocessing); reverse-correlation hits (real peaks with an
             event within +/- 2 s, peak criteria as in 07_peak_correspondence.py)
             recall/precision vs. the published annotation; correspondence with equal weights;
             event-count-matched random baselines (random onsets, same n, permuted intensities)
             for the correspondence (N_NULL timelines) and for the peak hits (10,000 timelines);
             timing precision: mean transient strength (film_features) within +/- 1 s of the onsets
             vs. random onsets
  cross-model: pairwise F1 between all runs (agreement.csv)
  per model x prompt: mean pairwise F1 between runs (test-retest); consensus timeline
             (events present in >= half of the runs) and its correspondence with the real audience
Writes results/08_annotation_reliability/ (runs.csv, groups.csv, summary.json).
"""
import json, re, sys
import numpy as np
import pandas as pd
from itertools import combinations
from pathlib import Path
from scipy.signal import butter, filtfilt, find_peaks
from scipy.stats import spearmanr

import gsr_model as gm
import film_features as ff

ROOT = Path(__file__).resolve().parents[1]
ANNOT_DIR = ROOT / 'data' / '02_ai_annotations'
OUT = ROOT / 'results' / '08_annotation_reliability'
OUT.mkdir(parents=True, exist_ok=True)
TOL = 2.0
N_AUD = int(sys.argv[1]) if len(sys.argv) > 1 else 100
N_NULL = int(sys.argv[2]) if len(sys.argv) > 2 else 200
rng = np.random.default_rng(2031)
np.random.seed(2031)
FS, DUR = gm.FS, gm.DURATION
HP_B, HP_A = butter(2, 0.05 / (FS / 2), 'high')
real = gm.load_real()
n = min(real.shape[1], DUR * FS)
real = real[:, :n]
real_mean = real.mean(0)

# reverse-correlation peaks (same criteria as 07_peak_correspondence.py)
zm = (real_mean - real_mean.mean()) / real_mean.std()
sm = pd.Series(zm).rolling(FS, center=True).mean().fillna(pd.Series(zm)).values
pk, _ = find_peaks(sm, height=1.8, prominence=2.5, distance=10 * FS)
trig = pk / FS - 4.5


TR = ff.transients(FS, n)


def strength(onsets):
    return float(np.mean([TR[int(max(0, (o - 1) * FS)):int(min(len(TR), (o + 1) * FS))].max() for o in onsets]))


def one_audience_r(events):
    _, mat = gm.generate_synthetic_audience(96, DUR, FS, events)
    mat = filtfilt(HP_B, HP_A, mat[:, :n], axis=1)
    mat = (mat - mat.mean(1, keepdims=True)) / mat.std(1, keepdims=True)
    return np.corrcoef(mat.mean(0), real_mean)[0, 1]


def load(f):
    j = json.load(open(f))
    ev = sorted((float(e['timestamp_sec']), float(e.get('intensity', 1.0))) for e in j['events'])
    m = re.match(r'(.+)_(P\d+|H\d+)_run(\d+)\.json$', f.name)
    return dict(file=f.name, model=j.get('model', m.group(1) if m else '?'),
                prompt=j.get('prompt_id', m.group(2) if m else '?'),
                audio=j.get('audio_included'), events=ev)


def match(a, b, tol=TOL):
    """Greedy one-to-one matching of onsets; returns list of (i, j)."""
    pairs, used = [], set()
    for i, (oa, _) in enumerate(a):
        cands = [(abs(oa - ob), j) for j, (ob, _) in enumerate(b) if j not in used and abs(oa - ob) <= tol]
        if cands:
            _, j = min(cands); used.add(j); pairs.append((i, j))
    return pairs


def f1(a, b):
    if not a or not b:
        return np.nan
    k = len(match(a, b))
    return 2 * k / (len(a) + len(b))


def audience_r(events):
    rs = []
    for _ in range(N_AUD):
        _, mat = gm.generate_synthetic_audience(96, DUR, FS, events)
        mat = filtfilt(HP_B, HP_A, mat[:, :n], axis=1)
        mat = (mat - mat.mean(1, keepdims=True)) / mat.std(1, keepdims=True)
        rs.append(np.corrcoef(mat.mean(0), real_mean)[0, 1])
    return float(np.mean(rs))


def hits(events):
    on = np.array([o for o, _ in events])
    return int(sum(np.min(np.abs(on - x)) <= TOL for x in trig)) if len(on) else 0


runs = [load(f) for f in sorted(ANNOT_DIR.glob('*_run*.json'))]
if not runs:
    sys.exit(f'no annotation files in {ANNOT_DIR}')
ref = next((r for r in runs if r['file'] == 'gemini-3.1-pro_P1_run00.json'), runs[0])

rows = []
for r in runs:
    ev = r['events']
    k = len(ev)
    pairs = match(ev, ref['events'])
    rho = spearmanr([ev[i][1] for i, _ in pairs], [ref['events'][j][1] for _, j in pairs]).statistic \
        if len(pairs) >= 4 else np.nan
    amps = [a for _, a in ev]
    on_lo = min(5.0, min(o for o, _ in ev)); on_hi = max(300.0, max(o for o, _ in ev))
    r_obs = audience_r(ev)
    null_r = np.array([one_audience_r(list(zip(np.sort(rng.uniform(on_lo, on_hi, k)), rng.permutation(amps))))
                       for _ in range(N_NULL)])
    h = hits(ev)
    null_h = np.array([hits([(o, 1.0) for o in rng.uniform(on_lo, on_hi, k)]) for _ in range(10000)])
    st = strength([o for o, _ in ev])
    null_st = np.array([strength(rng.uniform(on_lo, on_hi, k)) for _ in range(2000)])
    rows.append(dict(file=r['file'], model=r['model'], prompt=r['prompt'], n_events=k,
                     recall_of_published=len(pairs) / len(ref['events']), precision_vs_published=len(pairs) / k,
                     f1_vs_published=f1(ev, ref['events']), intensity_rho_vs_published=rho,
                     r_with_real=r_obs, r_equal_weights=audience_r([(o, 1.0) for o, _ in ev]),
                     r_random_same_n_mean=null_r.mean(), r_random_95th=np.percentile(null_r, 95),
                     p_r_vs_random=float(np.mean(null_r >= r_obs)),
                     peak_hits=f'{h}/{len(trig)}', peak_hits_random_mean=null_h.mean(),
                     p_hits_vs_random=float(np.mean(null_h >= h)),
                     transient_z_at_onsets=st, transient_z_random=null_st.mean(),
                     p_timing_vs_random=float(np.mean(null_st >= st))))
runs_df = pd.DataFrame(rows)
runs_df.to_csv(OUT / 'runs.csv', index=False)
names = [r['model'] + '_' + r['prompt'] + '_' + re.search(r'run(\d+)', r['file']).group(1) for r in runs]
agree = pd.DataFrame([[f1(a['events'], b['events']) for b in runs] for a in runs], index=names, columns=names)
agree.to_csv(OUT / 'agreement.csv')

grows = []
for (mdl, pr), g in runs_df.groupby(['model', 'prompt']):
    rr = [r for r in runs if r['model'] == mdl and r['prompt'] == pr]
    pair_f1 = [f1(a['events'], b['events']) for a, b in combinations(rr, 2)]
    # consensus: cluster all onsets within TOL, keep clusters supported by >= half of the runs
    allon = sorted((o, k, it) for k, r in enumerate(rr) for o, it in r['events'])
    clusters, cur = [], []
    for o in allon:
        if cur and o[0] - cur[-1][0] > TOL:
            clusters.append(cur); cur = []
        cur.append(o)
    if cur:
        clusters.append(cur)
    cons = [(float(np.median([c[0] for c in cl])), float(np.median([c[2] for c in cl])))
            for cl in clusters if len({c[1] for c in cl}) >= max(1, len(rr) / 2)]
    grows.append(dict(model=mdl, prompt=pr, n_runs=len(rr), mean_events=g.n_events.mean(),
                      test_retest_f1=np.nanmean(pair_f1) if pair_f1 else np.nan,
                      mean_r_with_real=g.r_with_real.mean(), consensus_n_events=len(cons),
                      consensus_r_with_real=audience_r(cons) if cons else np.nan,
                      consensus_peak_hits=f'{hits(cons)}/{len(trig)}',
                      consensus_onsets=[round(c[0], 1) for c in cons]))
groups_df = pd.DataFrame(grows)
groups_df.to_csv(OUT / 'groups.csv', index=False)
json.dump(dict(n_files=len(runs), tolerance_s=TOL, n_synthetic_audiences_per_timeline=N_AUD,
               real_peaks_traced_back_s=np.round(trig, 1).tolist(),
               groups=groups_df.round(3).to_dict('records')), open(OUT / 'summary.json', 'w'), indent=2, default=str)
pd.set_option('display.width', 250)
print(runs_df.round(3).T.to_string()); print(); print(agree.round(2).to_string()); print(); print(groups_df.round(3).to_string())
