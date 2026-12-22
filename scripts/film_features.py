"""Low-level audiovisual features of the film at 20 Hz.

audio loudness (log-RMS, 150-ms smoothing), audio loudness onsets (rise in log-RMS, 250-ms
smoothing), mean luminance, and visual change (mean absolute frame difference of the 64x36
grayscale image). `transients` = max of the z-scored loudness onsets and visual change.

The film itself is not part of the repository. The features are therefore cached in
data/00_real_data/film_features_20hz.npz and read from there; if the cache is missing, they
are computed from data/00_real_data/99_movie_stimulus/Partly_Cloudy_Original.mov (needs ffmpeg).
"""
import subprocess
import numpy as np
from pathlib import Path
from scipy.ndimage import uniform_filter1d

DATA = Path(__file__).resolve().parents[1] / 'data' / '00_real_data'
MOVIE = DATA / '99_movie_stimulus' / 'Partly_Cloudy_Original.mov'
CACHE = DATA / 'film_features_20hz.npz'
FS = 20


def z(x):
    return (x - x.mean()) / x.std()


def _from_film():
    sr = 8000
    pcm = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(MOVIE), '-ac', '1', '-ar', str(sr), '-f', 's16le', '-'],
                         capture_output=True, check=True).stdout
    audio = np.frombuffer(pcm, np.int16).astype(float)
    hop = sr // FS
    rms = np.sqrt(np.array([np.mean(audio[i * hop:(i + 1) * hop] ** 2) for i in range(len(audio) // hop)]) + 1)
    logrms = uniform_filter1d(20 * np.log10(rms), 3)
    aud_on = uniform_filter1d(np.clip(np.diff(logrms, prepend=logrms[0]), 0, None), 5)
    W, H = 64, 36
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(MOVIE), '-vf', f'fps={FS},scale={W}:{H},format=gray',
                          '-f', 'rawvideo', '-'], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(float)
    lum = frames.mean((1, 2))
    vis = np.r_[0, np.abs(np.diff(frames, axis=0)).mean((1, 2))]
    return dict(logrms=logrms, aud_on=aud_on, lum=lum, vis=vis)


def features():
    """dict with logrms, aud_on, lum, vis (each at 20 Hz, full length of the film)."""
    if CACHE.exists():
        f = np.load(CACHE)
        return {k: f[k] for k in f.files}
    f = _from_film()
    np.savez_compressed(CACHE, **f)
    return f


def transients(fs=20, n=None):
    assert fs == FS
    f = features()
    L = min(len(f['aud_on']), len(f['vis']), n or 10 ** 9)
    return np.maximum(z(f['aud_on'][:L]), z(f['vis'][:L]))
