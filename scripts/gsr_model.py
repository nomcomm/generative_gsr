"""Forward model of phasic skin conductance for a synthetic audience.

Same model as in SCR_Generation_01.ipynb (functions copied unchanged, with
optional arguments added for the sensitivity analyses; defaults reproduce the
notebook exactly).
"""
import numpy as np
import pandas as pd
from scipy.signal import convolve
from pathlib import Path

DURATION = 319  # seconds
FS = 20         # Hz

# Reference annotation by Gemini 3.1 Pro (onset in s, intensity);
# identical to data/02_ai_annotations/gemini-3.1-pro_P1_run00.json
MOVIE_EVENTS = [
    (10, 1.0), (26, 1.0), (40, 1.0), (55, 1.0),
    (64, 1.0), (90, 2.0), (122, 1.0), (124, 2.0),
    (160, 1.0), (163, 2.0), (192, 2.0), (218, 3.0),
    (244, 1.0), (251, 2.0), (267, 3.0)
]

DATA = Path(__file__).resolve().parents[1] / 'data'
REAL_FILE = DATA / '00_real_data' / 'all_subjects_gsr_z.csv'


def load_real():
    """Real audience, subjects x time (z-scored per subject), N = 96."""
    df = pd.read_csv(REAL_FILE)
    return df[[c for c in df.columns if c != 'Time_sec']].values.T


def bateman_irf(t, tau_rise=0.7, tau_decay=3.0):
    peak = np.exp(-t / tau_decay) - np.exp(-t / tau_rise)
    peak[peak < 0] = 0
    return peak / np.max(peak)


def generate_agent_phasic(duration_sec, fs, events,
                          base_latency=2.5, spont_rate=0.05,
                          responsivity=1.0, jitter_std=0.5, dropout_rate=0.2,
                          tau_rise=0.7, tau_decay=3.0):
    n_samples = duration_sec * fs
    time = np.linspace(0, duration_sec, n_samples)
    neural_driver = np.zeros(n_samples)

    for event_time, amplitude in events:
        if np.random.rand() > dropout_rate:
            reaction_time = event_time + base_latency + np.random.normal(0, jitter_std)
            idx = int(reaction_time * fs)
            if 0 <= idx < n_samples:
                neural_driver[idx] += (amplitude * responsivity)

    if spont_rate > 0:
        num_spont = int(duration_sec * spont_rate)
        spont_indices = np.random.randint(0, n_samples, num_spont)
        spont_amps = np.random.exponential(0.8, num_spont) * responsivity
        np.add.at(neural_driver, spont_indices, spont_amps)

    impulse_window = np.linspace(0, 15, 15 * fs)
    irf = bateman_irf(impulse_window, tau_rise, tau_decay)
    phasic_gsr = convolve(neural_driver, irf, mode='full')[:n_samples]
    return time, neural_driver, phasic_gsr


def generate_synthetic_audience(n_agents, duration_sec, fs, events,
                                spont=True, tau_rise=0.7, tau_decay=3.0,
                                dropout_range=(0.0, 0.0), noise_sd=0.0):
    """dropout_range: per-agent probability of missing an event, drawn uniformly
    from this range (published model: (0, 0), i.e. no dropout).
    noise_sd: SD of continuous idiosyncratic sudomotor activity (Gaussian driver
    noise per sample, convolved with the same IRF; published model: 0)."""
    audience_phasic_z = []
    irf = bateman_irf(np.linspace(0, 15, 15 * fs), tau_rise, tau_decay)
    for _ in range(n_agents):
        agent_latency = np.random.normal(2.5, 1.5)
        agent_responsivity = max(0.1, np.random.normal(1.0, 0.8))
        agent_spont_rate = np.random.uniform(0.05, 0.3) if spont else 0.0
        agent_jitter = np.random.uniform(0.5, 2.0)
        agent_dropout = np.random.uniform(*dropout_range)

        _, _, phasic_raw = generate_agent_phasic(
            duration_sec, fs, events,
            base_latency=agent_latency, spont_rate=agent_spont_rate,
            responsivity=agent_responsivity, jitter_std=agent_jitter,
            dropout_rate=agent_dropout, tau_rise=tau_rise, tau_decay=tau_decay)
        if noise_sd > 0:
            n_s = duration_sec * fs
            phasic_raw = phasic_raw + convolve(np.random.normal(0, noise_sd, n_s), irf, mode='full')[:n_s]

        if np.std(phasic_raw) > 0:
            phasic_z = (phasic_raw - np.mean(phasic_raw)) / np.std(phasic_raw)
        else:
            phasic_z = phasic_raw
        audience_phasic_z.append(phasic_z)

    audience_matrix = np.array(audience_phasic_z)
    return np.mean(audience_matrix, axis=0), audience_matrix
