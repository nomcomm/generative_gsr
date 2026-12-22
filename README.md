# generative_gsr

A forward model that turns AI-annotated film events into the skin conductance (GSR) of a synthetic audience, and its comparison with the GSR of 96 real viewers of the short film *Partly Cloudy*.

## Data

| Path | Content |
|---|---|
| `data/00_real_data/all_subjects_gsr_z.csv` | real audience: 96 viewers, 20 Hz, 319 s, high-pass filtered at 0.05 Hz and z-scored per viewer |
| `data/00_real_data/film_features_20hz.npz` | low-level audiovisual features of the film (audio loudness, loudness onsets, luminance, frame-to-frame change) at 20 Hz |
| `data/01_synthetic_data/` | one synthetic audience as produced by the generation notebook |
| `data/02_ai_annotations/` | AI annotations of the film: the reference annotation, repeated runs, and runs of a second model (see the README there) |

The film itself is not part of the repository. It is only needed to recompute `film_features_20hz.npz` (place it at `data/00_real_data/99_movie_stimulus/Partly_Cloudy_Original.mov`, delete the `.npz` file, and run any script that uses `film_features.py`; requires `ffmpeg`).

## Code

Notebooks (original simulation):

| File | Content |
|---|---|
| `scripts/SCR_Generation_01.ipynb` | forward model; one synthetic audience and its comparison with the real audience |
| `scripts/SCR_Generation_03-Permute.ipynb` | repeated generation of synthetic audiences |
| `scripts/02_Compute_ISC_RealSynthetic.ipynb` | split-half inter-subject correlation of real and synthetic audiences |

Scripts (run from `scripts/`; each writes to `results/<name>/`; all random seeds are fixed, so the results in `results/` are reproduced exactly):

| Script | Content |
|---|---|
| `gsr_model.py` | the forward model as a module (same functions as in the notebook) and the reference event timeline |
| `film_features.py` | low-level audiovisual features of the film |
| `03_validation_correspondence.py matched` | correspondence of synthetic and real audience averages: 1,000 synthetic audiences, circular-shift test, random event timelines, noise ceiling, co-timed windowed correlation, model variants, event-level responses. `matched`: the synthetic signals receive the high-pass filter of the real data; `published`: synthetic signals not filtered |
| `04_isc_variability.py` | inter-subject correlation of real and synthetic audiences; effect of attentional dropout and idiosyncratic sudomotor activity |
| `05_event_timing.py` | AI time stamps vs. audiovisual transients of the film; timelines based on low-level salience |
| `07_peak_correspondence.py` | reverse correlation: largest peaks of the real audience traced back to the film vs. annotated events |
| `08_annotation_reliability.py 100 200` | agreement between repeated annotation runs and models; correspondence and peak hits per run |
| `09_timing_refinement.py 60` | content vs. timing of the annotation runs; coverage of brief orienting events |
| `10_figures.py` | figures from the results of the scripts above |

Requirements: Python 3 with `numpy`, `scipy`, `pandas`, `matplotlib`.
