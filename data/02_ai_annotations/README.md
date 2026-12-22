# AI annotations of *Partly Cloudy*

One JSON file per annotation run: `<model>_<prompt>_run<NN>.json`.

| File | Content |
|---|---|
| `gemini-3.1-pro_P1_run00.json` | reference annotation; its 15 events are the input of the main simulation (`scripts/gsr_model.py`, `MOVIE_EVENTS`) |
| `gemini-3.1-pro_P1_run01` … `run09` | repeated runs with the same model and prompt |
| `gemini-4-argon_P1_run01` … `run03` | runs with a newer model of the same family |
| `invalid/gemini-3.1-pro_P1_run06.json` | excluded: time stamps exceed the duration of the film (up to 427 s for a 319-s film) |

Every run was made in Google AI Studio in a new session, with the video file that the participants saw (5 min 19 s, including the audio track) attached to the prompt below. A run is treated as invalid if it returns time stamps beyond the end of the film.

## File format

```json
{
 "model": "gemini-3.1-pro",
 "interface": "Google AI Studio",
 "date": "2026-12-06",
 "temperature": "default (not set)",
 "audio_included": true,
 "prompt_id": "P1",
 "notes": "…",
 "events": [{"timestamp_sec": 92, "intensity": 2.0, "description": "…"}]
}
```

`timestamp_sec` is the onset of the event in the film (stimulus onset, without physiological lag); `intensity` is the model's rating on the scale defined in the prompt.

## Prompt P1

```
Role: You are an expert in psychophysiology and affective computing.
Task: Analyze the attached 5-minute video stimulus to identify discrete "arousal events" that would trigger a Phasic Skin Conductance Response (SCR).
Coding_Criteria:
Identify_Onset: Note the exact second (timestamp) a stimulus begins that would cause a startle, an orientation response, or a sharp emotional shift (e.g., a jump_scare, a loud_noise, a sudden_visual_change, or a highly_emotional_dialogue_beat).
Assign_Intensity: On a scale of 0.5 to 5.0, estimate the "Neural_Strength" of the stimulus.
0.5 - 1.5: Minor orientation (a new character enters, a phone rings).
1.6 - 3.5: Moderate arousal (an argument starts, a tense moment).
3.6 - 5.0: Peak arousal (a physical shock, a major plot twist, a loud explosion).
Output_Format: Please provide the data strictly as a Markdown Table and then as a JSON list so I can parse it into my Python/MATLAB model.
JSON_Structure_Example: [{"timestamp_sec": 92, "intensity": 2.0, "description": "brief description of event"}]
Constraints:
Do not include the 1-5 second physiological lag; I want the stimulus onset (the "neural" event). My forward model will handle the convolution and lag.
Ignore the tonic (slow-moving) background; focus only on discrete phasic triggers.
```

The runs are scored by `scripts/08_annotation_reliability.py` and `scripts/09_timing_refinement.py`.
