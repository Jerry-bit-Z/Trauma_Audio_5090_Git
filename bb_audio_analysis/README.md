# bb-audio-analysis

Offline reproduction of an Audacity cleanup chain for black-box audio, plus helpers.

| Function | Module | What it does |
|---|---|---|
| `noise_profile(noise)` | `audacity_nr` | Audacity "Get Noise Profile" (mean power per bin, 2048-pt Hann, hop 512) |
| `reduce_noise(x, profile, sr, ...)` | `audacity_nr` | Port of Audacity 3.x Noise Reduction |
| `audacity_lowpass(x, sr, cutoff_hz, rolloff_db_per_oct)` | `audacity_nr` | Audacity Low-Pass Filter (causal Butterworth) |
| `dereverb_wpe(x, sr, ...)` | `audacity_nr` | Single-channel WPE dereverberation |
| `plot_spec(sig, sr, title)` | `spectrogram` | Audacity-matched mel spectrogram |
| `extract_audio(video, out)` | `extract` | Pull the audio track out of a video |

## Install

From this folder:

```bash
pip install -e ".[all]"        # core + moviepy + librosa/matplotlib/soundfile/ipykernel
# or just the DSP core (numpy + scipy):
pip install -e .
```

## Use

```python
from bb_audio_analysis import noise_profile, reduce_noise, audacity_lowpass, dereverb_wpe

prof = noise_profile(y_noise)
y_dn = reduce_noise(y, prof, sr, noise_reduction_db=12, sensitivity=6, freq_smoothing_bands=3)
y_lp = audacity_lowpass(y_dn, sr, cutoff_hz=8000, rolloff_db_per_oct=24)
```

Extract audio from a video:

```bash
bb-extract-audio /path/to/clip.mp4 -o /path/to/clip.mp3
```

## Notebook

`notebooks/ap_1.ipynb` walks through the noise profile, denoise, low-pass and dereverb chain.
It reads recordings from `DATA_DIR` (default `~/bb_audio_analysis/mp3`), which is outside
this repository: audio files are gitignored and must not be committed.
