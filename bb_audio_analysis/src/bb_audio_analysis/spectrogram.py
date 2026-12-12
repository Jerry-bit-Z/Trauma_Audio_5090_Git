"""Audacity-matched spectrogram plot (requires the `notebook` extra: librosa, matplotlib)."""
import numpy as np


def plot_spec(sig, sr, title="", win_length=2048, zero_pad=4, hop_length=64,
              gain=20, db_range=80, ax=None, show=True):
    """Mel-scaled spectrogram using Audacity's defaults: periodic Hann window of
    `win_length`, `zero_pad` zero-padding factor, colour range [-gain-db_range, -gain] dB
    with a full-scale sine at 0 dB. Returns the matplotlib Figure."""
    import librosa
    import matplotlib.pyplot as plt

    n_fft = win_length * zero_pad
    win = np.hanning(win_length + 1)[:-1]                      # periodic Hann
    S = librosa.stft(sig, n_fft=n_fft, hop_length=hop_length,
                     win_length=win_length, window=win)
    P = np.abs(S) ** 2 / (win.sum() / 2) ** 2                  # full-scale sine = 0 dB
    P_db = librosa.power_to_db(P, ref=1.0, top_db=None)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    times = librosa.frames_to_time(np.arange(P.shape[1]), sr=sr, hop_length=hop_length)

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
    else:
        fig = ax.figure
    m = ax.pcolormesh(times, librosa.hz_to_mel(freqs, htk=True), P_db, shading="nearest",
                      vmin=-gain - db_range, vmax=-gain, cmap="magma")
    ticks = [f for f in [100, 250, 500, 1000, 2000, 4000, 8000, 16000] if f < sr / 2]
    ax.set_yticks(librosa.hz_to_mel(ticks, htk=True))
    ax.set_yticklabels([f"{t/1000:g}k" if t >= 1000 else str(t) for t in ticks])
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Hz"); ax.set_title(title)
    fig.colorbar(m, ax=ax, format="%+2.0f dB")
    fig.tight_layout()
    if show:
        plt.show()
    return fig
