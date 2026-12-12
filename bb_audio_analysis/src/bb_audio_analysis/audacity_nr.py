"""
Python port of Audacity's Noise Reduction effect (NoiseReductionBase.cpp, Audacity 3.x)
plus its Low-Pass Filter, for reproducing an Audacity cleanup pipeline offline.

Audacity's algorithm, step by step:
  1. STFT: 2048-sample Hann analysis window, 4 steps per window (hop 512), no zero padding.
  2. Noise profile: the MEAN power (|X|^2) of each frequency bin over every window of the
     noise-only selection.
  3. Classification ("second greatest" method): for each bin of each window, look at that
     window plus its 2 neighbours on each side (1 + steps_per_window = 5 windows). If the
     second-largest power among the 5 is <= sensitivity*ln(10) * profile_mean, the bin is noise.
     (sensitivity = -log10 of the chance that pure noise is mistaken for signal.)
  4. Gains: noise bins get 10^(-reduction_dB/20), signal bins get 1.
  5. Time smoothing: attack 20 ms (gain ramps up before a signal starts) and
     release 100 ms (gain decays after it stops), in equal dB steps per window.
  6. Frequency smoothing: each gain is replaced by the geometric mean of the gains within
     +/- N bins.
  7. Multiply the spectrum by the gains, inverse FFT, Hann synthesis window, overlap-add.
"""
import numpy as np


def _hann(n):
    # periodic Hann, as Audacity builds it: 0.5 - 0.5*cos(2*pi*k/N)
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def _stft(x, win, hop, pad=True):
    n = len(win)
    if pad:  # pad so that every sample is covered by the full 4 overlapping windows
        x = np.concatenate([np.zeros(n - hop), x, np.zeros(n)])
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    return np.fft.rfft(frames * win, axis=1).T  # (bins, frames)


def noise_profile(noise, win_size=2048, steps_per_window=4):
    """Step 1 ('Get Noise Profile'). noise: 1-D array or (channels, samples).
    Audacity averages the profile over every window of every selected channel."""
    noise = np.atleast_2d(noise)
    win, hop = _hann(win_size), win_size // steps_per_window
    powers = [np.abs(_stft(ch, win, hop, pad=False)) ** 2 for ch in noise]
    return np.concatenate(powers, axis=1).mean(axis=1)  # (bins,)


def reduce_noise(x, profile, sr, noise_reduction_db=12.0, sensitivity=6.0,
                 freq_smoothing_bands=3, win_size=2048, steps_per_window=4,
                 attack_time=0.02, release_time=0.10):
    """Step 2 (OK in the dialog). x: 1-D array or (channels, samples). Returns same shape."""
    x = np.asarray(x, dtype=np.float64)
    mono = x.ndim == 1
    x = np.atleast_2d(x)

    win = _hann(win_size)
    hop = win_size // steps_per_window
    atten = 10 ** (-noise_reduction_db / 20)
    one_attack = 10 ** (-noise_reduction_db / (1 + int(attack_time * sr / hop)) / 20)
    one_release = 10 ** (-noise_reduction_db / (1 + int(release_time * sr / hop)) / 20)
    threshold = sensitivity * np.log(10.0) * profile[:, None]
    n_examine = 1 + steps_per_window
    half = n_examine // 2

    out = np.empty_like(x)
    for c, ch in enumerate(x):
        X = _stft(ch, win, hop)
        P = np.abs(X) ** 2
        n_bins, n_frames = P.shape

        # 3. second-greatest power over each frame and its neighbours
        Pp = np.pad(P, ((0, 0), (half, half)))
        first = np.zeros_like(P)
        second = np.zeros_like(P)
        for k in range(n_examine):
            p = Pp[:, k:k + n_frames]
            second = np.maximum(second, np.minimum(first, p))
            first = np.maximum(first, p)
        is_noise = second <= threshold

        # 4. gains
        G = np.where(is_noise, atten, 1.0)

        # 5. attack (backwards in time), then release (forwards in time)
        for t in range(n_frames - 2, -1, -1):
            np.maximum(G[:, t], G[:, t + 1] * one_attack, out=G[:, t])
        for t in range(1, n_frames):
            np.maximum(G[:, t], G[:, t - 1] * one_release, out=G[:, t])

        # 6. frequency smoothing: mean of log-gains over +/- N bins (clipped at the edges)
        if freq_smoothing_bands > 0:
            b = int(freq_smoothing_bands)
            logG = np.log(G)
            cs = np.vstack([np.zeros((1, n_frames)), np.cumsum(logG, axis=0)])
            lo = np.clip(np.arange(n_bins) - b, 0, n_bins)
            hi = np.clip(np.arange(n_bins) + b + 1, 0, n_bins)
            G = np.exp((cs[hi] - cs[lo]) / (hi - lo)[:, None])

        # 7. resynthesis with Hann synthesis window and overlap-add
        frames = np.fft.irfft(X * G, n=win_size, axis=0).T * win
        total = (n_frames - 1) * hop + win_size
        y = np.zeros(total)
        norm = np.zeros(total)
        for t in range(n_frames):
            y[t * hop:t * hop + win_size] += frames[t]
            norm[t * hop:t * hop + win_size] += win ** 2   # = 1.5 in steady state
        y /= np.maximum(norm, 1e-12)
        start = win_size - hop
        out[c] = y[start:start + ch.shape[0]]

    return out[0] if mono else out


def audacity_lowpass(x, sr, cutoff_hz=1000.0, rolloff_db_per_oct=6):
    """Audacity's Low-Pass Filter: a causal Butterworth IIR whose order is rolloff/6
    (6 dB/oct -> order 1 ... 48 dB/oct -> order 8). Single pass, so it has phase shift
    like Audacity does (not zero-phase filtfilt)."""
    from scipy.signal import butter, sosfilt
    order = int(rolloff_db_per_oct // 6)
    sos = butter(order, cutoff_hz, btype="low", fs=sr, output="sos")
    return sosfilt(sos, x, axis=-1)


# ---------------------------------------------------------------------------
# Dereverberation: single-channel WPE (Weighted Prediction Error)
# Nakatani et al. 2010; same algorithm as the nara_wpe package, written out in numpy.
# Linear: each STFT bin's late reverb is predicted from that bin's own past frames
# (skipping the most recent `delay` frames, so the direct sound and early reflections
# are kept) and subtracted. It removes energy; it never synthesises new content.
# ---------------------------------------------------------------------------
def dereverb_wpe(x, sr, win_ms=32.0, delay=3, predict_ms=200.0, iterations=3, eps=1e-10):
    """x: 1-D array or (channels, samples) (channels processed independently).
    win_ms     : STFT window (rounded to a power of two); hop = window/4.
    delay      : frames skipped before prediction starts (protects direct sound).
    predict_ms : how much of the reverb tail the filter spans -> taps = predict_ms / hop.
                 Longer removes more reverb but risks eating into speech on short clips.
    iterations : re-estimates of the target speech power (2-3 is usually enough)."""
    x = np.asarray(x, dtype=np.float64)
    mono = x.ndim == 1
    x = np.atleast_2d(x)

    n = int(2 ** round(np.log2(win_ms / 1000 * sr)))
    hop = n // 4
    taps = max(1, int(round(predict_ms / 1000 * sr / hop)))
    win = _hann(n)

    out = np.empty_like(x)
    for c, ch in enumerate(x):
        Y = _stft(ch, win, hop)                     # (bins, frames)
        F, T = Y.shape
        # stacked delayed past frames: Yt[f, t, k] = Y[f, t - delay - k]
        Yp = np.pad(Y, ((0, 0), (delay + taps - 1, 0)))
        Yt = np.stack([Yp[:, taps - 1 - k: taps - 1 - k + T] for k in range(taps)], axis=2)

        Z = Y.copy()
        for _ in range(iterations):
            lam = np.maximum(np.abs(Z) ** 2, eps)               # speech power estimate
            Yw = Yt / lam[:, :, None]
            R = np.einsum("ftk,ftl->fkl", Yw, Yt.conj())        # weighted covariance
            r = np.einsum("ftk,ft->fk", Yw, Y.conj())
            R += (1e-6 * np.trace(R, axis1=1, axis2=2).real / taps)[:, None, None] * np.eye(taps)
            g = np.linalg.solve(R, r[:, :, None])[:, :, 0]      # prediction filter per bin
            Z = Y - np.einsum("fk,ftk->ft", g.conj(), Yt)

        frames = np.fft.irfft(Z, n=n, axis=0).T * win
        total = (T - 1) * hop + n
        y = np.zeros(total); norm = np.zeros(total)
        for t in range(T):
            y[t * hop:t * hop + n] += frames[t]
            norm[t * hop:t * hop + n] += win ** 2
        y /= np.maximum(norm, 1e-12)
        out[c] = y[n - hop:n - hop + ch.shape[0]]

    return out[0] if mono else out