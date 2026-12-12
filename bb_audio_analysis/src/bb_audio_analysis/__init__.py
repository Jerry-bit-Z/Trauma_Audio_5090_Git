"""Black-box audio analysis: Audacity-style noise reduction, dereverberation,
low-pass filtering, spectrogram plotting and audio extraction from video."""
from .audacity_nr import audacity_lowpass, dereverb_wpe, noise_profile, reduce_noise

__all__ = [
    "noise_profile",
    "reduce_noise",
    "audacity_lowpass",
    "dereverb_wpe",
    "extract_audio",
    "plot_spec",
]
__version__ = "0.1.0"


def __getattr__(name):
    # Optional-dependency helpers are imported lazily so the core DSP needs only numpy/scipy.
    if name == "extract_audio":
        from .extract import extract_audio
        return extract_audio
    if name == "plot_spec":
        from .spectrogram import plot_spec
        return plot_spec
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
