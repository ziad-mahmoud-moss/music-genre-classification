from pathlib import Path

import librosa
import numpy as np


SAMPLE_RATE = 22050
MAX_DURATION = 30.0
MIN_DURATION = 3.0

N_FFT = 2048
HOP_LENGTH = 512
N_MFCC = 20

FEATURE_VERSION = "audio_features_v1"


def extract_audio_features(audio_source):
    """
    Extract 74 numerical features from an audio file.

    Uses up to the first 30 seconds.
    Accepts a file path or a seekable file-like object.
    """

    if isinstance(audio_source, Path):
        audio_source = str(audio_source)

    if hasattr(audio_source, "seek"):
        audio_source.seek(0)

    y, sr = librosa.load(
        audio_source,
        sr=SAMPLE_RATE,
        mono=True,
        duration=MAX_DURATION
    )

    if len(y) < int(MIN_DURATION * sr):
        raise ValueError(
            "The audio must contain at least 3 seconds."
        )

    if not np.isfinite(y).all():
        raise ValueError(
            "The audio contains invalid values."
        )

    if np.max(np.abs(y)) < 1e-6:
        raise ValueError(
            "The audio is silent or too quiet."
        )

    magnitude = np.abs(
        librosa.stft(
            y,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            center=True,
            pad_mode="constant"
        )
    )

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=128
    )

    chroma = librosa.feature.chroma_stft(
        S=magnitude ** 2,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        tuning=0.0
    )

    rms = librosa.feature.rms(
        S=magnitude,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH
    )

    centroid = librosa.feature.spectral_centroid(
        S=magnitude,
        sr=sr
    )

    bandwidth = librosa.feature.spectral_bandwidth(
        S=magnitude,
        sr=sr
    )

    rolloff = librosa.feature.spectral_rolloff(
        S=magnitude,
        sr=sr,
        roll_percent=0.85
    )

    zcr = librosa.feature.zero_crossing_rate(
        y,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH
    )

    feature_groups = {
        "mfcc": mfcc,
        "chroma": chroma,
        "rms": rms,
        "centroid": centroid,
        "bandwidth": bandwidth,
        "rolloff": rolloff,
        "zcr": zcr
    }

    features = {}

    for group_name, matrix in feature_groups.items():

        for index, values in enumerate(matrix, start=1):

            prefix = f"{group_name}_{index:02d}"

            features[f"{prefix}_mean"] = float(
                np.mean(values)
            )

            features[f"{prefix}_std"] = float(
                np.std(values)
            )

    if len(features) != 74:
        raise ValueError(
            "Unexpected number of audio features."
        )

    if not np.isfinite(
        list(features.values())
    ).all():

        raise ValueError(
            "Feature extraction produced invalid values."
        )

    return features