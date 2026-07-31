"""
Tests pour app/audio_ops/loader.py. Les fichiers audio de test sont générés
à la volée (tons purs / silence), aucun téléchargement de modèle requis.
"""

import numpy as np
import soundfile as sf
import pytest

from app.audio_ops.loader import (
    prepare_audio,
    check_extension,
    InvalidAudioError,
    SAMPLE_RATE_HZ,
)


def _make_wav(path, duration_sec=1.0, sr=8000, silent=False, amplitude=0.5):
    n = int(duration_sec * sr)
    if silent:
        signal = np.zeros(n, dtype=np.float32)
    else:
        t = np.linspace(0, duration_sec, n, endpoint=False)
        signal = amplitude * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    sf.write(path, signal, sr)


def test_check_extension_accepts_wav_and_mp3():
    check_extension("appel.wav")
    check_extension("appel.mp3")
    check_extension("APPEL.WAV")


def test_check_extension_rejects_other_formats():
    with pytest.raises(InvalidAudioError):
        check_extension("appel.ogg")
    with pytest.raises(InvalidAudioError):
        check_extension("appel.txt")


def test_prepare_audio_valid_file(tmp_path):
    path = tmp_path / "ok.wav"
    _make_wav(str(path), duration_sec=1.0, sr=8000)

    waveform = prepare_audio(str(path))

    assert isinstance(waveform, np.ndarray)
    assert abs(len(waveform) - SAMPLE_RATE_HZ) < 10  # rééchantillonné à 16kHz
    assert np.max(np.abs(waveform)) <= 1.0 + 1e-6  # normalisé


def test_prepare_audio_rejects_silence(tmp_path):
    path = tmp_path / "silence.wav"
    _make_wav(str(path), duration_sec=1.0, sr=8000, silent=True)

    with pytest.raises(InvalidAudioError):
        prepare_audio(str(path))


def test_prepare_audio_rejects_bad_extension(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("pas un fichier audio")

    with pytest.raises(InvalidAudioError):
        prepare_audio(str(path))


def test_prepare_audio_rejects_too_long(tmp_path, monkeypatch):
    import app.audio_ops.loader as loader_module

    monkeypatch.setattr(loader_module, "MAX_CALL_DURATION_SECONDS", 1)

    path = tmp_path / "long.wav"
    _make_wav(str(path), duration_sec=2.0, sr=8000)

    with pytest.raises(InvalidAudioError):
        loader_module.prepare_audio(str(path))
