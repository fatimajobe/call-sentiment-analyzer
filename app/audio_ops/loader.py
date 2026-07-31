"""
Ouverture d'un fichier audio, conversion mono / 16 kHz / amplitude normalisée,
et contrôles de validité (extension, contenu non vide, durée, silence).
"""

from __future__ import annotations

import numpy as np
import librosa

from app.config import (
    SAMPLE_RATE_HZ,
    MAX_CALL_DURATION_SECONDS,
    ALLOWED_EXTENSIONS,
    SILENCE_ENERGY_FLOOR,
)


class InvalidAudioError(Exception):
    """Un fichier audio ne respecte pas une des contraintes du pipeline."""


def check_extension(path: str) -> None:
    if not path.lower().endswith(ALLOWED_EXTENSIONS):
        raise InvalidAudioError(
            f"Extension non prise en charge pour '{path}'. "
            f"Extensions acceptées : {ALLOWED_EXTENSIONS}"
        )


def _read_raw(path: str) -> tuple[np.ndarray, int]:
    try:
        samples, native_rate = librosa.load(path, sr=None, mono=True)
    except Exception as exc:  # decodage impossible, fichier corrompu, etc.
        raise InvalidAudioError(f"Lecture du fichier audio impossible : {exc}") from exc
    return samples, native_rate


def _enforce_duration(samples: np.ndarray, native_rate: int) -> None:
    duration = len(samples) / native_rate
    if duration > MAX_CALL_DURATION_SECONDS:
        raise InvalidAudioError(
            f"Durée trop longue ({duration:.1f}s > {MAX_CALL_DURATION_SECONDS}s autorisées)."
        )


def _normalize_amplitude(samples: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(samples)) if samples.size else 0.0
    return samples / peak if peak > 0 else samples


def _reject_silence(samples: np.ndarray) -> None:
    energy = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0
    if energy < SILENCE_ENERGY_FLOOR:
        raise InvalidAudioError("Aucun signal détecté : le fichier semble silencieux.")


def prepare_audio(path: str) -> np.ndarray:
    """
    Pipeline de préparation complet : validation d'extension -> lecture ->
    contrôle de durée -> rééchantillonnage 16 kHz -> normalisation -> contrôle
    de silence. Retourne un tableau 1D prêt pour le modèle ASR.
    """
    check_extension(path)

    samples, native_rate = _read_raw(path)
    if samples is None or len(samples) == 0:
        raise InvalidAudioError("Le fichier audio ne contient aucun échantillon.")

    _enforce_duration(samples, native_rate)

    if native_rate != SAMPLE_RATE_HZ:
        samples = librosa.resample(samples, orig_sr=native_rate, target_sr=SAMPLE_RATE_HZ)

    samples = _normalize_amplitude(samples)
    _reject_silence(samples)

    return samples


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage : python -m app.audio_ops.loader <chemin_audio>")
        raise SystemExit(1)

    audio = prepare_audio(sys.argv[1])
    print(f"{len(audio)} échantillons chargés ({len(audio) / SAMPLE_RATE_HZ:.2f}s @ {SAMPLE_RATE_HZ}Hz)")
