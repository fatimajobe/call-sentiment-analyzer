"""
Tests pour app/core.py. SpeechToTextEngine et SentimentClassifier sont
mockés pour ne pas charger les vrais modèles à chaque test.
"""

from unittest.mock import MagicMock, patch

from app.audio_ops.loader import InvalidAudioError
from app.core import CallSentimentPipeline


def _pipeline_with_mocks(transcript="bonjour", verdict=None, transcribe_raises=None):
    verdict = verdict or {"sentiment": "positif", "confidence": 0.9}

    with patch("app.core.SpeechToTextEngine") as MockASR, \
         patch("app.core.SentimentClassifier") as MockNLP:

        asr_instance = MagicMock()
        if transcribe_raises:
            asr_instance.transcribe.side_effect = transcribe_raises
        else:
            asr_instance.transcribe.return_value = transcript
        MockASR.return_value = asr_instance

        nlp_instance = MagicMock()
        nlp_instance.classify.return_value = verdict
        MockNLP.return_value = nlp_instance

        pipeline = CallSentimentPipeline()

    return pipeline


def test_run_happy_path():
    pipeline = _pipeline_with_mocks(
        transcript="je suis très content",
        verdict={"sentiment": "positif", "confidence": 0.95},
    )

    result = pipeline.run("fake_path.wav")

    assert result == {
        "transcription": "je suis très content",
        "sentiment": "positif",
        "confidence": 0.95,
    }


def test_run_handles_invalid_audio():
    pipeline = _pipeline_with_mocks(
        transcribe_raises=InvalidAudioError("Fichier audio vide.")
    )

    result = pipeline.run("fake_path.wav")

    assert "error" in result
    assert "vide" in result["error"]


def test_run_handles_empty_transcript():
    pipeline = _pipeline_with_mocks(transcript="")

    result = pipeline.run("fake_path.wav")

    assert "error" in result


def test_run_handles_unexpected_asr_error():
    pipeline = _pipeline_with_mocks(
        transcribe_raises=RuntimeError("erreur modèle inattendue")
    )

    result = pipeline.run("fake_path.wav")

    assert "error" in result
    assert "transcription" in result["error"].lower()
