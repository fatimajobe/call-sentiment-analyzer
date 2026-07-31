"""
Point d'entrée unique du pipeline audio -> transcription -> sentiment.
Utilisé aussi bien par l'API REST que par l'interface Gradio.
"""

from __future__ import annotations

from app.audio_ops.speech_to_text import SpeechToTextEngine
from app.audio_ops.loader import InvalidAudioError
from app.nlp.sentiment_engine import SentimentClassifier


class CallSentimentPipeline:
    def __init__(self):
        self.speech_to_text = SpeechToTextEngine()
        self.sentiment = SentimentClassifier()

    def run(self, filepath: str) -> dict:
        """
        Exécute le pipeline complet sur un fichier audio.
        Succès : {"transcription": str, "sentiment": str, "confidence": float}
        Échec  : {"error": str}
        """
        try:
            transcript = self.speech_to_text.transcribe(filepath)
        except InvalidAudioError as exc:
            return {"error": str(exc)}
        except Exception as exc:  # erreur inattendue côté modèle ASR
            return {"error": f"Erreur pendant la transcription : {exc}"}

        if not transcript:
            return {"error": "Transcription vide : impossible d'évaluer le sentiment."}

        try:
            verdict = self.sentiment.classify(transcript)
        except Exception as exc:  # erreur inattendue côté modèle de sentiment
            return {"error": f"Erreur pendant l'analyse de sentiment : {exc}"}

        return {
            "transcription": transcript,
            "sentiment": verdict["sentiment"],
            "confidence": verdict["confidence"],
        }


if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) != 2:
        print("Usage : python -m app.core <chemin_audio>")
        raise SystemExit(1)

    pipeline = CallSentimentPipeline()
    print(json.dumps(pipeline.run(sys.argv[1]), indent=2, ensure_ascii=False))
