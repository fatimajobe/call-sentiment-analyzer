"""
Moteur de reconnaissance vocale (ASR) basé sur Wav2Vec 2.0 fine-tuné pour
le français : jonatasgrosman/wav2vec2-large-xlsr-53-french.
"""

from __future__ import annotations

import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from app.config import ASR_MODEL_ID, SAMPLE_RATE_HZ
from app.audio_ops.loader import prepare_audio


def _pick_device(requested: str | None) -> str:
    if requested:
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


class SpeechToTextEngine:
    def __init__(self, model_id: str = ASR_MODEL_ID, device: str | None = None):
        self.device = _pick_device(device)
        print(f"[ASR] chargement de '{model_id}' sur {self.device}...")
        self.processor = Wav2Vec2Processor.from_pretrained(model_id)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_id).to(self.device)
        self.model.eval()

    def transcribe_array(self, waveform) -> str:
        """Transcrit un signal numpy déjà normalisé à 16kHz mono."""
        encoded = self.processor(
            waveform, sampling_rate=SAMPLE_RATE_HZ, return_tensors="pt", padding=True
        )
        values = encoded.input_values.to(self.device)

        with torch.no_grad():
            logits = self.model(values).logits

        token_ids = torch.argmax(logits, dim=-1)
        text = self.processor.batch_decode(token_ids)[0]
        return text.strip()

    def transcribe(self, filepath: str) -> str:
        """Charge, prépare et transcrit un fichier audio en une seule étape."""
        waveform = prepare_audio(filepath)
        return self.transcribe_array(waveform)


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage : python -m app.audio_ops.speech_to_text <chemin_audio>")
        raise SystemExit(1)

    engine = SpeechToTextEngine()
    print("Texte transcrit :", engine.transcribe(sys.argv[1]))
