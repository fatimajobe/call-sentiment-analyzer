"""
Interface Gradio permettant de tester le pipeline complet de bout en bout :
audio en entrée -> transcription affichée -> sentiment + score de confiance.
"""

from __future__ import annotations

import gradio as gr

from app.core import CallSentimentPipeline

print("Chargement des modèles (première fois : peut prendre 1-2 minutes)...")
pipeline = CallSentimentPipeline()
print("Modèles prêts.")

LABEL_DISPLAY = {
    "positif": "😊 Positif",
    "négatif": "😞 Négatif",
    "neutre": "😐 Neutre",
}


def handle_submission(audio_filepath):
    if audio_filepath is None:
        return "Aucun fichier fourni.", "-", 0.0

    outcome = pipeline.run(audio_filepath)

    if "error" in outcome:
        return f"⚠️ {outcome['error']}", "-", 0.0

    label = LABEL_DISPLAY.get(outcome["sentiment"], outcome["sentiment"])
    return outcome["transcription"], label, outcome["confidence"]


demo = gr.Interface(
    fn=handle_submission,
    inputs=gr.Audio(type="filepath", label="Fichier audio (.wav ou .mp3, max 5 min)"),
    outputs=[
        gr.Textbox(label="Transcription (ASR)", lines=3),
        gr.Textbox(label="Sentiment détecté"),
        gr.Number(label="Score de confiance"),
    ],
    title="🎙️ Analyseur de Sentiment pour Appels Vocaux",
    description=(
        "Dépose un extrait audio en français. Le pipeline le transcrit "
        "(Wav2Vec 2.0) puis évalue le sentiment exprimé (DistilCamemBERT) : "
        "positif, négatif ou neutre."
    ),
    examples=[
        ["sample_audio/exemple_positif.mp3"],
        ["sample_audio/exemple_negatif.mp3"],
        ["sample_audio/exemple_neutre.mp3"],
    ],
)


if __name__ == "__main__":
    demo.launch()
