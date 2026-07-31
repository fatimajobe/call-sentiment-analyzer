"""
Évaluation quantitative du pipeline complet sur le jeu de données annoté
(eval_data/manifest.json + eval_data/audio/*.mp3) :
  - WER global pour la transcription (ASR)
  - Accuracy et F1-score macro pour la classification de sentiment

Usage :
    python -m app.evaluation.run_evaluation
"""

from __future__ import annotations

import json
from pathlib import Path

from app.core import CallSentimentPipeline
from app.evaluation.metrics import compute_corpus_wer, compute_sentiment_metrics

EVAL_DIR = Path("eval_data")
MANIFEST_PATH = EVAL_DIR / "manifest.json"
AUDIO_DIR = EVAL_DIR / "audio"
REPORT_PATH = Path("documentation/evaluation_report.md")


def load_manifest() -> list[dict]:
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        return json.load(f)


def run_evaluation() -> None:
    manifest = load_manifest()
    pipeline = CallSentimentPipeline()

    ref_texts, hyp_texts = [], []
    ref_labels, pred_labels = [], []
    rows = []
    skipped = []

    for item in manifest:
        audio_path = AUDIO_DIR / item["audio_file"]

        if not audio_path.exists():
            skipped.append(item["audio_file"])
            continue

        outcome = pipeline.run(str(audio_path))

        if "error" in outcome:
            print(f"[SKIP] {item['audio_file']} -> {outcome['error']}")
            skipped.append(item["audio_file"])
            continue

        ref_texts.append(item["reference_text"].lower())
        hyp_texts.append(outcome["transcription"].lower())
        ref_labels.append(item["reference_sentiment"])
        pred_labels.append(outcome["sentiment"])

        rows.append(
            {
                "audio_file": item["audio_file"],
                "reference_text": item["reference_text"],
                "predicted_text": outcome["transcription"],
                "reference_sentiment": item["reference_sentiment"],
                "predicted_sentiment": outcome["sentiment"],
                "confidence": outcome["confidence"],
            }
        )

    if not rows:
        print("Aucun fichier audio trouvé. Génère d'abord l'audio via colab/generate_eval_audio.py.")
        return

    global_wer = compute_corpus_wer(ref_texts, hyp_texts)
    sentiment_metrics = compute_sentiment_metrics(ref_labels, pred_labels)

    _print_summary(global_wer, sentiment_metrics, skipped)
    _write_markdown_report(rows, global_wer, sentiment_metrics, skipped)


def _print_summary(global_wer: float, sentiment_metrics: dict, skipped: list[str]) -> None:
    print("\n===== Résultats de l'évaluation quantitative =====")
    print(f"WER global (ASR)          : {global_wer:.3f}")
    print(f"Accuracy (sentiment)      : {sentiment_metrics['accuracy']:.3f}")
    print(f"F1-score macro (sentiment): {sentiment_metrics['f1_macro']:.3f}")
    if skipped:
        print(f"\nFichiers ignorés (absents ou en erreur) : {skipped}")
    print("\nRapport détaillé par classe :")
    print(sentiment_metrics["detailed_report"])


def _write_markdown_report(rows, global_wer, sentiment_metrics, skipped) -> None:
    lines = [
        "# Évaluation quantitative du pipeline",
        "",
        "Évaluation réalisée sur le jeu de données annoté "
        f"(`eval_data/manifest.json`, {len(rows)} fichiers audio).",
        "",
        "## Résumé",
        "",
        f"- **WER global (ASR)** : {global_wer:.3f}",
        f"- **Accuracy (sentiment)** : {sentiment_metrics['accuracy']:.3f}",
        f"- **Precision macro** : {sentiment_metrics['precision_macro']:.3f}",
        f"- **Recall macro** : {sentiment_metrics['recall_macro']:.3f}",
        f"- **F1-score macro** : {sentiment_metrics['f1_macro']:.3f}",
        "",
        "## Détail par classe",
        "",
        "```",
        sentiment_metrics["detailed_report"].strip(),
        "```",
        "",
        "## Détail par fichier",
        "",
        "| Fichier | Sentiment réf. | Sentiment prédit | Confiance | Texte prédit |",
        "|---|---|---|---|---|",
    ]

    for row in rows:
        correct = "✅" if row["reference_sentiment"] == row["predicted_sentiment"] else "❌"
        lines.append(
            f"| {row['audio_file']} | {row['reference_sentiment']} | "
            f"{row['predicted_sentiment']} {correct} | {row['confidence']:.4f} | "
            f"{row['predicted_text']} |"
        )

    if skipped:
        lines += ["", f"⚠️ Fichiers ignorés (audio manquant ou erreur pipeline) : {', '.join(skipped)}"]

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nRapport détaillé écrit dans : {REPORT_PATH}")


if __name__ == "__main__":
    run_evaluation()
