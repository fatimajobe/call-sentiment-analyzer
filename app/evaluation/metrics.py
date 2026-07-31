"""
Métriques d'évaluation du pipeline :
- WER (Word Error Rate) global pour l'ASR, via jiwer.
- Accuracy et F1-score macro pour la classification de sentiment, via scikit-learn.
"""

from __future__ import annotations

from jiwer import wer as jiwer_wer
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
)


def compute_corpus_wer(references: list[str], hypotheses: list[str]) -> float:
    """
    WER calculé globalement sur tout le corpus (total des erreurs / total des
    mots de référence), plus robuste qu'une simple moyenne des WER individuels.
    """
    return jiwer_wer(references, hypotheses)


def compute_sentiment_metrics(references: list[str], predictions: list[str]) -> dict:
    """Retourne accuracy, precision/recall/F1 macro, et le rapport détaillé par classe."""
    accuracy = accuracy_score(references, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        references, predictions, average="macro", zero_division=0
    )
    detailed_report = classification_report(references, predictions, zero_division=0)

    return {
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "detailed_report": detailed_report,
    }
