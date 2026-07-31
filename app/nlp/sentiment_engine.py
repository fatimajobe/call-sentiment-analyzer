"""
Classification de sentiment (positif / négatif / neutre) à partir d'un texte,
via le modèle DistilCamemBERT (cmarkea/distilcamembert-base-sentiment), qui
prédit nativement une note de 1 à 5 étoiles.

Mapping des étoiles vers les 3 classes finales :
    1-2 étoiles -> négatif
    3 étoiles   -> neutre
    4-5 étoiles -> positif
"""

from __future__ import annotations

from transformers import pipeline

from app.config import SENTIMENT_MODEL_ID, NEUTRAL_CONFIDENCE_FLOOR

STARS_TO_LABEL = {
    "1 star": "négatif",
    "2 stars": "négatif",
    "3 stars": "neutre",
    "4 stars": "positif",
    "5 stars": "positif",
}


def collapse_star_scores(star_scores: list[dict]) -> dict[str, float]:
    """
    Regroupe les 5 scores bruts du modèle (par étoile) en 3 scores agrégés.
    Entrée : [{"label": "1 star", "score": 0.1}, ...]
    Sortie : {"positif": ..., "négatif": ..., "neutre": ...}
    """
    totals = {"positif": 0.0, "négatif": 0.0, "neutre": 0.0}
    for entry in star_scores:
        label = STARS_TO_LABEL[entry["label"]]
        totals[label] += entry["score"]
    return totals


def choose_label(totals: dict[str, float], floor: float = NEUTRAL_CONFIDENCE_FLOOR) -> dict:
    """
    Détermine la classe finale à partir des scores agrégés. Si la classe
    gagnante est positif/négatif mais que son score reste sous `floor`
    (le modèle hésite), on retombe sur "neutre" par prudence.
    """
    winner = max(totals, key=totals.get)
    winner_score = totals[winner]

    if winner != "neutre" and winner_score < floor:
        return {"sentiment": "neutre", "confidence": round(1 - winner_score, 4)}

    return {"sentiment": winner, "confidence": round(winner_score, 4)}


class SentimentClassifier:
    def __init__(self, model_id: str = SENTIMENT_MODEL_ID, device: int = -1):
        # device=-1 -> CPU ; device=0 -> premier GPU disponible
        print(f"[Sentiment] chargement de '{model_id}'...")
        self._pipe = pipeline(
            task="text-classification",
            model=model_id,
            tokenizer=model_id,
            device=device,
        )

    def classify(self, text: str) -> dict:
        """Retourne {"sentiment": "positif|négatif|neutre", "confidence": float}."""
        if not text or not text.strip():
            return {"sentiment": "neutre", "confidence": 0.0}

        star_scores = self._pipe(text, top_k=None)
        totals = collapse_star_scores(star_scores)
        return choose_label(totals)


if __name__ == "__main__":
    import sys

    sample_text = sys.argv[1] if len(sys.argv) > 1 else "Je suis très satisfait du service."
    classifier = SentimentClassifier()
    print(classifier.classify(sample_text))
