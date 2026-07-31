"""
Tests pour app/nlp/sentiment_engine.py (logique d'agrégation et de décision
uniquement — sans charger le vrai modèle DistilCamemBERT).
"""

from app.nlp.sentiment_engine import collapse_star_scores, choose_label


def test_collapse_star_scores_groups_correctly():
    raw = [
        {"label": "1 star", "score": 0.05},
        {"label": "2 stars", "score": 0.05},
        {"label": "3 stars", "score": 0.10},
        {"label": "4 stars", "score": 0.30},
        {"label": "5 stars", "score": 0.50},
    ]
    totals = collapse_star_scores(raw)

    assert totals["négatif"] == 0.10
    assert totals["neutre"] == 0.10
    assert totals["positif"] == 0.80


def test_choose_label_clear_positive():
    totals = {"positif": 0.95, "négatif": 0.03, "neutre": 0.02}
    result = choose_label(totals)

    assert result["sentiment"] == "positif"
    assert result["confidence"] == 0.95


def test_choose_label_clear_negative():
    totals = {"positif": 0.02, "négatif": 0.93, "neutre": 0.05}
    result = choose_label(totals)

    assert result["sentiment"] == "négatif"
    assert result["confidence"] == 0.93


def test_choose_label_low_confidence_becomes_neutral():
    totals = {"positif": 0.52, "négatif": 0.30, "neutre": 0.18}
    result = choose_label(totals, floor=0.6)

    assert result["sentiment"] == "neutre"
    assert result["confidence"] == 0.48


def test_choose_label_already_neutral_stays():
    totals = {"positif": 0.20, "négatif": 0.15, "neutre": 0.65}
    result = choose_label(totals)

    assert result["sentiment"] == "neutre"
    assert result["confidence"] == 0.65


def test_choose_label_respects_custom_floor():
    totals = {"positif": 0.55, "négatif": 0.30, "neutre": 0.15}

    assert choose_label(totals, floor=0.5)["sentiment"] == "positif"
    assert choose_label(totals, floor=0.7)["sentiment"] == "neutre"
