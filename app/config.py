"""
Paramètres globaux du pipeline, regroupés ici pour éviter les valeurs
« magiques » éparpillées dans le code.
"""

# --- Audio ---
SAMPLE_RATE_HZ = 16_000
MAX_CALL_DURATION_SECONDS = 5 * 60  # 5 minutes, imposé par le sujet
ALLOWED_EXTENSIONS = (".wav", ".mp3")
SILENCE_ENERGY_FLOOR = 1e-4  # en dessous : on considère qu'il n'y a pas de signal

# --- Modèles Hugging Face ---
ASR_MODEL_ID = "jonatasgrosman/wav2vec2-large-xlsr-53-french"
SENTIMENT_MODEL_ID = "cmarkea/distilcamembert-base-sentiment"

# Le modèle de sentiment est entraîné sur des avis notés de 1 à 5 étoiles.
# Sur un texte sans opinion tranchée, la classe gagnante (positif/négatif)
# obtient souvent un score proche de 0.5 : sous ce plancher on préfère
# répondre "neutre" plutôt que de forcer une polarité peu fiable.
NEUTRAL_CONFIDENCE_FLOOR = 0.6
