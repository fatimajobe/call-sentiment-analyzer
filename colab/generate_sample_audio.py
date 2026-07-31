# ============================================================
# À COPIER DANS DES CELLULES GOOGLE COLAB (une section = une cellule)
# Génère les 3 fichiers audio de démo (positif / négatif / neutre) avec gTTS
# ============================================================

# --- Cellule 1 : installer gTTS ---
# !pip install -q gtts

# --- Cellule 2 : générer les 3 fichiers ---
from gtts import gTTS
import os

os.makedirs("sample_audio", exist_ok=True)

calls = {
    "exemple_positif": (
        "Bonjour, je vous appelle pour vous dire que je suis vraiment très satisfait "
        "du service que j'ai reçu la semaine dernière. Le technicien a été ponctuel, "
        "professionnel, et le problème a été réglé rapidement. Merci beaucoup, c'était parfait."
    ),
    "exemple_negatif": (
        "Bonjour, j'appelle car je suis extrêmement déçu par votre service. "
        "J'attends une réponse depuis trois semaines et personne ne me rappelle. "
        "Le service était catastrophique et je ne compte plus jamais commander chez vous."
    ),
    "exemple_neutre": (
        "Bonjour, je vous appelle simplement pour savoir à quelle heure ouvre le magasin "
        "demain matin, et si vous êtes ouverts le dimanche également. Merci de votre réponse."
    ),
}

for name, text in calls.items():
    tts = gTTS(text=text, lang="fr")
    path = f"sample_audio/{name}.mp3"
    tts.save(path)
    print(f"Créé : {path}")

# --- Cellule 3 : écoute rapide (optionnel) ---
# from IPython.display import Audio
# Audio("sample_audio/exemple_positif.mp3")

# --- Cellule 4 : test du pipeline complet sur les 3 fichiers ---
import sys
sys.path.append(".")
from app.core import CallSentimentPipeline

pipeline = CallSentimentPipeline()

for name in calls:
    path = f"sample_audio/{name}.mp3"
    print(f"\n--- {name} ---")
    print(pipeline.run(path))
