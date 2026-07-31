# ============================================================
# À COPIER DANS DES CELLULES GOOGLE COLAB (une section = une cellule)
# ============================================================

# --- Cellule 1 : cloner le dépôt ---
# !git clone https://github.com/<ton-compte>/call-sentiment-analyzer.git
# %cd call-sentiment-analyzer

# --- Cellule 2 : installer les dépendances ---
# !pip install -q -r requirements.txt

# --- Cellule 3 : uploader un fichier audio de test ---
# from google.colab import files
# uploaded = files.upload()

# --- Cellule 4 : exécuter le pipeline complet ---
import sys
sys.path.append(".")

from app.core import CallSentimentPipeline

pipeline = CallSentimentPipeline()

audio_path = "sample_audio/exemple_positif.mp3"  # à adapter
result = pipeline.run(audio_path)
print(result)
