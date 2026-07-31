# ============================================================
# À COPIER DANS DES CELLULES GOOGLE COLAB (une section = une cellule)
# Génère les fichiers audio du jeu de données d'évaluation à partir
# de eval_data/manifest.json (9 phrases : 3 par classe de sentiment).
# ============================================================

# --- Cellule 1 : installer gTTS ---
# !pip install -q gtts

# --- Cellule 2 : générer les fichiers audio ---
import json
from pathlib import Path
from gtts import gTTS

MANIFEST_PATH = Path("eval_data/manifest.json")
AUDIO_DIR = Path("eval_data/audio")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

with open(MANIFEST_PATH, encoding="utf-8") as f:
    manifest = json.load(f)

for item in manifest:
    tts = gTTS(text=item["reference_text"], lang="fr")
    output_path = AUDIO_DIR / item["audio_file"]
    tts.save(str(output_path))
    print(f"Créé : {output_path}")

print(f"\n{len(manifest)} fichiers audio générés dans {AUDIO_DIR}/")
