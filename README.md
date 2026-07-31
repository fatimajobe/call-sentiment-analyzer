# 🎙️ Call Sentiment Analyzer

Pipeline automatisé qui transcrit un appel vocal en texte (ASR) puis en détecte le sentiment (positif, négatif, neutre).

---

## 📐 Architecture
Audio (.wav/.mp3)
│
▼
Préparation audio (mono, 16kHz, normalisation, contrôles)
│
▼
ASR — Wav2Vec 2.0 (jonatasgrosman/wav2vec2-large-xlsr-53-french)
│
▼
Sentiment — DistilCamemBERT fine-tuné
│
▼
{ transcription, sentiment, confidence }


---

## 🗂️ Structure du projet

call-sentiment-analyzer/
├── app/
│ ├── config.py # Paramètres centralisés (SR, seuils, modèles...)
│ ├── core.py # Orchestrateur du pipeline complet
│ ├── audio_ops/
│ │ ├── loader.py # Chargement, validation et normalisation audio
│ │ └── speech_to_text.py # Transcription via Wav2Vec 2.0
│ ├── nlp/
│ │ └── sentiment_engine.py # Classification de sentiment
│ ├── rest_api/
│ │ └── server.py # API REST (FastAPI)
│ ├── web_ui/
│ │ └── interface.py # Interface Gradio
│ └── evaluation/
│ ├── metrics.py # Calcul WER / accuracy / F1
│ └── run_evaluation.py # Script d'évaluation quantitative (bonus)
├── tests/ # Tests unitaires (pytest)
├── colab/ # Scripts d'exploration pour Google Colab
├── sample_audio/ # 3 fichiers audio de démo (1 par classe)
├── eval_data/ # Jeu de données annoté pour l'évaluation (bonus)
├── scripts/ # Exemple d'appel à l'API
├── documentation/ # Résultats de démonstration + rapport d'évaluation
├── requirements.txt
├── Dockerfile # (bonus)
└── README.md


---

## ⚙️ Installation

```bash
git clone https://github.com/fatimajobe/call-sentiment-analyzer.git
cd call-sentiment-analyzer

python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

---

## 🚀 Utilisation

### Interface Gradio

En local :
```bash
python -m app.web_ui.interface
```

Sur Google Colab :
```python
import sys
sys.path.append(".")
from app.web_ui.interface import demo

demo.launch(share=True, debug=True)
```
Un lien public temporaire (`https://xxxxx.gradio.live`) s'affiche, valable environ une semaine.

### API REST

En local :
```bash
uvicorn app.rest_api.server:api --reload
```

Documentation interactive (Swagger) disponible automatiquement sur `/docs`.

Exemple avec `curl` :
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -F "file=@sample_audio/exemple_positif.mp3"
```

Exemple avec le script Python fourni :
```bash
python scripts/query_api.py sample_audio/exemple_positif.mp3
```

Réponse type :
```json
{
  "transcription": "bonjour je vous appelle pour vous dire que je suis vraiment très satisfait du service...",
  "sentiment": "positif",
  "confidence": 0.9798
}
```

---

## 🧠 Modèles utilisés

| Rôle | Modèle | Justification |
|---|---|---|
| ASR | [`jonatasgrosman/wav2vec2-large-xlsr-53-french`](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-french) | Fine-tuné spécifiquement pour le français à partir de XLSR-53, bon compromis performance/simplicité d'usage via `transformers`. |
| Sentiment | [`cmarkea/distilcamembert-base-sentiment`](https://huggingface.co/cmarkea/distilcamembert-base-sentiment) | Version distillée de CamemBERT, entraînée sur des avis clients notés en étoiles. La note (1 à 5 étoiles) est ramenée à 3 classes (1-2 → négatif, 3 → neutre, 4-5 → positif), avec un plancher de confiance (0.6) qui bascule les prédictions incertaines vers "neutre". |

---

## ✅ Gestion des erreurs

Le pipeline gère proprement :
- les extensions de fichier non supportées (hors `.wav`/`.mp3`) ;
- les fichiers vides ou corrompus ;
- l'audio silencieux ;
- les fichiers dépassant la durée maximale (5 minutes).

---

## 🧪 Démonstration

3 fichiers audio de test (`sample_audio/`), un par classe de sentiment, avec les résultats documentés dans `documentation/demo_results.md`.

---

## 📊 Évaluation quantitative (bonus)

Un petit jeu de données annoté (`eval_data/manifest.json`, 9 phrases : 3 par classe de sentiment) permet de mesurer :
- le **WER** (Word Error Rate) global de l'ASR ;
- l'**accuracy** et le **F1-score macro** de la classification de sentiment.

**1. Générer l'audio du jeu d'évaluation** (sur Colab, via `colab/generate_eval_audio.py`).

**2. Lancer l'évaluation :**
```bash
python -m app.evaluation.run_evaluation
```

Le script affiche un résumé dans la console et écrit un rapport détaillé dans `documentation/evaluation_report.md` (WER global, accuracy, precision/recall/F1 macro, rapport par classe, et détail ligne par ligne).

**Résultats obtenus :** WER = 0.144, Accuracy = 1.000, F1-score macro = 1.000 (détail complet dans `documentation/evaluation_report.md`).

---

## 🐳 Docker (bonus)

```bash
docker build -t call-sentiment-analyzer .
docker run -p 8000:8000 call-sentiment-analyzer
```

---

## ⚠️ Limites connues

- Pipeline optimisé pour le français uniquement.
- La qualité de la transcription dépend du bruit de fond et de la qualité d'enregistrement.
- Le modèle de sentiment n'a pas été entraîné spécifiquement sur du langage oral transcrit (disfluences, hésitations).
- Durée maximale supportée : 5 minutes par fichier.
