# Image Python légère
FROM python:3.11-slim

# libsndfile (soundfile) + ffmpeg (décodage mp3), requis par librosa
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

# Dépendances Python installées avant le code pour profiter du cache Docker
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Code source et fichiers audio de démo
COPY app/ app/
COPY sample_audio/ sample_audio/

EXPOSE 8000

# Les modèles Hugging Face sont téléchargés au premier démarrage du conteneur
CMD ["uvicorn", "app.rest_api.server:api", "--host", "0.0.0.0", "--port", "8000"]
