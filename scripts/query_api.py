"""
Exemple d'appel à l'API Call Sentiment Analyzer.
Usage : python scripts/query_api.py chemin/vers/audio.mp3
"""

import sys
import requests

ENDPOINT = "http://127.0.0.1:8000/predict"


def query(audio_path: str):
    with open(audio_path, "rb") as handle:
        files = {"file": (audio_path, handle, "audio/mpeg")}
        response = requests.post(ENDPOINT, files=files)

    print(f"Statut HTTP : {response.status_code}")
    print(response.json())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage : python scripts/query_api.py <chemin_audio>")
        raise SystemExit(1)

    query(sys.argv[1])
