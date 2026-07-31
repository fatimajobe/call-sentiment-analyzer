# Résultats de démonstration

| Fichier | Transcription obtenue | Sentiment attendu | Sentiment prédit | Confiance |
|---|---|---|---|---|
| exemple_positif.mp3 | bonjour je voulais absolument vous remercier pour l'intervention d'hier votre livreur est arrivé en avance il a été très courtois et ma commande était complète et parfaitement emballée je suis vraiment ravis de votre sérieux continuez comme ça | Positif | Positif | 0.9872 |
| exemple_negatif.mp3 | bonjour je vous contacte parce que je suis franchement en colère ma commande devait arriver lundi et on ait jeudi toujours rien j'ai déjà envoyé des mails restés sans réponse c'est inadmissible je veux être remboursée immédiatement | Négatif | Négatif | 0.9903 |
| exemple_neutre.mp3 | bonjour j'aimerais savoir si vous livrez bien dans le quartier des almadies et quel est le délai moyen pour une commande passée aujourd'hui merci de me recontacter quand vous pourrez | Neutre | Neutre | 0.5782 |

## Contexte du test

- Les 3 fichiers de test sont générés par synthèse vocale (gTTS) à partir de phrases écrites comme de vrais appels clients (ouverture, contexte, clôture), une par classe de sentiment.
- Les résultats ci-dessus ont été obtenus en interrogeant l'API FastAPI (`POST /predict`) exposée depuis un conteneur Docker, via l'interface Swagger (`/docs`) — validant le pipeline de bout en bout : chargement audio → ASR (Wav2Vec2) → sentiment (DistilCamemBERT) → réponse JSON.
- Les 3 classes ont été correctement identifiées, avec une transcription fidèle au texte de synthèse d'origine (quelques légères imprécisions ASR sur les noms propres et la ponctuation, sans impact sur la classification).

## Remarque sur le cas neutre

Le cas neutre illustre bien le comportement attendu face à une phrase purement informative, sans opinion exprimée : le modèle de sentiment (entraîné sur des avis notés en étoiles) identifie ici nativement la classe "neutre" (3 étoiles) comme gagnante, avec une confiance de 0.5782. Ce score plus modéré que sur les cas positif/négatif tranchés est cohérent : une question logistique neutre laisse naturellement plus d'ambiguïté qu'un avis clairement exprimé. Le plancher de confiance (`NEUTRAL_CONFIDENCE_FLOOR` dans `app/config.py`) sert par ailleurs de filet de sécurité dans le cas inverse : si la classe gagnante avait été positif/négatif avec un score sous ce seuil, la prédiction finale aurait automatiquement basculé vers "neutre" par prudence.
