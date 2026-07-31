# Résultats de démonstration

| Fichier | Transcription obtenue | Sentiment attendu | Sentiment prédit | Confiance |
|---|---|---|---|---|
| exemple_positif.mp3 | bonjour je vous appelle pour vous dire que je suis vraiment très satisfait du service que jai reçu la semaine dernière le technicien a été ponctuel professionnel et le problème a été réglé rapidement merci beaucoup cétait parfait | Positif | Positif | 0.9798 |
| exemple_negatif.mp3 | bonjour jappelle car je suis extrêmement déçu par votre service jattends une réponse depuis trois semaines et personne ne me rappelle le service était catastrophiques et je ne compte plus jamais commande chez vous | Négatif | Négatif | 0.9886 |
| exemple_neutre.mp3 | bonjour je vous appelle simplement pour savoir à quelle heure ouvre le magasin demain matin et si vous êtes ouvert le dimanche également merci de votre réponse | Neutre | Neutre | 0.4655 |

## Remarques

- Les 3 fichiers de test sont générés par synthèse vocale (gTTS) à partir de phrases écrites comme de vrais appels clients (ouverture, contexte, clôture), une par classe de sentiment.
- Les résultats ci-dessus ont été obtenus en interrogeant l'API FastAPI (`POST /predict`), validant le pipeline de bout en bout.
- Le cas neutre illustre le rôle du plancher de confiance (`NEUTRAL_CONFIDENCE_FLOOR` dans `app/config.py`) : le modèle de sentiment, entraîné sur des avis notés en étoiles, hésite naturellement face à une phrase purement informative sans opinion exprimée. Sous ce seuil, la prédiction bascule automatiquement vers "neutre".
