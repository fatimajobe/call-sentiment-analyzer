from gtts import gTTS
import os

os.makedirs("sample_audio", exist_ok=True)

phrases = {
    "exemple_positif": (
        "Bonjour, je voulais absolument vous remercier pour l'intervention d'hier. "
        "Votre livreur est arrivé en avance, il a été très courtois, et ma commande "
        "était complète et parfaitement emballée. Je suis vraiment ravie de votre "
        "sérieux, continuez comme ça."
    ),
    "exemple_negatif": (
        "Bonjour, je vous contacte parce que je suis franchement en colère. Ma commande "
        "devait arriver lundi et on est jeudi, toujours rien. J'ai déjà envoyé deux "
        "mails restés sans réponse. C'est inadmissible, je veux être remboursée "
        "immédiatement."
    ),
    "exemple_neutre": (
        "Bonjour, j'aimerais savoir si vous livrez bien dans le quartier des Almadies, "
        "et quel est le délai moyen pour une commande passée aujourd'hui. Merci de me "
        "recontacter quand vous pourrez."
    ),
}

for filename, text in phrases.items():
    tts = gTTS(text=text, lang="fr")
    path = f"sample_audio/{filename}.mp3"
    tts.save(path)
    print(f"Créé : {path}")
