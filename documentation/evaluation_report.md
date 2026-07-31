# Évaluation quantitative du pipeline

Évaluation réalisée sur le jeu de données annoté (`eval_data/manifest.json`, 9 fichiers audio).

## Résumé

- **WER global (ASR)** : 0.144
- **Accuracy (sentiment)** : 1.000
- **Precision macro** : 1.000
- **Recall macro** : 1.000
- **F1-score macro** : 1.000

## Détail par classe

```
precision    recall  f1-score   support

      neutre       1.00      1.00      1.00         3
     négatif       1.00      1.00      1.00         3
     positif       1.00      1.00      1.00         3

    accuracy                           1.00         9
   macro avg       1.00      1.00      1.00         9
weighted avg       1.00      1.00      1.00         9
```

## Détail par fichier

| Fichier | Sentiment réf. | Sentiment prédit | Confiance | Texte prédit |
|---|---|---|---|---|
| pos_01.mp3 | positif | positif ✅ | 0.9789 | je tenais à vous dire que je suis très content de ma dernière commande tout était parfait et livrée attends |
| pos_02.mp3 | positif | positif ✅ | 0.9733 | un grand merci à votre équipe laccueil était chaleureux et le produit correspond exactement amé attente |
| pos_03.mp3 | positif | positif ✅ | 0.9919 | franchement bravo ceste la meilleure expérience client que jayu depuis longtemps |
| neg_01.mp3 | négatif | négatif ✅ | 0.9791 | je suis très mécontent mon colie est arrivé cassé et personne ne répond au téléphone |
| neg_02.mp3 | négatif | négatif ✅ | 0.9877 | ceste inacceptable jattend encore un remboursement promis qil y a un mois |
| neg_03.mp3 | négatif | négatif ✅ | 0.9953 | le service à été catastrophique du début à la fin je ne recommanderai jamais votre entreprise |
| neu_01.mp3 | neutre | neutre ✅ | 0.5565 | pouvez-vous me confirmer les oraires douverture de votre magasin ce week-end |
| neu_02.mp3 | neutre | neutre ✅ | 0.5802 | je voudrais savoir combien coûte la livraison pour une commande en dehors de daccard |
| neu_03.mp3 | neutre | neutre ✅ | 0.5668 | jaimerais avoir des informations sur les moyens de paiement accepter sur votre site |