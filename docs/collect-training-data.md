# Préparer le prochain entraînement

Le modèle actuel manque encore le visage truqué de la comparaison. Un autre modèle publié, GenD, a également été testé : avec les recadrages disponibles, il manque cet exemple et provoque davantage de fausses alertes. Il reste expérimental. Les résultats sont dans `reports/gend-comparison-results.md`.

Un entraînement supplémentaire a aussi été réalisé avec 5 349 paires publiques original/visage remplacé. Il progresse sur ce nouveau jeu, mais manque toujours la comparaison fournie et régresse sur une partie des anciens tests. Aucun candidat n'a remplacé le modèle actif. Voir [les résultats détaillés](../reports/expanded-training-results.md).

La prochaine amélioration justifiée est d'ajouter des exemples représentatifs des images que tu veux analyser. La réussite sur une photo déjà connue ne suffirait pas à démontrer que le détecteur fonctionne ailleurs. Si l'original est disponible, le mode **Compare versions** permet déjà de localiser les changements entre les deux versions ; il ne certifie pas leur authenticité.

## Quels fichiers réunir ?

- Des paires : l'image ou la vidéo originale, puis la même scène avec le visage réellement remplacé. Garder les fichiers de meilleure qualité disponibles.
- Des personnes, scènes et méthodes de trucage variées, avec plusieurs sources indépendantes. Plusieurs centaines d'images consécutives d'une seule vidéo ne constituent pas plusieurs centaines de cas indépendants.
- Des vraies scènes difficiles également : compression, éclairage de cinéma, effets visuels, petits visages. Pour ce projet, « original » signifie que le visage n'a pas été remplacé ; cela ne certifie pas toute la scène.
- Le lien ou le nom de la source et, si possible, l'outil utilisé pour créer le trucage. Quand plusieurs visages sont présents, préciser lequel a été changé.

Ne pas réenregistrer les originaux en qualité réduite ni agrandir artificiellement les petits visages. Appliquer ensuite les mêmes variations de compression et de résolution aux deux classes pour éviter que le modèle apprenne simplement à reconnaître la qualité du fichier.

## Où les mettre ?

Le dossier local `data/new_examples` est prêt. Regrouper les deux versions de chaque scène dans un dossier distinct :

```text
data/new_examples/
  paire_001/
    original.jpg
    truque.jpg
    source.txt
  paire_002/
    original.mp4
    truque.mp4
    source.txt
```

Dans `source.txt`, noter simplement l'origine des fichiers, le visage changé et les liens avec les autres dossiers : même personne, même vidéo, autre version du même trucage. Il ne faut pas remplir de tableau technique.

Ces fichiers restent locaux et sont exclus de Git. Ce dossier n'est pas importé automatiquement dans l'entraînement actuel. Il faudra vérifier les annotations, les doublons et les liens entre sources avant de l'intégrer.

## Comment vérifier le progrès ?

Séparer les personnes et les vidéos d'origine entre apprentissage et évaluation. Toutes les versions et toutes les images d'une même source doivent rester ensemble. Garder une partie des nouvelles sources complètement à l'écart jusqu'au test final. La comparaison déjà fournie reste un cas de régression connu et ne servira pas à apprendre les deux réponses.

Mesurer séparément les trucages manqués et les vrais visages accusés à tort, sur des images individuelles et sur des vidéos. Choisir les réglages sur la validation, puis garder les seuils fixes pour le test final. Réentraîner plus longtemps sur les mêmes images ne garantit pas de mieux reconnaître une nouvelle méthode de trucage.
