# Comparer deux versions avec un original fourni

Le détecteur automatique manque toujours le visage truqué de l'exemple. Un entraînement supplémentaire sur 5 349 paires publiques n'a pas corrigé cet échec ; aucun nouveau candidat n'a remplacé v3. Les résultats complets sont dans [expanded-training-results.md](expanded-training-results.md).

Le mode **Compare versions** utilise une information différente : l'utilisateur fournit une version qu'il considère comme originale. Il cherche les différences visibles entre deux versions du même instant. Il ne modifie aucun score du réseau et n'apprend pas les réponses sur cette image.

## Utilisation pour cette comparaison

1. Ouvrir l'application et choisir **Compare versions**.
2. Choisir **Side-by-side image**, puis charger la comparaison.
3. Laisser **Original is on the → Left** et **Split position → 50**.
4. Cliquer sur **Compare versions**. L'alignement automatique reste activé.

Pour deux fichiers séparés, utiliser **Two files**, puis attribuer l'original et la version à comparer. Les deux fichiers doivent montrer le même instant avec suffisamment de décor commun. Des scènes différentes ne constituent pas une comparaison exploitable.

## Vérification sur l'exemple connu

La première version est traitée comme originale selon l'annotation de l'utilisateur ; cette origine n'a pas été authentifiée indépendamment. Fichier local de régression : `data/regression_cases/movie-face-swap.jpg`, SHA-256 `7a4ed35863bd2998c43589576f42c9e90d82b781c72b8d8e308fd74d10e371a3`.

- 213 correspondances cohérentes sur 242 dans le décor permettent l'alignement.
- 98,2 % de la zone de référence est couverte après alignement.
- 2,4 % de l'image comparable et 17,8 % de la région du visage présentent des différences dépassant le seuil local.
- Le test de l'application avec le vrai détecteur a terminé en 0,33 seconde sur cette machine, hors démarrage de Python et de l'application.

Le masque rouge localise notamment des changements autour des yeux, du nez et de la bouche. Il peut aussi signaler des différences de cadrage ou de compression. **17,8 % mesure une surface différente, pas une probabilité de deepfake.** Un mouvement, une variation de lumière ou une retouche ordinaire peuvent également créer des différences. Une faible différence ne prouve pas davantage l'authenticité.

Le calcul utilise des points ORB hors des régions de visage, un alignement robuste RANSAC, une petite correction d'exposition estimée dans le décor et une carte des différences lissées. Les réglages sont génériques ; le seuil du réseau, ses poids et ses sorties restent inchangés. L'approche d'alignement est décrite dans la [documentation OpenCV](https://docs.opencv.org/4.13.0/d1/de0/tutorial_py_feature_homography.html).

Les vérifications automatisées couvrent les images identiques, une retouche locale connue, une compression JPEG avec petite variation d'exposition, une translation, le rejet de scènes sans rapport, le choix du côté original et la conservation/invalidation du résultat dans l'interface. Ce sont des vérifications fonctionnelles, pas une mesure de précision sur toutes les manipulations.

Les mesures locales sont conservées dans `reference-comparison.json` et `final-app-check.json`. Les images de diagnostic restent locales et sont exclues de Git avec les autres images fournies par l'utilisateur.
