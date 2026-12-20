# Cahier de travail · Beyond the Diagnosis

Garde tes réponses et associe chaque conclusion à une preuve. Le F1 renseigne sur la classification. Grad-CAM estime où se situent les activations liées à une classe. L’occultation mesure la sensibilité du score à une modification de l’image.

## 1. Comprendre ce que reçoit le modèle

Ouvre `data/prepared/inspection.png` et `data/prepared/dataset_summary.json` après la préparation. Choisis une coupe de chaque classe. Sur chaque exemple, repère l’image complète, la zone délimitée par le masque et la portion d’image qui entre dans le modèle avec recadrage. Décris ce que le recadrage change dans la taille apparente de la tumeur et dans le contexte visible.

Relève les effectifs par classe en coupes et en patients pour chaque partition. Explique pourquoi ces deux décomptes diffèrent. Vérifie que chaque partition couvre les trois classes et que les identifiants patients sont disjoints. **Auto-vérification.** Si un patient fournit douze coupes, combien peuvent se retrouver en validation quand les autres sont en entraînement ? Zéro.

## 2. Suivre l’apprentissage du CNN

Dans `train.py`, repère la première convolution, la dernière couche et le calcul de la perte. Sur papier, trace le trajet d’une coupe jusqu’aux trois scores. Explique ce que la convolution apprend à détecter et pourquoi la dernière couche produit trois valeurs. Pendant les premiers essais, relève la perte d’entraînement et la métrique de validation. Si la perte d’entraînement diminue tandis que le F1 de validation baisse, formule une explication et indique ce que tu vérifierais.

Sur le run fourni, retrouve le décrochage du modèle sur coupe entière entre les époques 5 et 7. Lis ensuite dans `metrics.json` l’époque choisie pour chacun des deux modèles. Explique pourquoi le dernier point de la courbe d’entraînement et le point de sauvegarde retenu peuvent correspondre à des époques différentes.

Écris les paramètres partagés par les deux entraînements et la différence d’entrée. Les deux modèles utilisent les mêmes partitions de patients. Explique à quel moment le modèle recadré reçoit l’information fournie par l’annotation experte.

## 3. Lire les performances par patient

Calcule à la main la prédiction d’un patient dont deux coupes ont les vecteurs de probabilités `[0.6, 0.3, 0.1]` et `[0.2, 0.5, 0.3]`. Moyenne chaque colonne avant de choisir une classe. Observe que les deux premières classes se retrouvent à égalité et vérifie la règle appliquée dans le code.

Pour chaque modèle, relève le F1 macro par patient et la matrice de confusion. Le F1 macro accorde le même poids aux trois classes. Choisis une confusion fréquente et identifie les classes réelle et prédite. Relève l’écart de F1 entre les deux modèles et son intervalle bootstrap apparié. **Auto-vérification.** Explique pourquoi chaque tirage doit inclure les prédictions des deux modèles pour les mêmes patients. Si l’intervalle contient zéro, décris ce que les données laissent incertain sur le sens de l’écart.

## 4. Mettre les cartes à l’épreuve

Sur les sorties de `explain.py`, compare des prédictions correctes de classes différentes et au moins une erreur, si le test en contient. Pour chaque cas, relève la classe qui a servi à calculer la carte, le recouvrement avec le masque et les structures voisines mises en évidence. Compare l’activation dans le masque à l’aire relative de celui-ci. Une petite tumeur peut concentrer davantage d’activation que sa surface ne le laisserait attendre tout en contenant une faible part de la carte.

Compare ensuite la baisse du score après occultation tumorale et après occultation témoin pour une même classe. Formule ce que l’expérience indique sur la sensibilité du modèle à ces deux interventions. Si la carte et l’occultation donnent des indications différentes, propose deux pistes à vérifier, comme la résolution spatiale de la carte ou l’effet du remplissage sur les pixels occultés.

## 5. Préparer le rapport et l’oral

Construis le rapport autour de quatre preuves.

1. Une figure annotée et un tableau des effectifs pour expliquer les données et les partitions.
2. Les scores patients, leur incertitude et la matrice de confusion pour comparer les entrées.
3. Des cartes avec contours et un résumé des occultations pour discuter les régions utilisées.
4. Une conclusion qui répond à la question initiale et précise le périmètre de l’étude, la classification de coupes déjà sélectionnées comme tumorales, avec une localisation experte fournie au modèle recadré.

Entraîne-toi à répondre en une minute. Pour une prédiction correcte dont la carte recouvre peu la tumeur, quelle expérience te renseigne sur les informations utilisées par le modèle ?
