# Journal des problèmes rencontrés

Ce journal garde une trace des incidents qui ont affecté le travail, des essais de correction et de leur vérification. Il sert à expliquer à l’oral comment les données et les résultats ont été contrôlés. Les risques du protocole sont documentés à la fin.

## Difficulté rencontrée pendant la reprise dans le notebook

**Récupérer et examiner les données.** Le jeu Figshare était réparti dans quatre archives ZIP distinctes. Pour exploiter les coupes, il fallait retrouver les fichiers MATLAB `.mat` dans les archives, comprendre la structure de chaque fichier et repérer les champs de l’image, du masque tumoral, du patient et de la classe.

**Démarche suivie.** Dans le notebook, une première coupe a été lue directement depuis son ZIP avec `ZipFile` et `h5py`, puis affichée avec le contour du masque pour vérifier leur correspondance. La lecture des champs `PID` et `label` a ensuite été étendue aux quatre archives afin de réunir toutes les coupes dans un même inventaire.

**Vérification.** L’inventaire contient 3 064 coupes et 233 patients distincts. Les cinq premières coupes ont le même PID, ce qui illustre pourquoi la répartition doit se faire par patient. [Coupe avec contour](mon_projet/captures/08-notebook-contour-tumoral-superpose.png) · [Inventaire des quatre archives](mon_projet/captures/18-notebook-inventaire-quatre-archives.png) · [Effectifs vérifiés par classe](mon_projet/captures/19-notebook-effectifs-par-classe.png)

## Extension du projet à partir du dépôt de référence

| Problème ou constat | Démarche et solution | Vérification |
| --- | --- | --- |
| Le terminal réseau restreint renvoyait `Could not resolve host: github.com`. | Consultation du dépôt par le connecteur GitHub, puis clonage local autorisé. | La révision locale est `d5f78fa23fb979fa6ba0c45da445d6675b79c539`. |
| Le dépôt de référence ne publie pas les partitions acceptées ni le jeu IRM brut. | Utilisation de sa fabrique de modèles dans un adaptateur dédié avec le manifeste déjà vérifié du projet local. | Les architectures A1 et A2 produisent chacune trois logits pour une coupe. Les nouveaux résultats ont leur propre protocole. |
| L'analyse d'occultation initiale conservait principalement des variations de probabilité. | Conservation des trois probabilités pour chaque coupe et chaque patient, avec deux remplissages et cinq témoins appariés par coupe. | Les prédictions originales des deux modèles ont été reproduites ; le changement de classe par patient peut maintenant être mesuré. |
| Le matériel local utilise PyTorch CPU et huit threads logiques, et les entraînements concurrents ralentissent les époques. | Limitation des threads par expérimentation, budgets identiques pour les variantes comparées, historique sauvegardé après chaque entraînement. | Les exécutions terminées comportent leurs métriques, durées et points de contrôle archivés. |
| Une carte Grad-CAM calculée pour la classe prédite ne décrit pas forcément la classe annotée lors d'une erreur. | Calcul des deux cartes sur les coupes mal classées, puis comparaison des cartes valides par paires. | Les cartes sans masse positive sont comptées et exclues uniquement des mesures pour lesquelles elles sont indéfinies. |
| Le CNN sur recadrages classait correctement les 35 patients de validation, ce qui pousse la température ajustée vers une valeur très faible. | Ajustement borné de la température sur validation, puis vérification séparée des probabilités sur test. | La température atteint 0,1 et la perte logarithmique de test augmente de 0,357 à 0,715. Les classes prédites restent identiques. |
| L'ajout systématique de dropout n'améliore pas forcément la généralisation. | Comparaison du CNN compact avec et sans dropout à 0,2 et avec ou sans augmentation d'intensité, sur les mêmes patients, graines et budgets. | La validation sélectionne le modèle de base dans les deux vues. Sur les 35 patients du test local, le macro F1 du CNN recadré passe de 84,82 % à 69,34 % avec dropout seul. Pour cette architecture et ce budget, nous conservons le modèle de base et vérifions l'utilité de la régularisation sur validation avant de l'adopter dans un futur projet. |
| L'exécution automatisée du notebook a signalé des avertissements de permissions lors du nettoyage du noyau Jupyter. | Vérification directe du fichier notebook sauvegardé avec `nbformat`. | Les huit cellules de code possèdent un numéro d'exécution, les figures et les tableaux sont présents, et aucune cellule n'a de sortie d'erreur. |

Ces constats sont documentés dans le [rapport anglais](report/REPORT.md), avec les fichiers de résultats et les limites de chaque expérience. Le [notebook complémentaire](mon_projet/02_extended_experiments.ipynb) contient les tableaux reproductibles de cette extension.

## Reprise du protocole du rapport de référence

| Problème rencontré | Démarche et vérification |
| --- | --- |
| Les manifests validés et les poids historiques du collègue sont absents du dépôt public. | Reconstruction du programme d'optimisation publié. L'inventaire correspond exactement à l'empreinte d'origine et l'allocation de test est déterminée de façon unique par le coût entier et les effectifs publiés. Les cinq folds reconstruits ont les mêmes effectifs et objectifs scientifiques, mais leurs empreintes ne correspondent pas au manifeste historique. |
| Le PyTorch Windows installé était limité au CPU. | Vérification de l'environnement Kali `~/asr-env` avec CUDA 12.6 et la carte NVIDIA T500. Les modèles du dépôt d'origine y ont effectué des forwards/backwards natifs. |
| La première époque native A1 a pris 503 secondes avec les accès aux fichiers Windows depuis WSL. | Arrêt contrôlé du pilote en cours, copie temporaire des données de développement vers ext4, contrôle SHA-256 des quatre fichiers, préchargement ordonné, puis reprise. La même époque a reproduit exactement la perte et le F1 en 164 secondes. |
| Les budgets de 20 à 30 époques sur cinq folds et plusieurs modèles étaient trop longs pour le matériel local. | Un pilote A1 de trois époques a été achevé. La répétition B1 est définie comme une expérience courte d'une époque sur les cinq folds pour chacune des deux graines, selon la préférence de conserver les dimensions natives. |
| Le cinquième fit de la campagne courte a pris anormalement longtemps. | Vérification du PID, du CPU, de la mémoire et du GPU, puis interruption ciblée de ce processus et reprise avec vérification SHA-256 des checkpoints des quatre folds déjà achevés. Les dix fits B1 (cinq folds et deux graines) sont maintenant terminés. La préparation séquentielle et les blocs de 512 coupes permettent de suivre l'avancement. |
| La cohorte externe vérifiée ne comporte que des tumeurs hypophysaires. | Sélection déterministe préalable de vingt patients distincts issus du jeu britannique de référence, avec images et masques vérifiés. Le MobileNet préentraîné identifie 17 patients sur 20, tandis que le modèle initialisé aléatoirement prédit systématiquement la classe hypophysaire. Cette observation limite l'interprétation à la sensibilité de la classe disponible. |
| La comparaison des deux initialisations MobileNet avec une partie du réseau gelée pouvait désavantager l'initialisation aléatoire. | Nouvelle expérience avec 1 520 931 paramètres entraînables dans les deux modèles pendant une époque. Le macro F1 sur les 47 patients du test est de 0,1356 (aléatoire) et 0,6104 (ImageNet). |
| La copie WSL du cache de test pouvait différer après transfert. | Comparaison SHA-256 des sept fichiers de test sous Windows et ext4, tous identiques. Les 3 064 fichiers sources correspondent à l'empreinte de contenu publiée. Les quatre CNN natifs entraînés sur les 186 patients de développement ont été évalués sur les 47 patients du test. |

### Durée d'entraînement et contraintes matérielles

La durée de calcul a été l'une des difficultés majeures. Au départ, PyTorch sous Windows fonctionnait sur CPU. Le passage à Kali Linux sous WSL et l'utilisation du GPU NVIDIA T500 (4 Go) ont permis d'entraîner les modèles natifs. La mémoire disponible a conduit à limiter les lots physiques à quatre coupes de taille identique, avec accumulation de gradients pour obtenir un lot effectif de 16. Les accès aux fichiers Windows étaient également lents. La copie vérifiée du cache sur le système de fichiers Linux a ramené la durée d'une même époque A1 de 8 min 23 s à 2 min 44 s, soit environ 67 % de réduction, avec la même perte et le même F1 de validation.

| Expérience terminée | Durée cumulée enregistrée |
| --- | ---: |
| Grille de dropout et augmentation (64 époques) | 16 min 12 s |
| Expérience tumeur visible/masquée (20 époques) | 8 min 18 s |
| Pilote A1 natif (3 époques) | 8 min 57 s |
| B1 natif, cinq folds et deux graines | 26 min 29 s |
| Quatre CNN natifs finaux | 13 min 33 s |
| MobileNet entièrement entraînable, pilotes et modèles finaux | 14 min 33 s |
| Grad-CAM et occultation des CNN natifs | 6 min 50 s |
| **Total des étapes mesurées** | **1 h 34 min 52 s** |

Ces durées correspondent aux calculs terminés et enregistrés dans les historiques. Le temps réel de développement a été plus long, notamment à cause des installations, de la reconstruction des partitions, de la préparation des données et des tentatives interrompues. Un entraînement de 602 époques comme celui du rapport de référence représenterait environ 30 heures de calcul à trois minutes par époque, à titre purement indicatif. Pour garder la résolution native et la validation croisée tout en maîtrisant le temps de calcul, nous avons donc réduit le budget des nouveaux modèles finaux à une époque. La validation croisée répétée B1 a été achevée en sauvegardant et en vérifiant chaque checkpoint, ce qui a permis de reprendre après un ralentissement sans recommencer les entraînements déjà terminés.

## 7 décembre 2026

| Problème observé | Diagnostic et action | Vérification et état |
| --- | --- | --- |
| Les accès à Figshare et au dépôt PyTorch échouaient avec `Could not resolve host` depuis le terminal restreint. | L’environnement du terminal ne résolvait pas ces hôtes. J’ai utilisé l’accès réseau autorisé. Le lien global « Download all » renvoyait une réponse de vérification du site. J’ai récupéré la liste des quatre fichiers et leurs sommes MD5 à partir des métadonnées officielles de la version 8, puis utilisé les liens individuels. | L’API a fourni les quatre noms et sommes de contrôle. Les liens individuels ont donné les quatre archives originales. |
| Des téléchargements des archives IRM se coupaient avant la fin (`curl` codes 28 et 56). | J’ai conservé les téléchargements partiels sous l’extension `.part` et utilisé `curl --continue-at -` pour reprendre à partir des octets reçus. La première commande de reprise parallèle s’arrêtait à la première erreur remontée par une tâche. J’ai conservé les messages de chaque tentative et laissé les autres transferts continuer. | Les quatre sommes MD5 des ZIP correspondent aux valeurs publiées par Figshare. |
| `h5py` et `torch` étaient absents, puis `pip` a perdu la connexion pendant le téléchargement de PyTorch (`WinError 10054`). | J’ai installé `h5py` dans `.venv`. J’ai téléchargé le paquet CPU officiel de PyTorch séparément avec reprise, puis l’ai installé depuis le fichier local. Un premier import, lancé pendant l’installation, a échoué au chargement de `_C`. | L’import a réussi après la copie complète du paquet. PyTorch indique `2.10.0+cpu`. `pip check` ne signale aucune dépendance cassée. |
| Le masque chargé depuis HDF5 était transposé par rapport au contour d’origine `tumorBorder` lors de la vérification des axes. | J’ai comparé le masque à une rasterisation des coordonnées MATLAB sur 26 coupes réelles de deux archives. `data.py` applique la même transposition à l’image et au masque. | L’IoU médian avec le contour rasterisé passe d’environ 0,0014 à 0,996. Les 26 masques restent présents après préparation à 128 × 128. |
| La description d’acquisition indique une matrice de 512 × 512, mais les fichiers contiennent deux résolutions. | `data.py` lit les dimensions réelles, construit le recadrage sur cette grille et redimensionne les deux entrées à 128 × 128. Pour les masques, une cellule est marquée si au moins un de ses pixels d’origine était annoté. Cela conserve les petites lésions et peut légèrement agrandir leur contour. | La préparation complète a retrouvé 3 049 coupes de 512 × 512 et 15 de 256 × 256. Les 3 064 coupes et leurs masques passent les contrôles. |
| Le CNN sur coupe entière a un F1 de validation instable. De l’époque 5 à l’époque 7, il passe de 0,790 à 0,191 alors que la perte d’entraînement passe de 0,342 à 0,263. | Les deux indicateurs portent sur des patients différents et mesurent des choses différentes. La cause précise de l’oscillation reste indéterminée. Le protocole prévu sélectionne le point de sauvegarde au meilleur F1 macro de validation. | Le modèle entier retenu vient de l’époque 12, avec un F1 de validation de 0,814. Les courbes conservent toutes les époques. L’instabilité reste une limite de cette expérience à graine unique. |
| Les durées des époques variaient fortement sur CPU et Grad-CAM n’affichait aucune progression intermédiaire. | Le processus a été surveillé jusqu’aux dernières époques et à l’écriture des fichiers d’analyse. La cause des variations de durée reste indéterminée. | Les deux entraînements et l’analyse des 420 coupes de test se sont terminés avec succès. |
| `git status` a renvoyé `fatal: cannot change to '<user-folder>'` lors de l’inspection du dossier. | J’ai vérifié les fichiers directement depuis le dossier du projet. L’erreur Git n’était pas nécessaire à résoudre pour exécuter les scripts. | L’inventaire des fichiers du projet a fonctionné. L’origine de l’erreur Git reste indéterminée. |

## Fiche à ajouter lors d’un nouvel incident

**Date et étape**

**Symptôme reproductible** avec la commande ou la manipulation, le message exact et le fichier ou la métrique affectée.

**Diagnostic** avec l’indice qui mène à la cause. Si plusieurs causes restent plausibles, indique lesquelles.

**Essais et correction** avec le résultat de chaque essai qui a compté. Note le fichier modifié ou le réglage testé.

**Vérification et conséquence** avec une commande, un effectif, une capture ou un graphique. Indique si l’incident est résolu, si une limitation subsiste et quels résultats doivent être recalculés.

## Risques à contrôler pendant les expériences

| Risque | Vérification attendue |
| --- | --- |
| Fuite entre coupes d’un même patient | Contrôle du manifeste par `PID`, y compris entre validation et test. Comparaison des doublons exacts de pixels entre partitions. |
| Mélange entre données d’essai et test final | L’essai `--validation-only` sélectionne les époques sur la validation. La commande d’explication exige une évaluation finale enregistrée. |
| Contour décalé après redimensionnement | La figure d’inspection a été vérifiée sur une coupe d’entraînement par classe. Consulter les contours lorsqu’on change la résolution ou le code de conversion. |
| Interprétation trop forte d’une carte Grad-CAM | Comparer sa masse dans le masque à l’aire de ce masque et à des régions témoins. Relever la résolution de la carte, les cartes nulles et les occultations sans témoin admissible. |
