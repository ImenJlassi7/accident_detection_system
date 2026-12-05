# Prédiction d'accidents routiers

## Présentation du projet

Ce projet propose un système intelligent d'analyse de vidéos de circulation afin d'estimer le risque d'accident entre véhicules.

Il combine plusieurs techniques de vision par ordinateur et d'intelligence artificielle :

- **YOLO11n** : détection des véhicules dans les images.
- **ByteTrack** : suivi des véhicules et attribution d'identifiants uniques.
- **Analyse cinématique** : estimation de la vitesse, de l'accélération et des trajectoires en mètres.
- **Réseau bayésien (pgmpy)** : estimation probabiliste du risque d'accident.
- **Système d'alertes** : classification du risque en trois niveaux : faible, moyen et élevé.

Le modèle bayésien utilise des tables de probabilités conditionnelles définies manuellement à partir d'hypothèses de conception. Il n'est pas entraîné sur un dataset d'accidents dans cette version.

## Prérequis

- Python 3.10 ou supérieur
- Git
- Une vidéo de circulation au format compatible avec OpenCV (MP4 recommandé)
- Une connexion Internet lors de la première installation des dépendances et du téléchargement éventuel des poids YOLO11n.

## Installation

### 1. Cloner le dépôt

```bash
git clone https://github.com/baccarifarah/accident_prediction.git
cd accident_prediction
```

### 2. Accéder au dossier de l'exemple

```bash
cd examples/speed_estimation
```

### 3. Créer un environnement virtuel

**Windows (PowerShell)**

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Installer les dépendances

Installer localement la bibliothèque Supervision du projet :

```bash
python -m pip install --upgrade pip
pip install -e ../..
```

Installer les bibliothèques nécessaires au traitement vidéo et à la prédiction :

```bash
pip install ultralytics trackers pgmpy "jsonargparse[signatures]" opencv-python
```

## Préparer la vidéo d'entrée

Placer manuellement votre vidéo dans :

```text
examples/speed_estimation/data/
```

Exemple :

```text
examples/speed_estimation/data/vehicles.mp4
```

**Important :** aucune vidéo n'est téléchargée automatiquement. L'utilisateur doit fournir sa propre vidéo.

## Exécuter le système de prédiction

Depuis le dossier `examples/speed_estimation`, exécuter :

```bash
python ultralytics_example.py --source_video_path data/vehicles.mp4 --target_video_path data/vehicles-risk.mp4
```

Le programme réalise les opérations suivantes :

1. Lecture de la vidéo d'entrée.
2. Détection des véhicules avec YOLO11n.
3. Suivi des véhicules avec ByteTrack.
4. Transformation des positions en coordonnées métriques.
5. Calcul de la vitesse et de la trajectoire.
6. Calcul du TTC et du Headway entre les véhicules proches.
7. Estimation du risque par le réseau bayésien.
8. Affichage des résultats et des alertes.
9. Enregistrement de la vidéo annotée.

### Paramètres optionnels

Il est possible de modifier les seuils de détection :

```bash
python ultralytics_example.py --source_video_path data/vehicles.mp4 --target_video_path data/vehicles-risk.mp4 --confidence_threshold 0.3 --iou_threshold 0.5
```

| Paramètre | Description | Valeur par défaut |
|---|---|---|
| `source_video_path` | Chemin de la vidéo d'entrée | Obligatoire |
| `target_video_path` | Chemin de la vidéo résultat | Obligatoire |
| `confidence_threshold` | Seuil de confiance YOLO | 0.3 |
| `iou_threshold` | Seuil IoU | 0.5 |

## Module de prédiction bayésienne

Le fichier `accident_risk.py` contient le réseau bayésien construit avec pgmpy.

### Variables utilisées

| Variable | Description |
|---|---|
| TTC | Temps estimé avant une collision |
| Distance | Intervalle temporel (Headway) entre véhicules |
| Vitesse | Vitesse des véhicules |
| Trajectoire | Comportement stable ou brusque |
| Conflit | Présence d'une situation de conflit |
| Accident | Événement dont le risque est estimé |

### Structure du réseau

```text
TTC ─────────┐
             ├──> Conflit ───┐
Distance ────┘               │
                             ├──> Accident
Vitesse ─────────────────────┤
Trajectoire ─────────────────┘
```

Les tables de probabilités conditionnelles (CPD) sont définies manuellement dans cette version.

### Tester le module bayésien indépendamment

Depuis le dossier `examples/speed_estimation` :

```bash
python accident_risk.py
```

Cette commande affiche les tables de probabilités conditionnelles et exécute plusieurs scénarios synthétiques pour vérifier le comportement du réseau.

## Résultats

La vidéo de sortie contient :

- Des boîtes vertes : risque faible.
- Des boîtes orange : risque moyen.
- Des boîtes rouges : risque élevé.
- Des identifiants de suivi et des vitesses estimées.
- Une probabilité de risque affichée sur les véhicules.
- Une ligne rouge entre les véhicules présentant un risque élevé.
- Un bandeau d'alerte en cas de risque élevé.

Les alertes sont également affichées dans le terminal avec des informations telles que le TTC, le Headway et la probabilité estimée.

## Documentation complémentaire

La documentation HTML du projet est disponible ici :

[`docs/index.html`](docs/index.html)

## Technologies utilisées

- Python
- OpenCV
- YOLO11 (Ultralytics)
- ByteTrack
- Roboflow Supervision
- NumPy
- pgmpy
