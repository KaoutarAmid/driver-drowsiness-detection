# Detection de Somnolence et de Distraction du Conducteur (DMS)

> Systeme de surveillance du conducteur (Driver Monitoring System) par vision par ordinateur : detection de la fermeture des yeux (Eye Aspect Ratio) et du baillement (Mouth Aspect Ratio) a partir des points caracteristiques du visage, avec declenchement d'une alerte. Pertinent pour les systemes ADAS.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-CV-green.svg)
![MediaPipe](https://img.shields.io/badge/MediaPipe-FaceMesh-orange.svg)
![NumPy](https://img.shields.io/badge/NumPy-scientifique-013243.svg)
![Tests](https://img.shields.io/badge/tests-pytest-brightgreen.svg)
![Licence](https://img.shields.io/badge/licence-MIT-yellow.svg)

---

## Technologies

- **Python 3.8+**
- **OpenCV** — capture et affichage du flux video webcam
- **MediaPipe / dlib** — detection du visage et extraction des points caracteristiques (landmarks)
- **NumPy** — calculs geometriques (distances euclidiennes, ratios)
- **pytest** — tests unitaires de la logique

---

## Objectif

La somnolence et la distraction au volant sont parmi les premieres causes
d'accidents de la route. Ce projet implemente un **systeme de surveillance du
conducteur (DMS)** capable de detecter, en temps reel et a partir d'une simple
webcam :

- la **fermeture prolongee des yeux** (signe de somnolence / micro-sommeil) ;
- le **baillement** (signe de fatigue) ;

puis de **lever une alerte** pour reveiller / avertir le conducteur. Cette
brique est directement transposable dans un contexte **ADAS** (Advanced Driver
Assistance Systems).

---

## Principe

Le systeme repose sur deux metriques geometriques calculees a partir des
points caracteristiques du visage.

### EAR — Eye Aspect Ratio (ouverture de l'oeil)

L'EAR mesure le rapport entre les distances verticales et la distance
horizontale de l'oeil. A partir de 6 points (p1..p6) :

```
EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
```

- Oeil **ouvert** -> EAR **eleve**.
- Oeil **ferme** -> EAR **faible**.

On definit un **seuil de fermeture** (`ear_threshold`, par defaut 0.25). En
dessous de ce seuil, l'oeil est considere ferme.

### MAR — Mouth Aspect Ratio (baillement)

Meme principe applique a la bouche :

```
MAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
```

- Bouche grande ouverte (baillement) -> MAR **eleve**.
- Au-dela d'un **seuil** (`mar_threshold`, par defaut 0.6) -> baillement detecte.

### Regle d'alerte

> Une alerte de **somnolence** est levee si les yeux restent fermes
> (EAR < seuil) pendant **au moins N images consecutives** (`consec_frames`).
> Un **baillement** est signale si le MAR depasse son seuil.
> La somnolence est prioritaire sur le baillement.

---

## Architecture

```
   Webcam (OpenCV)
        |
        v
  Detection du visage + landmarks (MediaPipe FaceMesh / dlib)
        |
        v
  Calcul EAR (yeux) et MAR (bouche)   -- src/metrics_face.py
        |
        v
  Machine d'etats de somnolence       -- src/drowsiness_detector.py
        |
        v
  Etat : AWAKE / DROWSY / YAWNING  -> Alerte visuelle / sonore
```

La **logique metier** (calcul EAR/MAR et machine d'etats) est volontairement
separee de la couche materielle (camera, vision). Elle est **pure Python /
NumPy**, donc entierement testable **sans camera ni OpenCV/MediaPipe**.

---

## Fonctionnalites

- Calcul de l'EAR et du MAR a partir de points 2D (NumPy pur).
- Machine d'etats robuste : `AWAKE`, `DROWSY`, `YAWNING`.
- Compteur d'images consecutives a yeux fermes (anti faux positifs : un
  simple clignement ne declenche pas l'alerte).
- Gestion des cas degeneres (division par zero evitee).
- Application temps reel webcam (OpenCV + MediaPipe FaceMesh) avec affichage
  des metriques et de l'alerte.
- Parametres configurables en ligne de commande (seuils, nombre d'images).
- Suite de tests `pytest` qui s'execute **sans materiel**.

---

## Installation

```bash
# 1. Cloner le depot
git clone https://github.com/KaoutarAmid/driver-drowsiness-detection.git
cd driver-drowsiness-detection

# 2. (Optionnel) Creer un environnement virtuel
python -m venv .venv
source .venv/bin/activate     # Windows : .venv\Scripts\activate

# 3. Installer les dependances de base (logique + tests)
pip install numpy pytest

# 4. Pour l'application temps reel uniquement :
pip install opencv-python mediapipe
```

---

## Utilisation (webcam)

```bash
# Lancement avec les parametres par defaut (camera 0)
python app.py

# Personnalisation des seuils
python app.py --camera 0 --ear 0.25 --frames 15 --mar 0.6
```

Arguments disponibles :

| Argument    | Defaut | Description                                            |
|-------------|--------|--------------------------------------------------------|
| `--camera`  | `0`    | Index de la webcam.                                    |
| `--ear`     | `0.25` | Seuil EAR de fermeture des yeux.                       |
| `--frames`  | `15`   | Images consecutives yeux fermes avant alerte DROWSY.   |
| `--mar`     | `0.6`  | Seuil MAR de detection du baillement.                  |

Appuyez sur **`q`** pour quitter.

---

## Tests

La logique EAR/MAR et la machine d'etats sont couvertes par des tests
unitaires qui s'executent **sans camera, sans OpenCV, sans MediaPipe/dlib** :

```bash
pip install numpy pytest
python -m pytest tests/ -q
```

Les tests verifient notamment :

- EAR d'un oeil ouvert >> EAR d'un oeil ferme ;
- MAR d'une bouche ouverte >> MAR d'une bouche fermee ;
- gestion des cas degeneres (distance nulle) ;
- declenchement de `DROWSY` apres N images yeux fermes ;
- reinitialisation a la reouverture des yeux ;
- detection de `YAWNING` quand le MAR est eleve ;
- maintien de `AWAKE` en conditions normales.

---

## Structure du projet

```
driver-drowsiness-detection/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── app.py                          # Application temps reel webcam (OpenCV + MediaPipe)
├── src/
│   ├── __init__.py
│   ├── metrics_face.py             # Calcul EAR / MAR (NumPy pur)
│   └── drowsiness_detector.py      # Machine d'etats de somnolence (logique pure)
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── test_metrics_face.py        # Tests EAR / MAR
    └── test_drowsiness_detector.py # Tests de la machine d'etats
```

---

## Ameliorations futures

- **Integration embarquee** : portage sur cible embarquee (Raspberry Pi,
  NVIDIA Jetson) pour un deploiement reel dans le vehicule.
- **Vision infrarouge / nuit** : ajout d'une camera IR pour fonctionner de
  nuit et avec lunettes de soleil.
- **Detection de distraction** : suivi de la direction du regard et de
  l'orientation de la tete (telephone, regard hors route).
- **Calibration automatique** des seuils par conducteur.
- **Alerte sonore** progressive et journalisation des evenements.
- **Fusion multi-capteurs** (volant, accelerometre) pour fiabiliser la
  detection.

---

## Auteur

**Kaoutar Amid**

- LinkedIn : [https://www.linkedin.com/in/kaoutar-amid/](https://www.linkedin.com/in/kaoutar-amid/)
- GitHub : [https://github.com/KaoutarAmid](https://github.com/KaoutarAmid)

---

## Licence

Ce projet est distribue sous licence **MIT**. Voir le fichier [LICENSE](LICENSE)
pour plus de details.
