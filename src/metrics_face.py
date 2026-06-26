"""
metrics_face.py
===============

Calcul des metriques faciales utilisees par le systeme de detection de
somnolence (DMS - Driver Monitoring System) :

- EAR (Eye Aspect Ratio)   : ratio d'ouverture de l'oeil.
- MAR (Mouth Aspect Ratio) : ratio d'ouverture de la bouche (baillement).

Ce module est volontairement PUR (NumPy uniquement). Il ne depend ni de la
camera, ni d'OpenCV, ni de MediaPipe / dlib. Il peut donc etre teste sans
materiel.

------------------------------------------------------------------------------
Convention des indices de points (landmarks)
------------------------------------------------------------------------------

EAR - 6 points par oeil, ordonnes comme suit (convention dlib 68 points) :

        p2      p3
         *      *
    p1 *          * p4
         *      *
        p6      p5

    eye_points[0] -> p1 : coin externe (gauche horizontal)
    eye_points[1] -> p2 : paupiere superieure (cote externe)
    eye_points[2] -> p3 : paupiere superieure (cote interne)
    eye_points[3] -> p4 : coin interne (droite horizontal)
    eye_points[4] -> p5 : paupiere inferieure (cote interne)
    eye_points[5] -> p6 : paupiere inferieure (cote externe)

    Formule :
        EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)

MAR - 6 points pour la bouche (memes conventions, distances verticales /
horizontale) :

    mouth_points[0] -> coin gauche de la bouche
    mouth_points[1] -> levre superieure (gauche)
    mouth_points[2] -> levre superieure (droite)
    mouth_points[3] -> coin droit de la bouche
    mouth_points[4] -> levre inferieure (droite)
    mouth_points[5] -> levre inferieure (gauche)

    Formule :
        MAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
"""

from __future__ import annotations

import numpy as np

# Valeur retournee lorsque la distance horizontale est nulle (points
# degeneres / superposes). On evite ainsi une division par zero.
_DEGENERATE_VALUE = 0.0


def _euclidean(point_a, point_b) -> float:
    """Distance euclidienne entre deux points 2D."""
    a = np.asarray(point_a, dtype=float)
    b = np.asarray(point_b, dtype=float)
    return float(np.linalg.norm(a - b))


def eye_aspect_ratio(eye_points) -> float:
    """
    Calcule l'Eye Aspect Ratio (EAR) a partir de 6 points 2D.

    Parametres
    ----------
    eye_points : sequence de 6 coordonnees (x, y).
        Ordre attendu : p1..p6 (voir convention en tete de module).

    Retourne
    --------
    float
        EAR (>= 0). Eleve quand l'oeil est ouvert, proche de 0 quand ferme.
        Retourne 0.0 si la distance horizontale est nulle (cas degenere).
    """
    pts = np.asarray(eye_points, dtype=float)
    if pts.shape != (6, 2):
        raise ValueError(
            "eye_points doit contenir exactement 6 points (x, y), "
            f"recu une forme {pts.shape}."
        )

    # Distances verticales (paupiere superieure -> inferieure)
    vertical_1 = _euclidean(pts[1], pts[5])  # p2 - p6
    vertical_2 = _euclidean(pts[2], pts[4])  # p3 - p5

    # Distance horizontale (coin externe -> coin interne)
    horizontal = _euclidean(pts[0], pts[3])  # p1 - p4

    if horizontal == 0.0:
        return _DEGENERATE_VALUE

    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def mouth_aspect_ratio(mouth_points) -> float:
    """
    Calcule le Mouth Aspect Ratio (MAR) a partir de 6 points 2D.

    Parametres
    ----------
    mouth_points : sequence de 6 coordonnees (x, y).
        Ordre attendu : voir convention en tete de module.

    Retourne
    --------
    float
        MAR (>= 0). Eleve quand la bouche est grande ouverte (baillement),
        proche de 0 quand fermee. Retourne 0.0 si la distance horizontale
        est nulle (cas degenere).
    """
    pts = np.asarray(mouth_points, dtype=float)
    if pts.shape != (6, 2):
        raise ValueError(
            "mouth_points doit contenir exactement 6 points (x, y), "
            f"recu une forme {pts.shape}."
        )

    vertical_1 = _euclidean(pts[1], pts[5])
    vertical_2 = _euclidean(pts[2], pts[4])
    horizontal = _euclidean(pts[0], pts[3])

    if horizontal == 0.0:
        return _DEGENERATE_VALUE

    return (vertical_1 + vertical_2) / (2.0 * horizontal)
