"""
Tests de la logique geometrique EAR / MAR (sans camera, sans OpenCV).
"""

import pytest

from src.metrics_face import eye_aspect_ratio, mouth_aspect_ratio


# ---------------------------------------------------------------------------
# Jeux de points (convention p1..p6).
# Distance horizontale fixe a 6 unites (p1 a gauche, p4 a droite).
# ---------------------------------------------------------------------------

# OEil grand ouvert : paupieres ecartees verticalement de ~4 unites.
EYE_OPEN = [
    (0, 0),    # p1 coin externe
    (2, 2),    # p2 paupiere sup
    (4, 2),    # p3 paupiere sup
    (6, 0),    # p4 coin interne
    (4, -2),   # p5 paupiere inf
    (2, -2),   # p6 paupiere inf
]

# OEil ferme : paupieres quasiment collees.
EYE_CLOSED = [
    (0, 0),
    (2, 0.1),
    (4, 0.1),
    (6, 0),
    (4, -0.1),
    (2, -0.1),
]

# Bouche ouverte (baillement) : forte separation verticale.
MOUTH_OPEN = [
    (0, 0),
    (2, 3),
    (4, 3),
    (6, 0),
    (4, -3),
    (2, -3),
]

# Bouche fermee.
MOUTH_CLOSED = [
    (0, 0),
    (2, 0.1),
    (4, 0.1),
    (6, 0),
    (4, -0.1),
    (2, -0.1),
]


def test_ear_open_greater_than_closed():
    """L'EAR d'un oeil ouvert est nettement superieur a celui d'un oeil ferme."""
    ear_open = eye_aspect_ratio(EYE_OPEN)
    ear_closed = eye_aspect_ratio(EYE_CLOSED)
    assert ear_open > ear_closed
    assert ear_open > 0.5          # oeil ouvert -> EAR eleve
    assert ear_closed < 0.1        # oeil ferme -> EAR faible


def test_mar_open_greater_than_closed():
    """Le MAR d'une bouche ouverte est superieur a celui d'une bouche fermee."""
    mar_open = mouth_aspect_ratio(MOUTH_OPEN)
    mar_closed = mouth_aspect_ratio(MOUTH_CLOSED)
    assert mar_open > mar_closed
    assert mar_open > 0.5
    assert mar_closed < 0.1


def test_ear_degenerate_zero_distance():
    """Distance horizontale nulle (points superposes) -> 0.0, pas d'erreur."""
    degenerate = [(1, 1)] * 6      # tous les points identiques
    assert eye_aspect_ratio(degenerate) == 0.0


def test_mar_degenerate_zero_distance():
    """Idem pour le MAR : pas de division par zero."""
    degenerate = [(2, 2)] * 6
    assert mouth_aspect_ratio(degenerate) == 0.0


def test_ear_known_value():
    """Verifie le calcul exact sur EYE_OPEN.

    vert1 = ||p2-p6|| = 4, vert2 = ||p3-p5|| = 4, horiz = ||p1-p4|| = 6
    EAR = (4 + 4) / (2 * 6) = 8 / 12 = 0.6667
    """
    assert eye_aspect_ratio(EYE_OPEN) == pytest.approx(8.0 / 12.0)


def test_invalid_shape_raises():
    """Un nombre de points incorrect leve une ValueError."""
    with pytest.raises(ValueError):
        eye_aspect_ratio([(0, 0), (1, 1)])
    with pytest.raises(ValueError):
        mouth_aspect_ratio([(0, 0), (1, 1)])
