"""
Tests de la machine d'etats DrowsinessDetector (logique pure).
"""

import pytest

from src.drowsiness_detector import DrowsinessDetector, AWAKE, DROWSY, YAWNING


@pytest.fixture
def detector():
    """Detecteur avec des seuils connus pour les tests."""
    return DrowsinessDetector(ear_threshold=0.25, consec_frames=5, mar_threshold=0.6)


def test_normal_stays_awake(detector):
    """EAR au-dessus du seuil et MAR bas -> reste AWAKE."""
    for _ in range(10):
        state = detector.update(ear=0.35, mar=0.2)
        assert state == AWAKE
    assert not detector.is_alert


def test_eyes_closed_triggers_drowsy(detector):
    """EAR sous le seuil pendant >= consec_frames -> DROWSY."""
    # Les 4 premieres images ne doivent pas encore declencher l'alerte.
    for _ in range(detector.consec_frames - 1):
        assert detector.update(ear=0.10, mar=0.2) == AWAKE

    # La 5e image consecutive declenche DROWSY.
    assert detector.update(ear=0.10, mar=0.2) == DROWSY
    assert detector.is_alert


def test_recovery_resets_state(detector):
    """Apres une alerte, rouvrir les yeux reinitialise vers AWAKE."""
    for _ in range(detector.consec_frames):
        detector.update(ear=0.10, mar=0.2)
    assert detector.state == DROWSY

    # Yeux rouverts : le compteur retombe et l'etat redevient AWAKE.
    assert detector.update(ear=0.40, mar=0.2) == AWAKE
    assert detector.closed_counter == 0
    assert not detector.is_alert


def test_yawning_triggered_by_high_mar(detector):
    """MAR au-dessus du seuil (yeux ouverts) -> YAWNING."""
    assert detector.update(ear=0.35, mar=0.8) == YAWNING
    assert detector.is_alert


def test_drowsy_has_priority_over_yawning(detector):
    """Si les yeux sont fermes trop longtemps ET MAR eleve -> DROWSY prime."""
    for _ in range(detector.consec_frames):
        state = detector.update(ear=0.10, mar=0.9)
    assert state == DROWSY


def test_reset_method(detector):
    """reset() remet compteur et etat a zero."""
    for _ in range(detector.consec_frames):
        detector.update(ear=0.10, mar=0.2)
    detector.reset()
    assert detector.closed_counter == 0
    assert detector.state == AWAKE


def test_invalid_consec_frames():
    """consec_frames < 1 leve une ValueError."""
    with pytest.raises(ValueError):
        DrowsinessDetector(consec_frames=0)
