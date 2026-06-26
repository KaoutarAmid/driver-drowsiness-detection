"""
drowsiness_detector.py
======================

Machine d'etats (logique pure) pour la detection de somnolence et de
baillement a partir des metriques EAR / MAR.

Aucune dependance camera / OpenCV / MediaPipe : ce module est entierement
testable hors ligne.

Principe
--------
- Si l'EAR reste sous le seuil `ear_threshold` pendant au moins
  `consec_frames` images consecutives -> etat DROWSY (yeux fermes trop
  longtemps).
- Si le MAR depasse `mar_threshold` -> etat YAWNING (baillement).
- Sinon -> etat AWAKE.

Priorite : la somnolence (yeux fermes prolonges) est consideree comme
l'alerte la plus critique et prime sur le baillement.
"""

from __future__ import annotations

# Etats possibles de la machine
AWAKE = "AWAKE"
DROWSY = "DROWSY"
YAWNING = "YAWNING"


class DrowsinessDetector:
    """
    Detecteur de somnolence base sur une machine d'etats simple.

    Parametres
    ----------
    ear_threshold : float
        Seuil de fermeture des yeux. En dessous, l'oeil est considere ferme.
    consec_frames : int
        Nombre d'images consecutives a yeux fermes avant de declencher
        l'alerte DROWSY.
    mar_threshold : float
        Seuil d'ouverture de la bouche au-dela duquel on detecte un
        baillement (YAWNING).
    """

    def __init__(
        self,
        ear_threshold: float = 0.25,
        consec_frames: int = 15,
        mar_threshold: float = 0.6,
    ) -> None:
        if consec_frames < 1:
            raise ValueError("consec_frames doit etre >= 1.")

        self.ear_threshold = float(ear_threshold)
        self.consec_frames = int(consec_frames)
        self.mar_threshold = float(mar_threshold)

        # Compteur d'images consecutives a yeux fermes.
        self.closed_counter = 0
        # Dernier etat calcule.
        self.state = AWAKE

    def reset(self) -> None:
        """Reinitialise le compteur et l'etat."""
        self.closed_counter = 0
        self.state = AWAKE

    def update(self, ear: float, mar: float) -> str:
        """
        Met a jour la machine d'etats avec une nouvelle mesure.

        Parametres
        ----------
        ear : float
            Eye Aspect Ratio courant.
        mar : float
            Mouth Aspect Ratio courant.

        Retourne
        --------
        str
            L'etat courant : AWAKE, DROWSY ou YAWNING.
        """
        # 1) Suivi des yeux fermes
        if ear < self.ear_threshold:
            self.closed_counter += 1
        else:
            # Les yeux sont rouverts -> on remet le compteur a zero.
            self.closed_counter = 0

        # 2) Decision (la somnolence est prioritaire)
        if self.closed_counter >= self.consec_frames:
            self.state = DROWSY
        elif mar > self.mar_threshold:
            self.state = YAWNING
        else:
            self.state = AWAKE

        return self.state

    @property
    def is_alert(self) -> bool:
        """True si une alerte doit etre levee (somnolence ou baillement)."""
        return self.state in (DROWSY, YAWNING)
