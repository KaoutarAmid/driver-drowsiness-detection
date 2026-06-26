"""
app.py
======

Application temps reel de detection de somnolence et de distraction du
conducteur (DMS) a partir de la webcam.

Pipeline :
    webcam (OpenCV) -> detection visage + landmarks (MediaPipe FaceMesh)
        -> calcul EAR / MAR -> machine d'etats -> alerte visuelle.

IMPORTANT
---------
Les imports d'OpenCV et de MediaPipe sont realises A L'INTERIEUR de main(),
afin que ce module reste importable (et la logique pure testable) meme si
ces bibliotheques ne sont pas installees.

Lancement :
    python app.py --camera 0 --ear 0.25 --frames 15 --mar 0.6
"""

from __future__ import annotations

import argparse

# Imports de la logique pure (sans dependance materielle).
from src.metrics_face import eye_aspect_ratio, mouth_aspect_ratio
from src.drowsiness_detector import DrowsinessDetector, DROWSY, YAWNING


# ---------------------------------------------------------------------------
# Indices des landmarks MediaPipe FaceMesh (468 points).
# On selectionne 6 points par oeil et 6 points pour la bouche en respectant
# l'ordre attendu par metrics_face (p1..p6).
# ---------------------------------------------------------------------------
# OEil gauche (du point de vue de l'image) : [coin, sup, sup, coin, inf, inf]
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
# OEil droit
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
# Bouche : [coin gauche, sup gauche, sup droit, coin droit, inf droit, inf gauche]
MOUTH_IDX = [61, 39, 269, 291, 405, 181]


def _landmarks_to_points(landmarks, indices, width, height):
    """Convertit des landmarks normalises MediaPipe en points pixel (x, y)."""
    return [
        (landmarks[i].x * width, landmarks[i].y * height) for i in indices
    ]


def parse_args(argv=None) -> argparse.Namespace:
    """Definit et analyse les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(
        description="Detection de somnolence et de distraction du conducteur (DMS)."
    )
    parser.add_argument(
        "--camera", type=int, default=0,
        help="Index de la webcam (defaut : 0).",
    )
    parser.add_argument(
        "--ear", type=float, default=0.25,
        help="Seuil EAR de fermeture des yeux (defaut : 0.25).",
    )
    parser.add_argument(
        "--frames", type=int, default=15,
        help="Nombre d'images consecutives yeux fermes avant alerte (defaut : 15).",
    )
    parser.add_argument(
        "--mar", type=float, default=0.6,
        help="Seuil MAR de detection de baillement (defaut : 0.6).",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    """Point d'entree de l'application temps reel."""
    # Imports lourds confines a l'execution (pas a l'import du module).
    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:  # pragma: no cover - depend du materiel
        raise SystemExit(
            "OpenCV et MediaPipe sont requis pour lancer l'application temps "
            "reel.\nInstallez-les via : pip install opencv-python mediapipe\n"
            f"Detail : {exc}"
        )

    args = parse_args(argv)

    detector = DrowsinessDetector(
        ear_threshold=args.ear,
        consec_frames=args.frames,
        mar_threshold=args.mar,
    )

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la camera {args.camera}.")

    print("Appuyez sur 'q' pour quitter.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            state = "NO_FACE"
            if results.multi_face_landmarks:
                lm = results.multi_face_landmarks[0].landmark

                left_eye = _landmarks_to_points(lm, LEFT_EYE_IDX, w, h)
                right_eye = _landmarks_to_points(lm, RIGHT_EYE_IDX, w, h)
                mouth = _landmarks_to_points(lm, MOUTH_IDX, w, h)

                # EAR moyen des deux yeux.
                ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
                mar = mouth_aspect_ratio(mouth)

                state = detector.update(ear, mar)

                cv2.putText(
                    frame, f"EAR: {ear:.2f}  MAR: {mar:.2f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                )

            # Affichage de l'etat / alerte.
            color = (0, 255, 0)
            label = state
            if state == DROWSY:
                color = (0, 0, 255)
                label = "ALERTE SOMNOLENCE !"
            elif state == YAWNING:
                color = (0, 165, 255)
                label = "BAILLEMENT DETECTE"

            cv2.putText(
                frame, label, (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2,
            )

            cv2.imshow("DMS - Driver Monitoring System", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        face_mesh.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
