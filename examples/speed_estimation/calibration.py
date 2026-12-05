import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

DEFAULT_WIDTH_M = 12.0  # largeur supposée de la zone (sans calibration)
DEFAULT_LENGTH_M = 60.0  # longueur supposée de la zone (sans calibration)


def default_calibration(resolution_wh):
    """Trapèze générique (route vue de derrière/devant). Vitesses APPROXIMATIVES."""
    w, h = resolution_wh
    return {
        "source": [
            [0.35 * w, 0.45 * h],
            [0.65 * w, 0.45 * h],
            [0.95 * w, 0.98 * h],
            [0.05 * w, 0.98 * h],
        ],
        "width_m": DEFAULT_WIDTH_M,
        "length_m": DEFAULT_LENGTH_M,
        "approximate": True,
    }


def load_calibration(path, resolution_wh):
    """Retourne (source, target, approximate) prêts pour ViewTransformer."""
    if path is None:
        print(
            "[ATTENTION] Pas de calibration : zone par défaut, vitesses/TTC approximatifs.\n"
            "            Lancez `python calibration.py --video ...` pour calibrer."
        )
        calib = default_calibration(resolution_wh)
    else:
        calib = json.loads(Path(path).read_text())
        calib.setdefault("approximate", False)
    source = np.array(calib["source"], dtype=np.float32)
    w, l = float(calib["width_m"]), float(calib["length_m"])
    # x = axe transversal (largeur), y = axe de la route (longueur), en mètres
    target = np.array([[0, 0], [w, 0], [w, l], [0, l]], dtype=np.float32)
    return source, target, calib["approximate"]


def calibrate(video_path, width_m, length_m, output):
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit(f"Impossible de lire la vidéo : {video_path}")

    h, w = frame.shape[:2]
    scale = min(1.0, 1280 / w, 720 / h)  # adapter la taille de la fenêtre
    shown = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame.copy() #Si l'image est trop grande, elle est réduite pour l'affichage.
    points = []

    def redraw():
        img = shown.copy()
        for i, (x, y) in enumerate(points):
            #Elle dessine un cercle rouge à chaque point.
            cv2.circle(img, (x, y), 6, (0, 0, 255), -1)
            #Elle affiche le numéro du point : 1, 2, 3 ou 4.
            cv2.putText(img, str(i + 1), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        if len(points) > 1:
            #Elle relie les points par des lignes vertes.
            cv2.polylines(img, [np.array(points)], len(points) == 4, (0, 255, 0), 2)
        msg = "Clic %d/4" % (len(points) + 1) if len(points) < 4 else "s/Entree = enregistrer, r = reset"
        cv2.putText(img, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.imshow("Calibration", img)

    #récupérer les clics
    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))
            redraw()

    #créer la fenêtre
    cv2.namedWindow("Calibration")
    cv2.setMouseCallback("Calibration", on_mouse)
    redraw()

    #gérer les touches du clavier
    while True:
        key = cv2.waitKey(50) & 0xFF
        if key == ord("r"):
            points.clear()
            redraw()
        elif key in (ord("s"), 13) and len(points) == 4:
            break
        elif key == ord("q"):
            cv2.destroyAllWindows()
            sys.exit("Annulé.")
    cv2.destroyAllWindows()

    #remettre les points à l'échelle originale
    source = [[x / scale, y / scale] for x, y in points]
    #enregistrer le fichier JSON
    Path(output).write_text(
        json.dumps({"source": source, "width_m": width_m, "length_m": length_m}, indent=2)
    )
    print(f"Calibration enregistrée : {output}")


if __name__ == "__main__":
    #Crée un outil pour lire les paramètres du terminal.
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--width_m", type=float, required=True, help="largeur réelle du rectangle (m)")
    p.add_argument("--length_m", type=float, required=True, help="longueur réelle du rectangle (m)")
    p.add_argument("--output", default=None)
    a = p.parse_args()
    calibrate(a.video, a.width_m, a.length_m, a.output or str(Path(a.video).with_suffix(".calib.json")))