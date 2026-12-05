"""Panneau d'indicateur de risque (en haut à gauche) : FAIBLE / MOYEN / ELEVE.
"""

import cv2
import numpy as np

LABELS = ("FAIBLE", "MOYEN", "ELEVE")
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)


class RiskIndicator:
    def __init__(self, fps, hold_s=(0.0, 1.0, 3.0)):
        self.fps = fps
        self.hold = [int(h * fps) for h in hold_s]
        self.level = 0
        self.probability = 0.0
        self._last_seen = 0

    def update(self, frame_index, level, probability):
        if level >= self.level:
            self.level = level
            self.probability = probability
            self._last_seen = frame_index
        elif frame_index - self._last_seen > self.hold[self.level]:
            self.level -= 1
            self.probability = probability
            self._last_seen = frame_index
        return self.level, self.probability


def draw_risk_panel(frame, level, probability, colors_bgr):
    """Dessine le panneau sur l'image"""
    h, w = frame.shape[:2]
    s = max(h / 1080, 0.45)  # tout est proportionnel à la résolution
    margin, pad, gap = int(20 * s), int(12 * s), int(8 * s)
    title_h, row_h, panel_w = int(40 * s), int(52 * s), int(300 * s)
    panel_h = 2 * pad + title_h + 3 * row_h + 2 * gap
    x0, y0 = margin, margin
    x1, y1 = min(x0 + panel_w, w), min(y0 + panel_h, h)

    # Fond sombre semi-transparent
    roi = frame[y0:y1, x0:x1]
    cv2.addWeighted(np.full_like(roi, 30), 0.65, roi, 0.35, 0, dst=roi)

    thick = max(1, int(2 * s))
    cv2.putText(frame, "RISQUE D'ACCIDENT", (x0 + pad, y0 + pad + int(24 * s)),
                FONT, 0.7 * s, WHITE, thick, cv2.LINE_AA)

    #Afficher les trois niveaux
    for i, label in enumerate(LABELS):
        top = y0 + pad + title_h + i * (row_h + gap)
        a, b = (x0 + pad, top), (x1 - pad, top + row_h)
        active = i == level
        if active:
            cv2.rectangle(frame, a, b, colors_bgr[i], -1)
        else:
            cv2.rectangle(frame, a, b, (70, 70, 70), -1)
            cv2.rectangle(frame, a, (a[0] + int(10 * s), b[1]), colors_bgr[i], -1)  # pastille
        text_color = WHITE if active else (150, 150, 150)
        baseline = top + row_h // 2 + int(10 * s)
        cv2.putText(frame, label, (a[0] + int(24 * s), baseline), FONT, 0.9 * s,
                    text_color, thick + (1 if active else 0), cv2.LINE_AA)
        if active:
            cv2.putText(frame, f"P={probability:.2f}", (b[0] - int(120 * s), baseline),
                        FONT, 0.6 * s, WHITE, thick, cv2.LINE_AA)
    return frame