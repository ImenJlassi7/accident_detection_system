from collections import defaultdict, deque

import cv2
import numpy as np
from trackers import ByteTrackTracker
from ultralytics import YOLO
import supervision as sv

from accident_risk import RISK_LEVELS, assess_frame
from calibration import load_calibration
from risk_display import RiskIndicator, draw_risk_panel


# CONFIGURATION
MODEL_NAME = "yolo11n.pt"

# Résolution utilisée par YOLO
IMAGE_SIZE = 640

# Couleurs par niveau de risque : faible, moyen, élevé
RISK_PALETTE = sv.ColorPalette.from_hex(["#2ecc71", "#f39c12", "#e74c3c"])

# Délai minimum entre deux alertes console pour la même paire (secondes)
ALERT_COOLDOWN_S = 1.0

# Durée d'affichage du bandeau d'alerte (et du niveau ELEVE) après la dernière détection
ALERT_BANNER_HOLD_S = 3.0


# TRANSFORMATION PERSPECTIVE
class ViewTransformer:

    def __init__(self, source, target):

        source = source.astype(np.float32)
        target = target.astype(np.float32)

        self.m = cv2.getPerspectiveTransform(source, target)

    def transform_points(self, points):

        if points.size == 0:
            return points

        reshaped_points = points.reshape(-1, 1, 2).astype(np.float32)

        transformed_points = cv2.perspectiveTransform(
            reshaped_points, self.m
        )

        return transformed_points.reshape(-1, 2)


# PROGRAMME PRINCIPAL
def main(
    source_video_path: str,
    target_video_path: str,
    confidence_threshold: float = 0.3,
    iou_threshold: float = 0.5,
    calibration_path: str | None = None,
    show_zone: bool = False,
):

    print("Chargement de la vidéo...")

    video_info = sv.VideoInfo.from_video_path(
        video_path=source_video_path
    )

    print("Résolution :", video_info.resolution_wh)
    print("FPS :", video_info.fps)

    # Chargement du modèle léger
    print("Chargement du modèle YOLO11n...")

    model = YOLO(MODEL_NAME)

    # ByteTrack
    byte_track = ByteTrackTracker(
        frame_rate=video_info.fps,
        track_activation_threshold=confidence_threshold
    )

    # Annotations
    thickness = sv.calculate_optimal_line_thickness(
        resolution_wh=video_info.resolution_wh
    )

    text_scale = sv.calculate_optimal_text_scale(
        resolution_wh=video_info.resolution_wh
    )

    box_annotator = sv.BoxAnnotator(
        color=RISK_PALETTE,
        thickness=thickness
    )

    label_annotator = sv.LabelAnnotator(
        color=RISK_PALETTE,
        text_scale=text_scale,
        text_thickness=thickness,
        text_position=sv.Position.BOTTOM_CENTER
    )

    trace_annotator = sv.TraceAnnotator(
        thickness=thickness,
        trace_length=int(video_info.fps * 2),
        position=sv.Position.BOTTOM_CENTER
    )

    frame_generator = sv.get_video_frames_generator(
        source_path=source_video_path
    )

    # Calibration (zone au sol + dimensions réelles en mètres)
    source, target, approximate = load_calibration(
        calibration_path, video_info.resolution_wh
    )

    polygon_zone = sv.PolygonZone(polygon=source.astype(int))

    view_transformer = ViewTransformer(source=source, target=target)

    # Historique des positions (frame, x, y) sur ~1 s
    coordinates = defaultdict(
        lambda: deque(maxlen=int(video_info.fps))
    )

    # Dernière alerte console par paire (anti-répétition)
    last_alert = {}

    # Bandeau d'alerte persistant : (texte, frame d'expiration)
    banner = None

    # Niveau de risque global affiché en haut à gauche (avec temporisation)
    indicator = RiskIndicator(
        video_info.fps, hold_s=(0.0, 1.0, ALERT_BANNER_HOLD_S)
    )
    risk_colors_bgr = [RISK_PALETTE.by_idx(i).as_bgr() for i in range(3)]

    # Enregistrement vidéo
    with sv.VideoSink(
        target_video_path,
        video_info
    ) as sink:

        window = sv.ImageWindow("Accident Risk Prediction")

        print("Début du traitement...")

        for frame_index, frame in enumerate(frame_generator):

            # Détection YOLO avec résolution réduite
            result = model.predict(
                frame,
                imgsz=IMAGE_SIZE,
                conf=confidence_threshold,
                iou=iou_threshold,
                verbose=False
            )[0]

            # Conversion des détections
            detections = sv.Detections.from_ultralytics(result)

            # Filtrage des véhicules dans la zone calibrée
            # (hors zone, les mètres sont faux et créeraient de fausses alertes)
            detections = detections[
                polygon_zone.trigger(detections)
            ]

            # Suivi des véhicules
            detections = byte_track.update(detections)

            detections = detections[
                detections.tracker_id != -1
            ]

            # Position du centre inférieur des véhicules
            points = detections.get_anchors_coordinates(
                anchor=sv.Position.BOTTOM_CENTER
            )

            # convertis ces positions de pixels vers le plan réel calibré, exprimé en mètres.
            points = view_transformer.transform_points(
                points=points
            )

            # Enregistrer les positions (mètres, vue de dessus)
            for tracker_id, (x, y) in zip(
                detections.tracker_id,
                points,
                strict=True
            ):

                coordinates[tracker_id].append(
                    (frame_index, x, y)
                )

            # Cinématique, TTC, réseau bayésien -> risque par véhicule
            kin, vehicle_risk, pairs = assess_frame(
                {tid: coordinates[tid] for tid in detections.tracker_id},
                video_info.fps
            )

            labels = []
            risk_index = []

            for tracker_id in detections.tracker_id:

                level, probability = vehicle_risk.get(tracker_id, (0, 0.0))
                risk_index.append(level)

                if tracker_id not in kin:
                    labels.append(f"#{tracker_id}")
                    continue

                labels.append(
                    f"#{tracker_id} {int(kin[tracker_id]['speed_kmh'])} km/h"
                    f" P={probability:.2f}"
                )

            risk_index = np.array(risk_index, dtype=int)

            # Alertes : paires à risque élevé
            danger = [p for p in pairs if p["level"] == 2]

            for pair in danger:

                ids = pair["ids"]

                if frame_index - last_alert.get(ids, -np.inf) < ALERT_COOLDOWN_S * video_info.fps:
                    continue

                last_alert[ids] = frame_index

                print(
                    f"[ALERTE] t={frame_index / video_info.fps:.1f}s"
                    f" frame={frame_index} #{ids[0]}<->#{ids[1]}"
                    f" P={pair['probability']:.2f}"
                    f" {pair['kind']} TTC={pair['ttc']:.1f}s"
                    f" closing={pair['closing_kmh']:.0f}km/h"
                    f" risque={RISK_LEVELS[pair['level']]}"
                )

            # Dessiner les annotations dans la video
            annotated_frame = frame.copy()

            if show_zone:
                annotated_frame = sv.draw_polygon(
                    annotated_frame, source.astype(int), sv.Color.WHITE, thickness=2
                )

            annotated_frame = trace_annotator.annotate(
                scene=annotated_frame,
                detections=detections
            )

            annotated_frame = box_annotator.annotate(
                scene=annotated_frame,
                detections=detections,
                custom_color_lookup=risk_index
            )

            annotated_frame = label_annotator.annotate(
                scene=annotated_frame,
                detections=detections,
                labels=labels,
                custom_color_lookup=risk_index
            )

            # Ligne rouge entre véhicules en danger
            anchors = dict(zip(
                detections.tracker_id,
                detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            ))

            for pair in danger:
                a, b = (anchors[i] for i in pair["ids"])
                annotated_frame = sv.draw_line(
                    annotated_frame,
                    sv.Point(*a), sv.Point(*b),
                    color=RISK_PALETTE.by_idx(2),
                    thickness=thickness * 2
                )

            # Bandeau d'alerte (niveau ELEVE), maintenu ALERT_BANNER_HOLD_S après la dernière détection
            if danger:
                worst = danger[0]
                a, b = worst["ids"]
                if worst["kind"] == "collision":
                    text = f"ACCIDENT DETECTEE #{a}-#{b} P={worst['probability']:.2f}"
                else:
                    text = (
                        f"ACCIDENT futur #{a}-#{b} dans {worst['ttc']:.1f}s"
                        f" P={worst['probability']:.2f}"
                    )
                banner = (
                    text,
                    frame_index + int(ALERT_BANNER_HOLD_S * video_info.fps),
                )

            if banner is not None and frame_index <= banner[1]:
                # ASCII : la police Hershey d'OpenCV ne gère pas les accents
                annotated_frame = sv.draw_text(
                    annotated_frame,
                    banner[0],
                    text_anchor=sv.Point(video_info.resolution_wh[0] // 2, int(80 * text_scale)),
                    text_color=sv.Color.WHITE,
                    text_scale=text_scale * 1.5,
                    text_thickness=thickness,
                    background_color=RISK_PALETTE.by_idx(2)
                )
            else:
                banner = None

            # Panneau globale de risque
            frame_level, frame_prob = (
                (pairs[0]["level"], pairs[0]["probability"]) if pairs else (0, 0.0)
            )
            shown_level, shown_prob = indicator.update(
                frame_index, frame_level, frame_prob
            )
            annotated_frame = draw_risk_panel(
                annotated_frame, shown_level, shown_prob, risk_colors_bgr
            )

            # Sauvegarder la vidéo
            sink.write_frame(annotated_frame)

            # Afficher la vidéo
            window.show(annotated_frame)

            key = window.wait_key(1)

            if not window.is_open or key == "q":
                break

            # Afficher la progression
            if frame_index % 100 == 0:

                print(
                    f"Frames traitées : {frame_index}"
                )

        window.close()

    print("Traitement terminé !")
    print("Vidéo enregistrée :", target_video_path)


# EXECUTION
if __name__ == "__main__":

    from jsonargparse import auto_cli, set_parsing_settings

    set_parsing_settings(
        parse_optionals_as_positionals=True
    )

    auto_cli(
        main,
        as_positional=False
    )