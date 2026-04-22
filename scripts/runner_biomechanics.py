from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks.python import vision

from biomechanics_common import (
    SEGMENTS,
    Point,
    add_segment_rotation_speeds,
    angle_degrees,
    average_points,
    build_frame_metrics_record,
    distance,
    infer_facing_direction,
    interpolate_point,
    postprocess_frame_metrics,
)


MODEL_VARIANT_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
}


POSE_LANDMARKS = vision.PoseLandmark

LANDMARK_NAME_MAP = {
    "nose": POSE_LANDMARKS.NOSE,
    "left_eye": POSE_LANDMARKS.LEFT_EYE,
    "right_eye": POSE_LANDMARKS.RIGHT_EYE,
    "left_ear": POSE_LANDMARKS.LEFT_EAR,
    "right_ear": POSE_LANDMARKS.RIGHT_EAR,
    "left_shoulder": POSE_LANDMARKS.LEFT_SHOULDER,
    "right_shoulder": POSE_LANDMARKS.RIGHT_SHOULDER,
    "left_elbow": POSE_LANDMARKS.LEFT_ELBOW,
    "right_elbow": POSE_LANDMARKS.RIGHT_ELBOW,
    "left_wrist": POSE_LANDMARKS.LEFT_WRIST,
    "right_wrist": POSE_LANDMARKS.RIGHT_WRIST,
    "left_thumb": POSE_LANDMARKS.LEFT_THUMB,
    "right_thumb": POSE_LANDMARKS.RIGHT_THUMB,
    "left_index": POSE_LANDMARKS.LEFT_INDEX,
    "right_index": POSE_LANDMARKS.RIGHT_INDEX,
    "left_pinky": POSE_LANDMARKS.LEFT_PINKY,
    "right_pinky": POSE_LANDMARKS.RIGHT_PINKY,
    "left_hip": POSE_LANDMARKS.LEFT_HIP,
    "right_hip": POSE_LANDMARKS.RIGHT_HIP,
    "left_knee": POSE_LANDMARKS.LEFT_KNEE,
    "right_knee": POSE_LANDMARKS.RIGHT_KNEE,
    "left_ankle": POSE_LANDMARKS.LEFT_ANKLE,
    "right_ankle": POSE_LANDMARKS.RIGHT_ANKLE,
    "left_heel": POSE_LANDMARKS.LEFT_HEEL,
    "right_heel": POSE_LANDMARKS.RIGHT_HEEL,
    "left_toe": POSE_LANDMARKS.LEFT_FOOT_INDEX,
    "right_toe": POSE_LANDMARKS.RIGHT_FOOT_INDEX,
}


PREVIEW_CONNECTIONS = [
    ("nose", "left_eye"),
    ("nose", "right_eye"),
    ("left_eye", "left_ear"),
    ("right_eye", "right_ear"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("left_wrist", "left_hand"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("right_wrist", "right_hand"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("left_ankle", "left_heel"),
    ("left_ankle", "left_toe"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    ("right_ankle", "right_heel"),
    ("right_ankle", "right_toe"),
    ("mid_shoulder", "mid_hip"),
    ("mid_shoulder", "head_top"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze a running video with MediaPipe Pose Landmarker and export "
            "frame-level biomechanics for the browser-based reviewer."
        )
    )
    parser.add_argument(
        "video",
        type=Path,
        nargs="?",
        default=None,
        help="Path to the input running video",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for CSV outputs",
    )
    parser.add_argument(
        "--model-variant",
        choices=sorted(MODEL_VARIANT_URLS),
        default="full",
        help="Official MediaPipe Pose Landmarker model variant to download and use",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Optional explicit path to a Pose Landmarker .task model",
    )
    parser.add_argument(
        "--person-height-cm",
        type=float,
        default=None,
        help=(
            "Optional runner height in centimeters. If provided, translational and length "
            "metrics are also exported in centimeters."
        ),
    )
    parser.add_argument(
        "--min-keypoint-confidence",
        type=float,
        default=0.35,
        help="Minimum visibility/presence confidence for required landmarks",
    )
    parser.add_argument(
        "--mask-threshold",
        type=float,
        default=0.35,
        help="Threshold applied to the MediaPipe segmentation mask before extracting a contour",
    )
    parser.add_argument(
        "--write-preview-video",
        action="store_true",
        help="Also export a preview video showing the original video plus overlay mask/stick model",
    )
    return parser.parse_args()


def choose_video_file() -> Optional[Path]:
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return None

    root = tk.Tk()
    root.withdraw()
    root.update()
    selected = filedialog.askopenfilename(
        title="Select a running video",
        filetypes=[
            ("Video files", "*.mp4 *.mov *.avi *.mkv"),
            ("All files", "*.*"),
        ],
        initialdir=str(Path.cwd() / "videos"),
    )
    root.destroy()
    return Path(selected) if selected else None


def resolve_input_video(video_arg: Optional[Path]) -> Path:
    if video_arg is not None:
        return video_arg

    selected_video = choose_video_file()
    if selected_video is not None:
        return selected_video

    videos_dir = Path.cwd() / "videos"
    if videos_dir.exists():
        candidates = sorted(
            path
            for path in videos_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}
        )
        if len(candidates) == 1:
            return candidates[0]
        if candidates:
            raise FileNotFoundError(
                "No video argument was provided. Run the script with a video path or select one "
                "from the file dialog."
            )

    raise FileNotFoundError(
        "No input video provided. Run the script with a video path or use the file dialog."
    )


def resolve_model_path(model_variant: str, explicit_model_path: Optional[Path]) -> Path:
    if explicit_model_path is not None:
        if not explicit_model_path.exists():
            raise FileNotFoundError(f"MediaPipe model not found: {explicit_model_path}")
        return explicit_model_path

    models_dir = Path.cwd() / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"pose_landmarker_{model_variant}.task"
    if model_path.exists():
        return model_path

    model_url = MODEL_VARIANT_URLS[model_variant]
    print(f"Downloading MediaPipe model: {model_url}")
    urlretrieve(model_url, model_path)
    return model_path


def normalized_point_to_pixels(landmark, frame_width: int, frame_height: int) -> Point:
    x_value = min(max(float(landmark.x), 0.0), 1.0) * frame_width
    y_value = min(max(float(landmark.y), 0.0), 1.0) * frame_height
    return x_value, y_value


def landmark_confidence(landmark) -> float:
    return float(min(getattr(landmark, "visibility", 0.0), getattr(landmark, "presence", 0.0)))


def average_available_points(
    keyed_points: Sequence[Tuple[Point, float]],
    fallback: Point,
) -> Tuple[Point, float]:
    valid_points = [point for point, confidence in keyed_points if confidence > 0.0]
    if not valid_points:
        return fallback, 0.0

    confidences = [confidence for _, confidence in keyed_points if confidence > 0.0]
    return average_points(*valid_points), float(sum(confidences) / len(confidences))


def build_head_top(face_center: Point, mid_shoulder: Point) -> Point:
    head_vector = np.array(face_center, dtype=np.float64) - np.array(mid_shoulder, dtype=np.float64)
    if float(np.linalg.norm(head_vector)) <= 1e-6:
        return face_center
    return tuple((np.array(face_center, dtype=np.float64) + 0.45 * head_vector).tolist())  # type: ignore[return-value]


def build_keypoints(
    pose_landmarks,
    frame_width: int,
    frame_height: int,
    previous_mid_hip: Optional[Point],
) -> Tuple[Dict[str, Point], Dict[str, float], float]:
    keypoints: Dict[str, Point] = {}
    visibility: Dict[str, float] = {}

    for name, landmark_index in LANDMARK_NAME_MAP.items():
        landmark = pose_landmarks[int(landmark_index)]
        keypoints[name] = normalized_point_to_pixels(landmark, frame_width, frame_height)
        visibility[name] = landmark_confidence(landmark)

    keypoints["mid_shoulder"] = average_points(
        keypoints["left_shoulder"], keypoints["right_shoulder"]
    )
    keypoints["mid_hip"] = average_points(keypoints["left_hip"], keypoints["right_hip"])
    keypoints["pelvis_left"] = keypoints["left_hip"]
    keypoints["pelvis_right"] = keypoints["right_hip"]

    visibility["mid_shoulder"] = min(
        visibility["left_shoulder"], visibility["right_shoulder"]
    )
    visibility["mid_hip"] = min(visibility["left_hip"], visibility["right_hip"])
    visibility["pelvis_left"] = visibility["left_hip"]
    visibility["pelvis_right"] = visibility["right_hip"]

    left_hand, left_hand_conf = average_available_points(
        [
            (keypoints["left_thumb"], visibility["left_thumb"]),
            (keypoints["left_index"], visibility["left_index"]),
            (keypoints["left_pinky"], visibility["left_pinky"]),
        ],
        keypoints["left_wrist"],
    )
    right_hand, right_hand_conf = average_available_points(
        [
            (keypoints["right_thumb"], visibility["right_thumb"]),
            (keypoints["right_index"], visibility["right_index"]),
            (keypoints["right_pinky"], visibility["right_pinky"]),
        ],
        keypoints["right_wrist"],
    )
    keypoints["left_hand"] = left_hand
    keypoints["right_hand"] = right_hand
    visibility["left_hand"] = left_hand_conf
    visibility["right_hand"] = right_hand_conf

    face_center, head_conf = average_available_points(
        [
            (keypoints["nose"], visibility["nose"]),
            (keypoints["left_eye"], visibility["left_eye"]),
            (keypoints["right_eye"], visibility["right_eye"]),
            (keypoints["left_ear"], visibility["left_ear"]),
            (keypoints["right_ear"], visibility["right_ear"]),
        ],
        keypoints["nose"],
    )
    keypoints["head_top"] = build_head_top(face_center, keypoints["mid_shoulder"])
    visibility["head_top"] = head_conf

    facing_direction = infer_facing_direction(keypoints, previous_mid_hip)
    return keypoints, visibility, facing_direction


def estimate_scale_cm_per_pixel(
    keypoints: Dict[str, Point],
    person_height_cm: Optional[float],
) -> Optional[float]:
    if person_height_cm is None:
        return None

    ankle_mid = average_points(keypoints["left_ankle"], keypoints["right_ankle"])
    height_pixels = distance(keypoints["head_top"], ankle_mid)
    if height_pixels <= 1e-6:
        return None
    return person_height_cm / height_pixels


def compute_segments(
    keypoints: Dict[str, Point],
) -> Tuple[List[Dict[str, float]], Optional[Point]]:
    segments_output: List[Dict[str, float]] = []
    weighted_mass_sum = 0.0
    weighted_x_sum = 0.0
    weighted_y_sum = 0.0

    for segment in SEGMENTS:
        start = keypoints[segment.start]
        end = keypoints[segment.end]
        segment_com = interpolate_point(start, end, segment.com_fraction_from_start)
        segment_length = distance(start, end)
        segment_angle = angle_degrees(start, end)

        segments_output.append(
            {
                "segment": segment.name,
                "start_x_px": start[0],
                "start_y_px": start[1],
                "end_x_px": end[0],
                "end_y_px": end[1],
                "com_x_px": segment_com[0],
                "com_y_px": segment_com[1],
                "length_px": segment_length,
                "rotation_deg": segment_angle,
                "mass_fraction": segment.mass_fraction,
            }
        )

        weighted_mass_sum += segment.mass_fraction
        weighted_x_sum += segment_com[0] * segment.mass_fraction
        weighted_y_sum += segment_com[1] * segment.mass_fraction

    if weighted_mass_sum <= 1e-6:
        return segments_output, None

    whole_body_com = (
        weighted_x_sum / weighted_mass_sum,
        weighted_y_sum / weighted_mass_sum,
    )
    return segments_output, whole_body_com


def confidence_ok(visibility: Dict[str, float], threshold: float) -> bool:
    required = [
        "nose",
        "left_shoulder",
        "right_shoulder",
        "left_hip",
        "right_hip",
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle",
    ]
    return all(visibility.get(name, 0.0) >= threshold for name in required)


def extract_mask_polygon(
    segmentation_masks,
    threshold: float,
    frame_width: int,
    frame_height: int,
) -> Optional[List[List[int]]]:
    if not segmentation_masks:
        return None

    mask = segmentation_masks[0].numpy_view()
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    binary_mask = np.where(mask >= threshold, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < frame_width * frame_height * 0.005:
        return None

    epsilon = 0.01 * cv2.arcLength(contour, True)
    simplified = cv2.approxPolyDP(contour, epsilon, True)
    points = simplified.reshape(-1, 2)
    if len(points) < 3:
        return None
    return [[int(x_value), int(y_value)] for x_value, y_value in points]


def draw_preview_overlay(
    frame: np.ndarray,
    keypoints: Dict[str, Point],
    whole_body_com: Optional[Point],
    mask_polygon: Optional[List[List[int]]],
) -> np.ndarray:
    output = frame.copy()
    overlay = output.copy()

    if mask_polygon:
        polygon = np.array(mask_polygon, dtype=np.int32)
        cv2.fillPoly(overlay, [polygon], (32, 112, 255))
        output = cv2.addWeighted(overlay, 0.18, output, 0.82, 0.0)

    for start_name, end_name in PREVIEW_CONNECTIONS:
        if start_name not in keypoints or end_name not in keypoints:
            continue
        start = tuple(int(value) for value in keypoints[start_name])
        end = tuple(int(value) for value in keypoints[end_name])
        cv2.line(output, start, end, (255, 230, 95), 2, lineType=cv2.LINE_AA)

    for point_name, point in keypoints.items():
        radius = 4 if point_name in {"mid_hip", "mid_shoulder", "left_knee", "right_knee"} else 3
        cv2.circle(
            output,
            tuple(int(value) for value in point),
            radius,
            (255, 255, 255),
            thickness=-1,
            lineType=cv2.LINE_AA,
        )

    if whole_body_com is not None:
        center = tuple(int(value) for value in whole_body_com)
        cv2.circle(output, center, 6, (45, 45, 255), thickness=-1, lineType=cv2.LINE_AA)

    return output


def build_segment_record(
    frame_idx: int,
    time_s: float,
    segment: Dict[str, float],
    whole_body_com: Optional[Point],
    scale_cm_per_pixel: Optional[float],
) -> Dict[str, float]:
    record: Dict[str, float] = {
        "frame": frame_idx,
        "time_s": time_s,
        "segment": segment["segment"],
        "segment_start_x_px": segment["start_x_px"],
        "segment_start_y_px": segment["start_y_px"],
        "segment_end_x_px": segment["end_x_px"],
        "segment_end_y_px": segment["end_y_px"],
        "segment_com_x_px": segment["com_x_px"],
        "segment_com_y_px": segment["com_y_px"],
        "segment_length_px": segment["length_px"],
        "segment_rotation_deg": segment["rotation_deg"],
        "whole_body_com_x_px": np.nan,
        "whole_body_com_y_px": np.nan,
    }

    if whole_body_com is not None:
        record["whole_body_com_x_px"] = whole_body_com[0]
        record["whole_body_com_y_px"] = whole_body_com[1]

    if scale_cm_per_pixel is not None:
        record["segment_start_x_cm"] = segment["start_x_px"] * scale_cm_per_pixel
        record["segment_start_y_cm"] = segment["start_y_px"] * scale_cm_per_pixel
        record["segment_end_x_cm"] = segment["end_x_px"] * scale_cm_per_pixel
        record["segment_end_y_cm"] = segment["end_y_px"] * scale_cm_per_pixel
        record["segment_com_x_cm"] = segment["com_x_px"] * scale_cm_per_pixel
        record["segment_com_y_cm"] = segment["com_y_px"] * scale_cm_per_pixel
        record["segment_length_cm"] = segment["length_px"] * scale_cm_per_pixel
        if whole_body_com is not None:
            record["whole_body_com_x_cm"] = whole_body_com[0] * scale_cm_per_pixel
            record["whole_body_com_y_cm"] = whole_body_com[1] * scale_cm_per_pixel

    return record


def analyze_video(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    base_stem = args.video.stem
    kinematics_path = args.output_dir / f"{base_stem}_kinematics.csv"
    metrics_path = args.output_dir / f"{base_stem}_metrics.csv"
    review_package_path = args.output_dir / f"{base_stem}_review_package.json"

    preview_path: Optional[Path] = None
    writer: Optional[cv2.VideoWriter] = None
    if args.write_preview_video:
        preview_path = args.output_dir / f"{base_stem}_overlay_preview.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(preview_path), fourcc, fps, (width, height))

    model_path = resolve_model_path(args.model_variant, args.model_path)
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=args.min_keypoint_confidence,
        min_pose_presence_confidence=args.min_keypoint_confidence,
        min_tracking_confidence=args.min_keypoint_confidence,
        output_segmentation_masks=True,
    )

    segment_records: List[Dict[str, float]] = []
    frame_records: List[Dict[str, object]] = []
    previous_mid_hip: Optional[Point] = None
    source_video_path = str(args.video.resolve())

    frame_idx = 0
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            success, frame = cap.read()
            if not success:
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int(round(frame_idx / fps * 1000.0))
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.pose_landmarks:
                pose_landmarks = result.pose_landmarks[0]
                keypoints, visibility, facing_direction = build_keypoints(
                    pose_landmarks,
                    width,
                    height,
                    previous_mid_hip,
                )

                if confidence_ok(visibility, args.min_keypoint_confidence):
                    scale_cm_per_pixel = estimate_scale_cm_per_pixel(
                        keypoints, args.person_height_cm
                    )
                    segments, whole_body_com = compute_segments(keypoints)
                    mask_polygon = extract_mask_polygon(
                        result.segmentation_masks,
                        args.mask_threshold,
                        width,
                        height,
                    )
                    time_s = frame_idx / fps

                    frame_record = build_frame_metrics_record(
                        frame_idx,
                        time_s,
                        keypoints,
                        segments,
                        whole_body_com,
                        scale_cm_per_pixel,
                        facing_direction,
                    )
                    frame_record["source_video_path"] = source_video_path
                    frame_record["source_video_name"] = args.video.name
                    frame_record["video_width_px"] = width
                    frame_record["video_height_px"] = height
                    frame_record["mask_polygon_json"] = (
                        json.dumps(mask_polygon, separators=(",", ":"))
                        if mask_polygon
                        else ""
                    )
                    frame_record["pose_visibility_mean"] = float(
                        np.mean(list(visibility.values()))
                    )
                    frame_records.append(frame_record)

                    for segment in segments:
                        segment_records.append(
                            build_segment_record(
                                frame_idx,
                                time_s,
                                segment,
                                whole_body_com,
                                scale_cm_per_pixel,
                            )
                        )

                    if writer is not None:
                        writer.write(
                            draw_preview_overlay(frame, keypoints, whole_body_com, mask_polygon)
                        )
                    previous_mid_hip = keypoints["mid_hip"]
            elif writer is not None:
                writer.write(frame)

            frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()

    if not frame_records or not segment_records:
        raise RuntimeError(
            "No valid running frames were processed. Try a clearer clip or lower "
            "--min-keypoint-confidence."
        )

    frame_metrics = postprocess_frame_metrics(pd.DataFrame.from_records(frame_records))
    kinematics = add_segment_rotation_speeds(pd.DataFrame.from_records(segment_records))

    frame_columns_to_merge = [
        "frame",
        "whole_body_com_speed_px_s",
        "whole_body_com_speed_cm_s",
        "whole_body_com_forward_velocity_px_s",
        "whole_body_com_forward_velocity_cm_s",
        "whole_body_com_vertical_oscillation_px",
        "whole_body_com_vertical_oscillation_cm",
        "support_phase",
        "left_contact",
        "right_contact",
        "left_foot_strike",
        "right_foot_strike",
        "estimated_cadence_spm",
    ]
    available_merge_columns = [
        column for column in frame_columns_to_merge if column in frame_metrics.columns
    ]
    if available_merge_columns:
        kinematics = kinematics.merge(
            frame_metrics[available_merge_columns],
            on="frame",
            how="left",
        )

    kinematics.to_csv(kinematics_path, index=False)
    frame_metrics.to_csv(metrics_path, index=False)

    review_package = {
        "title": f"RunMattics Review - {args.video.name}",
        "source_video_path": str(args.video.resolve()),
        "source_video_name": args.video.name,
        "fps": fps,
        "frame_width_px": width,
        "frame_height_px": height,
        "frame_count": frame_idx,
        "kinematics_csv_path": str(kinematics_path.resolve()),
        "metrics_csv_path": str(metrics_path.resolve()),
        "preview_video_path": str(preview_path.resolve()) if preview_path is not None else None,
        "model_backend": "mediapipe_pose_landmarker",
        "model_variant": args.model_variant,
    }
    review_package_path.write_text(
        json.dumps(review_package, indent=2),
        encoding="utf-8",
    )

    print("Analysis complete.")
    print(f"Kinematics CSV: {kinematics_path}")
    print(f"Metrics CSV: {metrics_path}")
    print(f"Review package: {review_package_path}")
    if preview_path is not None:
        print(f"Preview video: {preview_path}")


def main() -> None:
    args = parse_args()
    try:
        args.video = resolve_input_video(args.video)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc
    analyze_video(args)


if __name__ == "__main__":
    main()
