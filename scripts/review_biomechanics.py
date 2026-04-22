from __future__ import annotations

import argparse
import json
import webbrowser
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import parse_qs, quote, urlparse

import numpy as np
import pandas as pd
from plotly.offline.offline import get_plotlyjs

from biomechanics_common import (
    SEGMENTS,
    Point,
    build_frame_metrics_record,
    infer_facing_direction,
    interpolate_point,
    postprocess_frame_metrics,
)
from cycle_biomechanics import (
    CYCLE_ANALYSIS_VERSION,
    infer_cycle_analysis_path,
    load_cycle_analysis,
    load_or_create_cycle_analysis,
)


SKELETON_CONNECTIONS = [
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


SEGMENT_LABELS = {
    "left_upper_arm": "Left upper arm",
    "right_upper_arm": "Right upper arm",
    "left_forearm": "Left forearm",
    "right_forearm": "Right forearm",
    "left_hand": "Left hand",
    "right_hand": "Right hand",
    "left_foot": "Left foot",
    "right_foot": "Right foot",
    "left_shank": "Left shank",
    "right_shank": "Right shank",
    "left_thigh": "Left thigh",
    "right_thigh": "Right thigh",
    "pelvis": "Pelvis",
    "trunk": "Trunk",
    "head": "Head",
}


CATEGORY_COLORS = {
    "Motion": "#005f73",
    "Support": "#ca6702",
    "Posture": "#3a5a40",
    "Left leg": "#b02e0c",
    "Right leg": "#1d4ed8",
    "Left arm": "#7c3aed",
    "Right arm": "#9333ea",
    "Torso": "#0f766e",
    "Head": "#6b7280",
    "Arms": "#7c3aed",
    "Segment rotation": "#0f766e",
    "Segment length": "#6b7280",
    "Other": "#4b5563",
}


SEGMENT_PRIORITY = [
    "trunk",
    "pelvis",
    "head",
    "left_thigh",
    "right_thigh",
    "left_shank",
    "right_shank",
    "left_foot",
    "right_foot",
    "left_upper_arm",
    "right_upper_arm",
    "left_forearm",
    "right_forearm",
    "left_hand",
    "right_hand",
]


BODY_PART_ORDER = [
    "Whole body",
    "Posture",
    "Support",
    "Trunk",
    "Pelvis",
    "Head",
    "Left hip",
    "Right hip",
    "Left knee",
    "Right knee",
    "Left ankle",
    "Right ankle",
    "Left thigh",
    "Right thigh",
    "Left shank",
    "Right shank",
    "Left foot",
    "Right foot",
    "Left upper arm",
    "Right upper arm",
    "Left forearm",
    "Right forearm",
    "Left hand",
    "Right hand",
    "Left elbow",
    "Right elbow",
    "Arms",
    "Other",
]


METRIC_FAMILY_ORDER = [
    "Cadence",
    "Support contact",
    "Support phase",
    "Toe clearance",
    "Whole-body COM position",
    "Whole-body COM speed",
    "Whole-body COM angle",
    "Posture angle",
    "Joint angle",
    "Joint angular speed",
    "Segment COM position",
    "Segment COM speed",
    "Segment COM angle",
    "Segment rotation",
    "Segment rotation speed",
    "Segment length",
    "Other",
]


@dataclass(frozen=True)
class MetricDefinition:
    column: str
    label: str
    unit: str
    category: str
    body_part: str
    metric_family: str
    overlay: List[Dict[str, object]] = field(default_factory=list)


def segment_visual_category(segment_name: str) -> str:
    if segment_name.startswith("left_"):
        if "arm" in segment_name or "hand" in segment_name or "forearm" in segment_name:
            return "Left arm"
        return "Left leg"
    if segment_name.startswith("right_"):
        if "arm" in segment_name or "hand" in segment_name or "forearm" in segment_name:
            return "Right arm"
        return "Right leg"
    if segment_name in {"trunk", "pelvis"}:
        return "Torso"
    if segment_name == "head":
        return "Head"
    return "Other"


def segment_body_part(segment_name: str) -> str:
    return SEGMENT_LABELS.get(segment_name, segment_name.replace("_", " ").title())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the browser-based biomechanics app or generate a static review page."
    )
    parser.add_argument(
        "video",
        type=Path,
        nargs="?",
        default=None,
        help="Path to the original running video to review",
    )
    parser.add_argument(
        "--package",
        type=Path,
        default=None,
        help="Optional review package JSON generated by the analyzer",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional segment kinematics CSV to use or infer frame metrics from",
    )
    parser.add_argument(
        "--metrics-csv",
        type=Path,
        default=None,
        help="Optional frame metrics CSV exported by the analyzer",
    )
    parser.add_argument(
        "--output-html",
        type=Path,
        default=None,
        help="Optional path for the generated HTML dashboard",
    )
    parser.add_argument(
        "--no-open-browser",
        action="store_true",
        help="Do not open a browser tab automatically",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host used when serving the browser app",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port used when serving the browser app",
    )
    parser.add_argument(
        "--static-html",
        action="store_true",
        help="Force the old static HTML export path even when no video is passed",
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


def resolve_review_video(video_arg: Optional[Path]) -> Path:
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
                "No review video was provided. Run the script with a video path or select one "
                "from the file dialog."
            )

    raise FileNotFoundError(
        "No input video provided. Run the script with a video path or use the file dialog."
    )


def infer_data_paths(
    video_path: Path,
    kinematics_arg: Optional[Path],
    metrics_arg: Optional[Path],
) -> Tuple[Optional[Path], Optional[Path]]:
    base_name = video_path.stem.removesuffix("_annotated")
    outputs_dir = Path.cwd() / "outputs"

    kinematics_path = kinematics_arg
    metrics_path = metrics_arg

    if kinematics_path is None:
        candidate = outputs_dir / f"{base_name}_kinematics.csv"
        if candidate.exists():
            kinematics_path = candidate

    if metrics_path is None:
        candidate = outputs_dir / f"{base_name}_metrics.csv"
        if candidate.exists():
            metrics_path = candidate

    return kinematics_path, metrics_path


def infer_package_path(video_path: Path, package_arg: Optional[Path]) -> Optional[Path]:
    if package_arg is not None:
        return package_arg if package_arg.exists() else None

    base_name = video_path.stem.removesuffix("_annotated")
    outputs_dir = Path.cwd() / "outputs"
    candidate_paths = [
        video_path.with_name(f"{base_name}_review_package.json"),
        outputs_dir / f"{base_name}_review_package.json",
    ]
    for candidate in candidate_paths:
        if candidate.exists():
            return candidate
    return None


def load_review_package(package_path: Optional[Path]) -> Dict[str, object]:
    if package_path is None or not package_path.exists():
        return {}
    return json.loads(package_path.read_text(encoding="utf-8"))


def point_from_row(row: pd.Series, prefix: str) -> Point:
    return float(row[f"segment_{prefix}_x_px"]), float(row[f"segment_{prefix}_y_px"])


def infer_scale_from_group(group: pd.DataFrame) -> Optional[float]:
    if not {"segment_length_cm", "segment_length_px"}.issubset(group.columns):
        return None
    ratios = group["segment_length_cm"] / group["segment_length_px"]
    ratios = ratios.replace([np.inf, -np.inf], np.nan).dropna()
    if ratios.empty:
        return None
    return float(ratios.median())


def build_frame_metrics_from_kinematics(csv_path: Path) -> pd.DataFrame:
    dataframe = pd.read_csv(csv_path)
    required_columns = {
        "frame",
        "segment",
        "time_s",
        "segment_start_x_px",
        "segment_start_y_px",
        "segment_end_x_px",
        "segment_end_y_px",
        "segment_length_px",
        "segment_rotation_deg",
    }
    if not required_columns.issubset(dataframe.columns):
        return pd.DataFrame()

    frame_records: List[Dict[str, object]] = []
    previous_mid_hip: Optional[Point] = None
    segment_definition_map = {segment.name: segment for segment in SEGMENTS}

    for frame_number, group in dataframe.groupby("frame", sort=True):
        segment_rows = {str(row["segment"]): row for _, row in group.iterrows()}
        required_segments = {
            "left_foot",
            "right_foot",
            "left_shank",
            "right_shank",
            "left_thigh",
            "right_thigh",
            "pelvis",
            "trunk",
            "head",
        }
        if not required_segments.issubset(segment_rows):
            continue

        left_shoulder = point_from_row(segment_rows["trunk"], "end")
        right_shoulder = left_shoulder
        left_elbow = left_shoulder
        right_elbow = right_shoulder
        left_wrist = left_shoulder
        right_wrist = right_shoulder

        keypoints: Dict[str, Point] = {
            "nose": point_from_row(segment_rows["head"], "end"),
            "left_eye": point_from_row(segment_rows["head"], "end"),
            "right_eye": point_from_row(segment_rows["head"], "end"),
            "left_ear": point_from_row(segment_rows["head"], "end"),
            "right_ear": point_from_row(segment_rows["head"], "end"),
            "left_shoulder": left_shoulder,
            "right_shoulder": right_shoulder,
            "left_elbow": left_elbow,
            "right_elbow": right_elbow,
            "left_wrist": left_wrist,
            "right_wrist": right_wrist,
            "left_hand": left_wrist,
            "right_hand": right_wrist,
            "left_hip": point_from_row(segment_rows["left_thigh"], "start"),
            "right_hip": point_from_row(segment_rows["right_thigh"], "start"),
            "left_knee": point_from_row(segment_rows["left_shank"], "start"),
            "right_knee": point_from_row(segment_rows["right_shank"], "start"),
            "left_ankle": point_from_row(segment_rows["left_shank"], "end"),
            "right_ankle": point_from_row(segment_rows["right_shank"], "end"),
            "left_heel": point_from_row(segment_rows["left_foot"], "start"),
            "right_heel": point_from_row(segment_rows["right_foot"], "start"),
            "left_toe": point_from_row(segment_rows["left_foot"], "end"),
            "right_toe": point_from_row(segment_rows["right_foot"], "end"),
            "pelvis_left": point_from_row(segment_rows["pelvis"], "start"),
            "pelvis_right": point_from_row(segment_rows["pelvis"], "end"),
            "mid_hip": point_from_row(segment_rows["trunk"], "start"),
            "mid_shoulder": point_from_row(segment_rows["trunk"], "end"),
            "head_top": point_from_row(segment_rows["head"], "end"),
        }

        facing_direction = infer_facing_direction(keypoints, previous_mid_hip)
        scale_cm_per_pixel = infer_scale_from_group(group)

        whole_body_com: Optional[Point] = None
        com_x = (
            group["whole_body_com_x_px"].dropna()
            if "whole_body_com_x_px" in group.columns
            else pd.Series(dtype=float)
        )
        com_y = (
            group["whole_body_com_y_px"].dropna()
            if "whole_body_com_y_px" in group.columns
            else pd.Series(dtype=float)
        )
        if not com_x.empty and not com_y.empty:
            whole_body_com = float(com_x.iloc[0]), float(com_y.iloc[0])

        segments = [
            {
                "segment": str(row["segment"]),
                "length_px": float(row["segment_length_px"]),
                "rotation_deg": float(row["segment_rotation_deg"]),
                **(
                    {
                        "com_x_px": float(row["segment_com_x_px"]),
                        "com_y_px": float(row["segment_com_y_px"]),
                    }
                    if pd.notna(row.get("segment_com_x_px")) and pd.notna(row.get("segment_com_y_px"))
                    else (
                        {
                            "com_x_px": interpolate_point(
                                (
                                    float(row["segment_start_x_px"]),
                                    float(row["segment_start_y_px"]),
                                ),
                                (
                                    float(row["segment_end_x_px"]),
                                    float(row["segment_end_y_px"]),
                                ),
                                segment_definition_map[str(row["segment"])].com_fraction_from_start,
                            )[0],
                            "com_y_px": interpolate_point(
                                (
                                    float(row["segment_start_x_px"]),
                                    float(row["segment_start_y_px"]),
                                ),
                                (
                                    float(row["segment_end_x_px"]),
                                    float(row["segment_end_y_px"]),
                                ),
                                segment_definition_map[str(row["segment"])].com_fraction_from_start,
                            )[1],
                        }
                        if str(row["segment"]) in segment_definition_map
                        else {}
                    )
                ),
            }
            for _, row in group.iterrows()
        ]

        frame_records.append(
            build_frame_metrics_record(
                int(frame_number),
                float(group["time_s"].iloc[0]),
                keypoints,
                segments,
                whole_body_com,
                scale_cm_per_pixel,
                facing_direction,
            )
        )
        previous_mid_hip = keypoints["mid_hip"]

    if not frame_records:
        return pd.DataFrame()

    return postprocess_frame_metrics(pd.DataFrame.from_records(frame_records))


def load_frame_metrics(
    kinematics_csv: Optional[Path],
    metrics_csv: Optional[Path],
) -> pd.DataFrame:
    metrics_frame = pd.DataFrame()
    if metrics_csv is not None and metrics_csv.exists():
        dataframe = pd.read_csv(metrics_csv)
        if {"frame", "time_s"}.issubset(dataframe.columns):
            metrics_frame = dataframe.sort_values("frame").reset_index(drop=True)

    fallback_frame = pd.DataFrame()
    if kinematics_csv is not None and kinematics_csv.exists():
        fallback_frame = build_frame_metrics_from_kinematics(kinematics_csv)

    if not metrics_frame.empty and not fallback_frame.empty:
        missing_columns = [
            column_name for column_name in fallback_frame.columns if column_name not in metrics_frame.columns
        ]
        if missing_columns:
            metrics_frame = metrics_frame.merge(
                fallback_frame[["frame", *missing_columns]],
                on="frame",
                how="left",
            )
        return metrics_frame.sort_values("frame").reset_index(drop=True)

    if not metrics_frame.empty:
        return metrics_frame
    if not fallback_frame.empty:
        return fallback_frame
    return pd.DataFrame()


def pick_source_video(video_path: Path, metrics: pd.DataFrame, review_package: Dict[str, object]) -> Path:
    package_video_path = review_package.get("source_video_path")
    if isinstance(package_video_path, str) and package_video_path:
        candidate = Path(package_video_path)
        if candidate.exists():
            return candidate

    if "source_video_path" in metrics.columns:
        candidates = metrics["source_video_path"].dropna().astype(str).unique().tolist()
        if candidates:
            candidate = Path(candidates[0])
            if candidate.exists():
                return candidate
    return video_path


def unit_for(metrics: pd.DataFrame, cm_column: str, px_column: str, cm_unit: str, px_unit: str) -> str:
    return cm_unit if cm_column in metrics.columns else px_unit


def register_metric(
    metrics: pd.DataFrame,
    definitions: List[MetricDefinition],
    added_columns: set[str],
    preferred_columns: List[str],
    label: str,
    unit: str,
    category: str,
    body_part: str,
    metric_family: str,
    overlay: Optional[List[Dict[str, object]]] = None,
) -> None:
    for column_name in preferred_columns:
        if column_name in metrics.columns and column_name not in added_columns:
            definitions.append(
                MetricDefinition(
                    column=column_name,
                    label=label,
                    unit=unit,
                    category=category,
                    body_part=body_part,
                    metric_family=metric_family,
                    overlay=overlay or [],
                )
            )
            added_columns.add(column_name)
            return


def build_metric_definitions(metrics: pd.DataFrame) -> List[MetricDefinition]:
    definitions: List[MetricDefinition] = []
    added_columns: set[str] = set()
    segment_points = {segment.name: [segment.start, segment.end] for segment in SEGMENTS}

    def segment_overlay(segment_name: str, *, include_point: bool = False, include_vector: bool = False) -> List[Dict[str, object]]:
        overlay: List[Dict[str, object]] = []
        points = segment_points.get(segment_name, [])
        if points:
            overlay.append({"type": "segment", "points": points})
        if include_point:
            overlay.append({"type": "point", "point": f"{segment_name}_com"})
        if include_vector:
            overlay.append(
                {
                    "type": "motion_vector",
                    "point": f"{segment_name}_com",
                    "velocityPrefix": f"{segment_name}_com",
                }
            )
        return overlay

    register_metric(
        metrics,
        definitions,
        added_columns,
        ["estimated_cadence_spm"],
        "Estimated cadence",
        "spm",
        "Motion",
        "Whole body",
        "Cadence",
        [{"type": "foot_strikes"}],
    )
    register_metric(
        metrics,
        definitions,
        added_columns,
        ["whole_body_com_x_cm", "whole_body_com_x_px"],
        "Whole-body COM x",
        unit_for(metrics, "whole_body_com_x_cm", "whole_body_com_x_px", "cm", "px"),
        "Motion",
        "Whole body",
        "Whole-body COM position",
        [{"type": "point", "point": "whole_body_com"}],
    )
    register_metric(
        metrics,
        definitions,
        added_columns,
        ["whole_body_com_y_cm", "whole_body_com_y_px"],
        "Whole-body COM y",
        unit_for(metrics, "whole_body_com_y_cm", "whole_body_com_y_px", "cm", "px"),
        "Motion",
        "Whole body",
        "Whole-body COM position",
        [{"type": "point", "point": "whole_body_com"}],
    )
    register_metric(
        metrics,
        definitions,
        added_columns,
        ["whole_body_com_forward_velocity_cm_s", "whole_body_com_forward_velocity_px_s"],
        "COM forward speed",
        unit_for(
            metrics,
            "whole_body_com_forward_velocity_cm_s",
            "whole_body_com_forward_velocity_px_s",
            "cm/s",
            "px/s",
        ),
        "Motion",
        "Whole body",
        "Whole-body COM speed",
        [{"type": "com_trail"}, {"type": "point", "point": "whole_body_com"}, {"type": "motion_vector", "point": "whole_body_com", "velocityPrefix": "whole_body_com"}],
    )
    register_metric(
        metrics,
        definitions,
        added_columns,
        ["whole_body_com_speed_cm_s", "whole_body_com_speed_px_s"],
        "COM speed",
        unit_for(metrics, "whole_body_com_speed_cm_s", "whole_body_com_speed_px_s", "cm/s", "px/s"),
        "Motion",
        "Whole body",
        "Whole-body COM speed",
        [{"type": "com_trail"}, {"type": "point", "point": "whole_body_com"}, {"type": "motion_vector", "point": "whole_body_com", "velocityPrefix": "whole_body_com"}],
    )
    register_metric(
        metrics,
        definitions,
        added_columns,
        ["whole_body_com_vertical_oscillation_cm", "whole_body_com_vertical_oscillation_px"],
        "COM vertical oscillation",
        unit_for(
            metrics,
            "whole_body_com_vertical_oscillation_cm",
            "whole_body_com_vertical_oscillation_px",
            "cm",
            "px",
        ),
        "Motion",
        "Whole body",
        "Whole-body COM speed",
        [{"type": "com_trail"}, {"type": "point", "point": "whole_body_com"}],
    )
    register_metric(
        metrics,
        definitions,
        added_columns,
        ["whole_body_com_upward_velocity_cm_s", "whole_body_com_upward_velocity_px_s"],
        "COM upward velocity",
        unit_for(
            metrics,
            "whole_body_com_upward_velocity_cm_s",
            "whole_body_com_upward_velocity_px_s",
            "cm/s",
            "px/s",
        ),
        "Motion",
        "Whole body",
        "Whole-body COM speed",
        [{"type": "com_trail"}, {"type": "point", "point": "whole_body_com"}, {"type": "motion_vector", "point": "whole_body_com", "velocityPrefix": "whole_body_com"}],
    )
    register_metric(
        metrics,
        definitions,
        added_columns,
        ["whole_body_com_motion_angle_deg"],
        "Whole-body COM angle",
        "deg",
        "Motion",
        "Whole body",
        "Whole-body COM angle",
        [{"type": "com_trail"}, {"type": "point", "point": "whole_body_com"}, {"type": "motion_vector", "point": "whole_body_com", "velocityPrefix": "whole_body_com"}],
    )

    register_metric(
        metrics,
        definitions,
        added_columns,
        ["left_contact"],
        "Left contact",
        "",
        "Support",
        "Support",
        "Support contact",
        [{"type": "foot", "side": "left"}],
    )
    register_metric(
        metrics,
        definitions,
        added_columns,
        ["right_contact"],
        "Right contact",
        "",
        "Support",
        "Support",
        "Support contact",
        [{"type": "foot", "side": "right"}],
    )
    register_metric(
        metrics,
        definitions,
        added_columns,
        ["double_support"],
        "Double support",
        "",
        "Support",
        "Support",
        "Support phase",
        [{"type": "foot", "side": "left"}, {"type": "foot", "side": "right"}],
    )
    register_metric(
        metrics,
        definitions,
        added_columns,
        ["flight_phase"],
        "Flight phase",
        "",
        "Support",
        "Support",
        "Support phase",
        [{"type": "com_trail"}],
    )
    register_metric(
        metrics,
        definitions,
        added_columns,
        ["left_toe_clearance_cm", "left_toe_clearance_px"],
        "Left toe clearance",
        unit_for(metrics, "left_toe_clearance_cm", "left_toe_clearance_px", "cm", "px"),
        "Support",
        "Left foot",
        "Toe clearance",
        [{"type": "foot", "side": "left"}],
    )
    register_metric(
        metrics,
        definitions,
        added_columns,
        ["right_toe_clearance_cm", "right_toe_clearance_px"],
        "Right toe clearance",
        unit_for(metrics, "right_toe_clearance_cm", "right_toe_clearance_px", "cm", "px"),
        "Support",
        "Right foot",
        "Toe clearance",
        [{"type": "foot", "side": "right"}],
    )
    register_metric(
        metrics,
        definitions,
        added_columns,
        ["swing_toe_clearance_cm", "swing_toe_clearance_px"],
        "Swing toe clearance",
        unit_for(metrics, "swing_toe_clearance_cm", "swing_toe_clearance_px", "cm", "px"),
        "Support",
        "Support",
        "Toe clearance",
        [{"type": "foot", "side": "left"}, {"type": "foot", "side": "right"}],
    )

    register_metric(
        metrics,
        definitions,
        added_columns,
        ["trunk_lean_deg"],
        "Trunk lean",
        "deg",
        "Posture",
        "Trunk",
        "Posture angle",
        [
            {"type": "segment", "points": ["mid_hip", "mid_shoulder"]},
            {"type": "reference_vertical", "anchor": "mid_hip"},
        ],
    )
    register_metric(
        metrics,
        definitions,
        added_columns,
        ["pelvis_tilt_deg"],
        "Pelvis tilt",
        "deg",
        "Posture",
        "Pelvis",
        "Posture angle",
        [
            {"type": "segment", "points": ["left_hip", "right_hip"]},
            {"type": "reference_horizontal", "anchor": "mid_hip"},
        ],
    )
    register_metric(
        metrics,
        definitions,
        added_columns,
        ["leg_separation_deg"],
        "Leg separation",
        "deg",
        "Posture",
        "Posture",
        "Posture angle",
        [{"type": "angle", "points": ["left_knee", "mid_hip", "right_knee"]}],
    )

    for side in ("left", "right"):
        side_label = side.capitalize()
        color_category = "Left leg" if side == "left" else "Right leg"
        register_metric(
            metrics,
            definitions,
            added_columns,
            [f"{side}_hip_flexion_deg"],
            f"{side_label} hip flexion",
            "deg",
            color_category,
            f"{side_label} hip",
            "Joint angle",
            [{"type": "angle", "points": ["mid_shoulder", f"{side}_hip", f"{side}_knee"]}],
        )
        register_metric(
            metrics,
            definitions,
            added_columns,
            [f"{side}_knee_flexion_deg"],
            f"{side_label} knee flexion",
            "deg",
            color_category,
            f"{side_label} knee",
            "Joint angle",
            [{"type": "angle", "points": [f"{side}_hip", f"{side}_knee", f"{side}_ankle"]}],
        )
        register_metric(
            metrics,
            definitions,
            added_columns,
            [f"{side}_ankle_angle_deg"],
            f"{side_label} ankle angle",
            "deg",
            color_category,
            f"{side_label} ankle",
            "Joint angle",
            [{"type": "angle", "points": [f"{side}_knee", f"{side}_ankle", f"{side}_toe"]}],
        )
        register_metric(
            metrics,
            definitions,
            added_columns,
            [f"{side}_hip_flexion_speed_deg_s"],
            f"{side_label} hip flexion speed",
            "deg/s",
            color_category,
            f"{side_label} hip",
            "Joint angular speed",
            [{"type": "angle", "points": ["mid_shoulder", f"{side}_hip", f"{side}_knee"]}],
        )
        register_metric(
            metrics,
            definitions,
            added_columns,
            [f"{side}_knee_flexion_speed_deg_s"],
            f"{side_label} knee flexion speed",
            "deg/s",
            color_category,
            f"{side_label} knee",
            "Joint angular speed",
            [{"type": "angle", "points": [f"{side}_hip", f"{side}_knee", f"{side}_ankle"]}],
        )
        register_metric(
            metrics,
            definitions,
            added_columns,
            [f"{side}_ankle_angle_speed_deg_s"],
            f"{side_label} ankle angle speed",
            "deg/s",
            color_category,
            f"{side_label} ankle",
            "Joint angular speed",
            [{"type": "angle", "points": [f"{side}_knee", f"{side}_ankle", f"{side}_toe"]}],
        )

    for side in ("left", "right"):
        side_label = side.capitalize()
        color_category = "Left arm" if side == "left" else "Right arm"
        register_metric(
            metrics,
            definitions,
            added_columns,
            [f"{side}_elbow_flexion_deg"],
            f"{side_label} elbow flexion",
            "deg",
            color_category,
            f"{side_label} elbow",
            "Joint angle",
            [{"type": "angle", "points": [f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist"]}],
        )
        register_metric(
            metrics,
            definitions,
            added_columns,
            [f"{side}_elbow_flexion_speed_deg_s"],
            f"{side_label} elbow flexion speed",
            "deg/s",
            color_category,
            f"{side_label} elbow",
            "Joint angular speed",
            [{"type": "angle", "points": [f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist"]}],
        )

    for segment_name in SEGMENT_PRIORITY:
        segment_label = segment_body_part(segment_name)
        color_category = segment_visual_category(segment_name)
        register_metric(
            metrics,
            definitions,
            added_columns,
            [f"{segment_name}_com_x_cm", f"{segment_name}_com_x_px"],
            f"{segment_label} COM x",
            unit_for(metrics, f"{segment_name}_com_x_cm", f"{segment_name}_com_x_px", "cm", "px"),
            color_category,
            segment_label,
            "Segment COM position",
            segment_overlay(segment_name, include_point=True),
        )
        register_metric(
            metrics,
            definitions,
            added_columns,
            [f"{segment_name}_com_y_cm", f"{segment_name}_com_y_px"],
            f"{segment_label} COM y",
            unit_for(metrics, f"{segment_name}_com_y_cm", f"{segment_name}_com_y_px", "cm", "px"),
            color_category,
            segment_label,
            "Segment COM position",
            segment_overlay(segment_name, include_point=True),
        )
        register_metric(
            metrics,
            definitions,
            added_columns,
            [f"{segment_name}_com_speed_cm_s", f"{segment_name}_com_speed_px_s"],
            f"{segment_label} COM speed",
            unit_for(metrics, f"{segment_name}_com_speed_cm_s", f"{segment_name}_com_speed_px_s", "cm/s", "px/s"),
            color_category,
            segment_label,
            "Segment COM speed",
            segment_overlay(segment_name, include_point=True, include_vector=True),
        )
        register_metric(
            metrics,
            definitions,
            added_columns,
            [f"{segment_name}_com_forward_velocity_cm_s", f"{segment_name}_com_forward_velocity_px_s"],
            f"{segment_label} COM forward speed",
            unit_for(
                metrics,
                f"{segment_name}_com_forward_velocity_cm_s",
                f"{segment_name}_com_forward_velocity_px_s",
                "cm/s",
                "px/s",
            ),
            color_category,
            segment_label,
            "Segment COM speed",
            segment_overlay(segment_name, include_point=True, include_vector=True),
        )
        register_metric(
            metrics,
            definitions,
            added_columns,
            [f"{segment_name}_com_upward_velocity_cm_s", f"{segment_name}_com_upward_velocity_px_s"],
            f"{segment_label} COM upward speed",
            unit_for(
                metrics,
                f"{segment_name}_com_upward_velocity_cm_s",
                f"{segment_name}_com_upward_velocity_px_s",
                "cm/s",
                "px/s",
            ),
            color_category,
            segment_label,
            "Segment COM speed",
            segment_overlay(segment_name, include_point=True, include_vector=True),
        )
        register_metric(
            metrics,
            definitions,
            added_columns,
            [f"{segment_name}_com_motion_angle_deg"],
            f"{segment_label} COM angle",
            "deg",
            color_category,
            segment_label,
            "Segment COM angle",
            segment_overlay(segment_name, include_point=True, include_vector=True),
        )
        register_metric(
            metrics,
            definitions,
            added_columns,
            [f"{segment_name}_rotation_deg"],
            f"{segment_label} rotation",
            "deg",
            "Segment rotation",
            segment_label,
            "Segment rotation",
            [{"type": "segment", "points": segment_points.get(segment_name, [])}],
        )
        register_metric(
            metrics,
            definitions,
            added_columns,
            [f"{segment_name}_rotation_speed_deg_s"],
            f"{segment_label} rotation speed",
            "deg/s",
            "Segment rotation",
            segment_label,
            "Segment rotation speed",
            [{"type": "segment", "points": segment_points.get(segment_name, [])}],
        )
        register_metric(
            metrics,
            definitions,
            added_columns,
            [f"{segment_name}_length_cm", f"{segment_name}_length_px"],
            f"{segment_label} length",
            unit_for(metrics, f"{segment_name}_length_cm", f"{segment_name}_length_px", "cm", "px"),
            "Segment length",
            segment_label,
            "Segment length",
            [{"type": "segment", "points": segment_points.get(segment_name, [])}],
        )

    ignored_columns = {
        "frame",
        "time_s",
        "facing_direction",
        "scale_cm_per_pixel",
        "source_video_path",
        "source_video_name",
        "video_width_px",
        "video_height_px",
        "mask_polygon_json",
    }
    ignored_suffixes = (
        "_velocity_x_px_s",
        "_velocity_y_px_s",
        "_velocity_x_cm_s",
        "_velocity_y_cm_s",
        "_forward_progress_px",
        "_forward_progress_cm",
        "_x_px",
        "_y_px",
        "_x_cm",
        "_y_cm",
    )
    for column_name in metrics.columns:
        if column_name in added_columns or column_name in ignored_columns:
            continue
        if column_name.endswith(ignored_suffixes):
            continue
        if not pd.api.types.is_numeric_dtype(metrics[column_name]):
            continue
        definitions.append(
            MetricDefinition(
                column=column_name,
                label=column_name.replace("_", " ").title(),
                unit="",
                category="Other",
                body_part="Other",
                metric_family="Other",
            )
        )
        added_columns.add(column_name)

    return definitions


def choose_default_metrics(definitions: List[MetricDefinition]) -> List[str]:
    preferred = [
        "whole_body_com_vertical_oscillation_cm",
        "trunk_lean_deg",
        "pelvis_tilt_deg",
        "left_hip_flexion_deg",
        "right_hip_flexion_deg",
        "left_knee_flexion_deg",
        "right_knee_flexion_deg",
        "left_ankle_angle_deg",
        "right_ankle_angle_deg",
    ]
    available_columns = {definition.column for definition in definitions}
    return [column_name for column_name in preferred if column_name in available_columns]


def serialize_metric_definitions(definitions: List[MetricDefinition]) -> List[Dict[str, object]]:
    serialized: List[Dict[str, object]] = []
    for definition in definitions:
        payload = asdict(definition)
        payload["color"] = CATEGORY_COLORS.get(definition.category, CATEGORY_COLORS["Other"])
        serialized.append(payload)
    return serialized


def build_frame_records(metrics: pd.DataFrame) -> List[Dict[str, object]]:
    if metrics.empty:
        return []

    records: List[Dict[str, object]] = []
    for row in metrics.to_dict(orient="records"):
        mask_polygon = None
        polygon_json = row.get("mask_polygon_json")
        if isinstance(polygon_json, str) and polygon_json:
            try:
                mask_polygon = json.loads(polygon_json)
            except json.JSONDecodeError:
                mask_polygon = None
        row["mask_polygon"] = mask_polygon
        row.pop("mask_polygon_json", None)
        records.append(row)
    return records


def compute_clip_summary(metrics: pd.DataFrame, fps: float, frame_count: int) -> Dict[str, object]:
    summary: Dict[str, object] = {
        "frameCount": frame_count,
        "durationSeconds": frame_count / fps if fps > 0 else 0.0,
        "fps": fps,
    }
    for source_column in [
        "estimated_cadence_spm",
        "whole_body_com_forward_velocity_cm_s",
        "whole_body_com_forward_velocity_px_s",
        "whole_body_com_vertical_oscillation_cm",
        "whole_body_com_vertical_oscillation_px",
        "left_knee_flexion_deg",
        "right_knee_flexion_deg",
    ]:
        if source_column in metrics.columns and metrics[source_column].dropna().size:
            summary[source_column] = float(metrics[source_column].dropna().mean())
    return summary


def to_js_compatible(value):
    if isinstance(value, dict):
        return {key: to_js_compatible(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_js_compatible(item) for item in value]
    if isinstance(value, tuple):
        return [to_js_compatible(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def build_dashboard_app_data(
    title: str,
    video_path: Path,
    metrics: pd.DataFrame,
    metric_definitions: List[MetricDefinition],
    review_package: Dict[str, object],
    *,
    video_src: Optional[str] = None,
    review_package_path: Optional[Path] = None,
    embed_cycle_analysis: bool = False,
) -> Dict[str, object]:
    frame_records = build_frame_records(metrics)
    metric_payload = serialize_metric_definitions(metric_definitions)
    embedded_cycle_analysis = None
    cycle_analysis_relative_path = None
    cycle_analysis_path = infer_cycle_analysis_path(video_path, review_package)
    if cycle_analysis_path.exists():
        cycle_analysis_relative_path = workspace_relative_string(cycle_analysis_path)
        if embed_cycle_analysis:
            try:
                existing_cycle_analysis = load_cycle_analysis(cycle_analysis_path)
                if int(existing_cycle_analysis.get("version", -1)) == CYCLE_ANALYSIS_VERSION:
                    embedded_cycle_analysis = existing_cycle_analysis
            except (json.JSONDecodeError, OSError, ValueError, TypeError):
                embedded_cycle_analysis = None

    return {
        "title": review_package.get("title", title),
        "videoSrc": video_src or video_path.resolve().as_uri(),
        "frameRecords": frame_records,
        "metricDefinitions": metric_payload,
        "defaultMetricColumns": choose_default_metrics(metric_definitions),
        "bodyPartOrder": BODY_PART_ORDER,
        "metricFamilyOrder": METRIC_FAMILY_ORDER,
        "defaultOrganizationMode": "body_part",
        "overlayConnections": SKELETON_CONNECTIONS,
        "frameCount": int(review_package.get("frame_count"))
        if review_package.get("frame_count") is not None
        else int(metrics["frame"].max() + 1)
        if "frame" in metrics.columns and not metrics.empty
        else 0,
        "fps": float(review_package.get("fps"))
        if review_package.get("fps") is not None
        else float(
            1.0 / metrics["time_s"].diff().dropna().median()
        )
        if "time_s" in metrics.columns and metrics["time_s"].diff().dropna().size
        else 30.0,
        "frameWidth": int(review_package.get("frame_width_px"))
        if review_package.get("frame_width_px") is not None
        else int(metrics["video_width_px"].dropna().iloc[0])
        if "video_width_px" in metrics.columns and metrics["video_width_px"].dropna().size
        else 0,
        "frameHeight": int(review_package.get("frame_height_px"))
        if review_package.get("frame_height_px") is not None
        else int(metrics["video_height_px"].dropna().iloc[0])
        if "video_height_px" in metrics.columns and metrics["video_height_px"].dropna().size
        else 0,
        "segmentMap": {
            segment.name: [segment.start, segment.end]
            for segment in SEGMENTS
        },
        "clipSummary": compute_clip_summary(
            metrics,
            float(review_package.get("fps"))
            if review_package.get("fps") is not None
            else float(
                1.0 / metrics["time_s"].diff().dropna().median()
            )
            if "time_s" in metrics.columns and metrics["time_s"].diff().dropna().size
            else 30.0,
            int(review_package.get("frame_count"))
            if review_package.get("frame_count") is not None
            else int(metrics["frame"].max() + 1)
            if "frame" in metrics.columns and not metrics.empty
            else 0,
        ),
        "reviewPackage": review_package,
        "reviewPackagePath": workspace_relative_string(review_package_path) if review_package_path is not None else None,
        "cycleAnalysisPath": cycle_analysis_relative_path,
        "embeddedCycleAnalysis": embedded_cycle_analysis,
    }


def render_dashboard_document(title: str, app_data: Dict[str, object]) -> str:
    template_path = Path(__file__).with_name("review_dashboard_template.html")
    template = template_path.read_text(encoding="utf-8")
    return (
        template.replace("__TITLE__", title)
        .replace("__PLOTLY_JS__", get_plotlyjs())
        .replace("__APP_DATA__", json.dumps(to_js_compatible(app_data)))
    )


def render_dashboard_html(
    title: str,
    video_path: Path,
    output_html: Path,
    metrics: pd.DataFrame,
    metric_definitions: List[MetricDefinition],
    review_package: Dict[str, object],
    *,
    review_package_path: Optional[Path] = None,
) -> Path:
    app_data = build_dashboard_app_data(
        title,
        video_path,
        metrics,
        metric_definitions,
        review_package,
        review_package_path=review_package_path,
        embed_cycle_analysis=True,
    )
    html_text = render_dashboard_document(title, app_data)

    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(html_text, encoding="utf-8")
    return output_html


def load_review_context(
    video_path: Path,
    package_arg: Optional[Path] = None,
    kinematics_arg: Optional[Path] = None,
    metrics_arg: Optional[Path] = None,
) -> Tuple[Path, pd.DataFrame, List[MetricDefinition], Dict[str, object]]:
    review_package_path = infer_package_path(video_path, package_arg)
    review_package = load_review_package(review_package_path)
    kinematics_csv, metrics_csv = infer_data_paths(video_path, kinematics_arg, metrics_arg)
    package_kinematics = review_package.get("kinematics_csv_path")
    package_metrics = review_package.get("metrics_csv_path")
    if kinematics_csv is None and isinstance(package_kinematics, str):
        candidate = Path(package_kinematics)
        if candidate.exists():
            kinematics_csv = candidate
    if metrics_csv is None and isinstance(package_metrics, str):
        candidate = Path(package_metrics)
        if candidate.exists():
            metrics_csv = candidate
    metrics = load_frame_metrics(kinematics_csv, metrics_csv)
    if metrics.empty:
        raise RuntimeError(
            "No review metrics were found. Run the analyzer first or pass --metrics-csv/--csv."
        )

    source_video = pick_source_video(video_path, metrics, review_package)
    metric_definitions = build_metric_definitions(metrics)
    return source_video, metrics, metric_definitions, review_package


def build_output_html_path(video_path: Path, output_html_arg: Optional[Path]) -> Path:
    if output_html_arg is not None:
        return output_html_arg
    return (Path.cwd() / "outputs" / f"{video_path.stem.removesuffix('_annotated')}_review.html")


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}


def workspace_root() -> Path:
    return Path.cwd().resolve()


def resolve_workspace_path(path_value: str) -> Optional[Path]:
    candidate = Path(path_value)
    if not candidate.is_absolute():
        candidate = workspace_root() / candidate
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    try:
        resolved.relative_to(workspace_root())
    except ValueError:
        return None
    return resolved


def workspace_relative_string(path: Path) -> Optional[str]:
    try:
        relative = path.resolve().relative_to(workspace_root())
    except ValueError:
        return None
    return relative.as_posix()


def workspace_url(path: Path) -> Optional[str]:
    relative = workspace_relative_string(path)
    if relative is None:
        return None
    return "/" + quote(relative, safe="/")


def run_cycle_analysis_for_package(package_path: Path, *, force: bool = False) -> Dict[str, object]:
    source_video, metrics, _, review_package = review_context_from_package(package_path)
    cycle_path, cycle_payload = load_or_create_cycle_analysis(
        source_video,
        metrics,
        review_package,
        package_path=package_path,
        force=force,
    )
    return {
        "video_name": source_video.name,
        "cycle_analysis_path": workspace_relative_string(cycle_path) or str(cycle_path.resolve()),
        "cycle_analysis": cycle_payload,
    }


def latest_review_package_map() -> Dict[Path, Dict[str, object]]:
    latest: Dict[Path, Dict[str, object]] = {}
    outputs_dir = workspace_root() / "outputs"
    if not outputs_dir.exists():
        return latest

    for package_path in outputs_dir.rglob("*_review_package.json"):
        try:
            package = load_review_package(package_path)
        except json.JSONDecodeError:
            continue
        source_path_value = package.get("source_video_path")
        if not isinstance(source_path_value, str) or not source_path_value:
            continue
        source_path = Path(source_path_value)
        if not source_path.exists():
            continue
        metrics_path = Path(package["metrics_csv_path"]) if isinstance(package.get("metrics_csv_path"), str) else None
        kinematics_path = Path(package["kinematics_csv_path"]) if isinstance(package.get("kinematics_csv_path"), str) else None
        if not ((metrics_path and metrics_path.exists()) or (kinematics_path and kinematics_path.exists())):
            continue

        resolved_source = source_path.resolve()
        package_entry = {
            "package_path": package_path.resolve(),
            "package": package,
            "updated_at": package_path.stat().st_mtime,
        }
        existing = latest.get(resolved_source)
        if existing is None or package_entry["updated_at"] > existing["updated_at"]:
            latest[resolved_source] = package_entry
    return latest


def build_library_payload() -> Dict[str, object]:
    videos_dir = workspace_root() / "videos"
    latest_packages = latest_review_package_map()
    all_video_paths: Dict[Path, None] = {}

    if videos_dir.exists():
        for video_path in sorted(videos_dir.iterdir()):
            if video_path.is_file() and video_path.suffix.lower() in VIDEO_EXTENSIONS:
                all_video_paths[video_path.resolve()] = None

    for source_path in latest_packages:
        all_video_paths[source_path] = None

    videos: List[Dict[str, object]] = []
    reviewable: List[Dict[str, object]] = []
    for video_path in sorted(all_video_paths, key=lambda path: path.name.lower()):
        relative_path = workspace_relative_string(video_path)
        if relative_path is None:
            continue
        package_entry = latest_packages.get(video_path.resolve())
        has_analysis = package_entry is not None
        video_item = {
            "video_name": video_path.name,
            "video_path": relative_path,
            "has_analysis": has_analysis,
            "package_path": workspace_relative_string(package_entry["package_path"]) if has_analysis else None,
        }
        videos.append(video_item)
        if has_analysis:
            reviewable.append(video_item)

    return {
        "videos": videos,
        "reviewable_videos": reviewable,
    }


def render_manager_html() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>RunMattics App</title>
  <style>
    :root {
      --bg: #f5f0e6;
      --panel: rgba(255, 252, 246, 0.94);
      --line: rgba(30, 41, 59, 0.12);
      --text: #1f2937;
      --muted: #5b6473;
      --accent: #005f73;
      --accent-soft: rgba(0, 95, 115, 0.14);
      --shadow: 0 24px 60px rgba(120, 108, 84, 0.16);
      --radius: 22px;
      --sidebar-width: 360px;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: "Avenir Next", "Segoe UI", "Trebuchet MS", sans-serif;
      color: var(--text);
      background:
        radial-gradient(circle at top left, rgba(254, 215, 170, 0.42), transparent 32%),
        radial-gradient(circle at top right, rgba(186, 230, 253, 0.45), transparent 28%),
        linear-gradient(180deg, #f9f6ef 0%, #efe7d8 100%);
    }
    .page {
      display: grid;
      grid-template-columns: minmax(280px, var(--sidebar-width)) 12px minmax(0, 1fr);
      column-gap: 0;
      padding: 16px;
      min-height: 100vh;
      align-items: stretch;
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      backdrop-filter: blur(14px);
    }
    .control-panel {
      grid-column: 1;
      padding: 18px 20px;
      display: grid;
      gap: 14px;
      align-content: start;
      height: calc(100vh - 32px);
      max-height: calc(100vh - 32px);
      overflow: auto;
    }
    .control-toolbar {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      margin-left: auto;
    }
    .toggle-button {
      padding: 8px 12px;
      background: rgba(255, 255, 255, 0.72);
      border: 1px solid rgba(0, 95, 115, 0.14);
      color: var(--accent);
    }
    .control-header h1 {
      margin: 0;
      font-size: clamp(1.4rem, 2vw, 2rem);
      letter-spacing: -0.03em;
    }
    .control-header p {
      margin: 6px 0 0;
      color: var(--muted);
    }
    .control-header {
      display: flex;
      gap: 12px;
      align-items: flex-start;
    }
    .control-grid {
      display: grid;
      gap: 14px;
      grid-template-columns: 1fr;
    }
    .control-card {
      border: 1px solid rgba(30, 41, 59, 0.08);
      border-radius: 18px;
      background: rgba(255, 255, 255, 0.72);
      padding: 14px;
      display: grid;
      gap: 12px;
    }
    .control-card h2 {
      margin: 0;
      font-size: 1rem;
    }
    .control-card p {
      margin: 0;
      color: var(--muted);
      font-size: 0.9rem;
    }
    .row {
      display: grid;
      gap: 10px;
      grid-template-columns: minmax(0, 1fr) auto;
      align-items: center;
    }
    .field {
      display: grid;
      gap: 6px;
    }
    .field label {
      font-size: 0.84rem;
      color: var(--muted);
    }
    select, input {
      width: 100%;
      border: 1px solid rgba(0, 95, 115, 0.16);
      background: #fff;
      border-radius: 12px;
      padding: 10px 12px;
      font: inherit;
      color: var(--text);
    }
    button {
      border: 0;
      cursor: pointer;
      border-radius: 999px;
      padding: 10px 16px;
      font-weight: 600;
      background: var(--accent-soft);
      color: var(--accent);
      transition: transform 120ms ease, background 120ms ease, opacity 120ms ease;
    }
    button:hover:not(:disabled) {
      transform: translateY(-1px);
      background: rgba(0, 95, 115, 0.18);
    }
    button:disabled {
      opacity: 0.45;
      cursor: not-allowed;
    }
    .status {
      min-height: 1.4em;
      font-size: 0.9rem;
      color: var(--muted);
    }
    .workbench-divider {
      grid-column: 2;
      width: 12px;
      cursor: col-resize;
      position: relative;
      touch-action: none;
    }
    .workbench-divider::before {
      content: "";
      position: absolute;
      top: 12px;
      bottom: 12px;
      left: 50%;
      width: 4px;
      transform: translateX(-50%);
      border-radius: 999px;
      background: linear-gradient(180deg, rgba(0,95,115,0.08) 0%, rgba(0,95,115,0.22) 50%, rgba(0,95,115,0.08) 100%);
      transition: width 120ms ease, background 120ms ease;
    }
    .workbench-divider:hover::before,
    .workbench-divider.is-dragging::before {
      width: 6px;
      background: linear-gradient(180deg, rgba(0,95,115,0.16) 0%, rgba(0,95,115,0.42) 50%, rgba(0,95,115,0.16) 100%);
    }
    .viewer-panel {
      grid-column: 3;
      overflow: hidden;
      min-height: 0;
      height: calc(100vh - 32px);
      max-height: calc(100vh - 32px);
      display: grid;
      grid-template-rows: auto minmax(0, 1fr);
      gap: 0;
    }
    .viewer-toolbar {
      padding: 12px 16px 0;
      display: flex;
      align-items: center;
      gap: 10px;
      min-height: 0;
    }
    .viewer-toolbar .status {
      min-height: 0;
    }
    .viewer-toolbar button[hidden] {
      display: none;
    }
    iframe {
      border: 0;
      width: 100%;
      height: 100%;
      display: block;
      background: rgba(255,255,255,0.48);
    }
    .page.is-collapsed {
      grid-template-columns: 0 0 minmax(0, 1fr);
    }
    .page.is-collapsed .control-panel,
    .page.is-collapsed .workbench-divider {
      display: none;
    }
    @media (max-width: 960px) {
      .page { grid-template-columns: 1fr; row-gap: 14px; }
      .control-panel,
      .viewer-panel {
        grid-column: 1;
        height: auto;
        max-height: none;
      }
      .viewer-panel {
        height: min(72vh, 900px);
        max-height: min(72vh, 900px);
      }
      .workbench-divider { display: none; }
    }
  </style>
</head>
<body>
  <div class="page" id="managerPage">
    <section class="panel control-panel" id="managerSidebar">
      <div class="control-header">
        <div>
          <h1>RunMattics Browser App</h1>
          <p>Analyze and review from a compact side panel. Drag the divider to resize it or collapse it once the review is open.</p>
        </div>
        <div class="control-toolbar">
          <button class="toggle-button" id="toggleSidebarButton" type="button">Collapse</button>
        </div>
      </div>
      <div class="control-grid">
        <div class="control-card">
          <div>
            <h2>Analyze Video</h2>
            <p>Select a source clip and launch MediaPipe analysis from the browser UI.</p>
          </div>
          <div class="row">
            <div class="field">
              <label for="analyzeVideoSelect">Source video</label>
              <select id="analyzeVideoSelect"></select>
            </div>
            <div class="field" style="width: 120px;">
              <label for="heightInput">Height cm</label>
              <input id="heightInput" type="number" value="175" min="1" step="0.1">
            </div>
          </div>
          <div class="row">
            <div class="status" id="analyzeStatus"></div>
            <button id="analyzeButton" type="button">Analyze</button>
          </div>
        </div>
        <div class="control-card">
          <div>
            <h2>Review Video</h2>
            <p>Only videos with a completed analysis appear here. Choose one and load the reviewer.</p>
          </div>
          <div class="row">
            <div class="field">
              <label for="reviewVideoSelect">Analyzed video</label>
              <select id="reviewVideoSelect"></select>
            </div>
            <button id="reviewButton" type="button">Open Review</button>
          </div>
          <div class="status" id="reviewStatus"></div>
        </div>
      </div>
    </section>
    <div class="workbench-divider" id="managerDivider" aria-hidden="true"></div>
    <section class="panel viewer-panel">
      <div class="viewer-toolbar">
        <button class="toggle-button" id="showSidebarButton" type="button" hidden>Library</button>
        <div class="status" id="viewerStatus">Select a reviewed clip or run analysis to open the reviewer.</div>
      </div>
      <iframe id="reviewFrame" title="RunMattics review"></iframe>
    </section>
  </div>
  <script>
    const analyzeVideoSelect = document.getElementById("analyzeVideoSelect");
    const reviewVideoSelect = document.getElementById("reviewVideoSelect");
    const heightInput = document.getElementById("heightInput");
    const analyzeButton = document.getElementById("analyzeButton");
    const reviewButton = document.getElementById("reviewButton");
    const analyzeStatus = document.getElementById("analyzeStatus");
    const reviewStatus = document.getElementById("reviewStatus");
    const reviewFrame = document.getElementById("reviewFrame");
    const managerPage = document.getElementById("managerPage");
    const managerDivider = document.getElementById("managerDivider");
    const toggleSidebarButton = document.getElementById("toggleSidebarButton");
    const showSidebarButton = document.getElementById("showSidebarButton");
    const viewerStatus = document.getElementById("viewerStatus");
    let library = { videos: [], reviewable_videos: [] };
    const sidebarWidthStorageKey = "runmattics-manager-sidebar-width";
    const sidebarCollapsedStorageKey = "runmattics-manager-sidebar-collapsed";

    function setStatus(target, message) {
      target.textContent = message || "";
    }

    function sidebarWidthBounds() {
      const viewportWidth = Math.max(window.innerWidth || 0, 960);
      return {
        minimum: 280,
        maximum: Math.max(320, Math.min(viewportWidth - 420, viewportWidth * 0.56))
      };
    }

    function applySidebarWidth(widthValue, persist = false) {
      if (!managerPage || window.innerWidth <= 960) {
        managerPage?.style.removeProperty("--sidebar-width");
        return;
      }
      const bounds = sidebarWidthBounds();
      const width = Math.min(Math.max(Number(widthValue) || 360, bounds.minimum), bounds.maximum);
      managerPage.style.setProperty("--sidebar-width", `${Math.round(width)}px`);
      if (persist) {
        window.localStorage?.setItem(sidebarWidthStorageKey, `${Math.round(width)}`);
      }
    }

    function setSidebarCollapsed(collapsed, persist = true) {
      if (!managerPage) {
        return;
      }
      managerPage.classList.toggle("is-collapsed", Boolean(collapsed) && window.innerWidth > 960);
      toggleSidebarButton.textContent = managerPage.classList.contains("is-collapsed") ? "Expand" : "Collapse";
      showSidebarButton.hidden = !managerPage.classList.contains("is-collapsed");
      if (persist) {
        window.localStorage?.setItem(sidebarCollapsedStorageKey, managerPage.classList.contains("is-collapsed") ? "1" : "0");
      }
    }

    function initializeSidebarLayout() {
      const storedWidth = window.localStorage?.getItem(sidebarWidthStorageKey);
      if (storedWidth) {
        applySidebarWidth(parseFloat(storedWidth), false);
      } else {
        applySidebarWidth(360, false);
      }
      const shouldCollapse = window.localStorage?.getItem(sidebarCollapsedStorageKey) === "1";
      setSidebarCollapsed(shouldCollapse, false);
    }

    function fillSelect(select, items, valueKey, labelKey, emptyLabel) {
      select.innerHTML = "";
      if (!items.length) {
        const option = document.createElement("option");
        option.value = "";
        option.textContent = emptyLabel;
        select.appendChild(option);
        select.disabled = true;
        return;
      }
      select.disabled = false;
      items.forEach((item) => {
        const option = document.createElement("option");
        option.value = item[valueKey] || "";
        option.textContent = item[labelKey] || item[valueKey] || "";
        select.appendChild(option);
      });
    }

    async function refreshLibrary(selectReview = true) {
      const response = await fetch("/api/library");
      if (!response.ok) {
        throw new Error("Unable to load video library.");
      }
      library = await response.json();
      fillSelect(analyzeVideoSelect, library.videos || [], "video_path", "video_name", "No videos found");
      fillSelect(reviewVideoSelect, library.reviewable_videos || [], "package_path", "video_name", "No analyzed videos available");
      reviewButton.disabled = reviewVideoSelect.disabled;
      viewerStatus.textContent = reviewVideoSelect.disabled
        ? "Analyze a clip to populate the reviewer."
        : "Review ready. Open any analyzed clip from the list.";
      if (selectReview && !reviewVideoSelect.disabled) {
        loadReview();
      } else if (reviewVideoSelect.disabled) {
        reviewFrame.src = "about:blank";
      }
    }

    async function analyzeSelectedVideo() {
      const videoPath = analyzeVideoSelect.value;
      if (!videoPath) {
        return;
      }
      const heightValue = parseFloat(heightInput.value || "175");
      analyzeButton.disabled = true;
      setStatus(analyzeStatus, "Running analysis...");
      try {
        const response = await fetch("/api/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            video_path: videoPath,
            person_height_cm: Number.isFinite(heightValue) ? heightValue : 175
          })
        });
        const payload = await response.json();
        if (!response.ok) {
          throw new Error(payload.error || "Analysis failed.");
        }
        setStatus(analyzeStatus, `Analysis ready for ${payload.video_name}.`);
        await refreshLibrary(false);
        if (payload.package_path) {
          reviewVideoSelect.value = payload.package_path;
          loadReview();
        }
      } catch (error) {
        setStatus(analyzeStatus, error.message || "Analysis failed.");
      } finally {
        analyzeButton.disabled = false;
      }
    }

    function loadReview() {
      const packagePath = reviewVideoSelect.value;
      if (!packagePath) {
        reviewButton.disabled = true;
        setStatus(reviewStatus, "No analyzed videos available yet.");
        viewerStatus.textContent = "No analyzed videos available yet.";
        reviewFrame.src = "about:blank";
        return;
      }
      reviewButton.disabled = false;
      setStatus(reviewStatus, "Loading review...");
       viewerStatus.textContent = "Loading review...";
      reviewFrame.src = `/review-page?package=${encodeURIComponent(packagePath)}`;
    }

    reviewFrame.addEventListener("load", () => {
      if (reviewFrame.src && reviewFrame.src !== "about:blank") {
        setStatus(reviewStatus, "Review loaded.");
        viewerStatus.textContent = "Review loaded.";
      }
    });
    analyzeButton.addEventListener("click", analyzeSelectedVideo);
    reviewButton.addEventListener("click", loadReview);
    reviewVideoSelect.addEventListener("change", loadReview);
    refreshLibrary().catch((error) => {
      setStatus(analyzeStatus, error.message || "Unable to initialize app.");
      setStatus(reviewStatus, error.message || "Unable to initialize app.");
    });
  </script>
</body>
</html>"""


def review_context_from_package(package_path: Path) -> Tuple[Path, pd.DataFrame, List[MetricDefinition], Dict[str, object]]:
    review_package = load_review_package(package_path)
    source_video_value = review_package.get("source_video_path")
    if not isinstance(source_video_value, str) or not source_video_value:
        raise FileNotFoundError(f"Review package does not contain a source video path: {package_path}")
    source_video = Path(source_video_value)
    if not source_video.exists():
        raise FileNotFoundError(f"Source video not found for package: {package_path}")
    return load_review_context(source_video, package_arg=package_path)


def run_analysis_for_video(video_path: Path, person_height_cm: Optional[float]) -> Dict[str, object]:
    from runner_biomechanics import analyze_video

    namespace = argparse.Namespace(
        video=video_path,
        output_dir=Path("outputs"),
        model_variant="full",
        model_path=None,
        person_height_cm=person_height_cm,
        min_keypoint_confidence=0.35,
        mask_threshold=0.35,
        write_preview_video=False,
    )
    analyze_video(namespace)
    package_path = Path("outputs") / f"{video_path.stem}_review_package.json"
    if not package_path.exists():
        raise FileNotFoundError(f"Analysis completed but review package was not created for {video_path.name}.")
    relative_package = workspace_relative_string(package_path.resolve())
    return {
        "video_name": video_path.name,
        "package_path": relative_package,
    }


class ReviewAppHandler(SimpleHTTPRequestHandler):
    server_version = "RunMatticsReviewApp/1.0"

    def log_message(self, format: str, *args) -> None:
        return

    def _send_json(self, payload: Dict[str, object], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(to_js_compatible(payload)).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html_text: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = html_text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_html(render_manager_html())
            return
        if parsed.path == "/api/library":
            self._send_json(build_library_payload())
            return
        if parsed.path == "/review-page":
            params = parse_qs(parsed.query)
            package_value = params.get("package", [""])[0]
            package_path = resolve_workspace_path(package_value)
            if package_path is None or not package_path.exists():
                self._send_html("<h1>Review package not found.</h1>", HTTPStatus.NOT_FOUND)
                return
            try:
                source_video, metrics, metric_definitions, review_package = review_context_from_package(package_path)
                video_url = workspace_url(source_video)
                if video_url is None:
                    raise FileNotFoundError("Source video is outside the workspace.")
                app_data = build_dashboard_app_data(
                    f"RunMattics Review - {source_video.name}",
                    source_video,
                    metrics,
                    metric_definitions,
                    review_package,
                    video_src=video_url,
                    review_package_path=package_path,
                )
                self._send_html(render_dashboard_document(f"RunMattics Review - {source_video.name}", app_data))
            except Exception as exc:
                self._send_html(f"<h1>Unable to load review.</h1><p>{exc}</p>", HTTPStatus.BAD_REQUEST)
            return

        return super().do_GET()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path not in {"/api/analyze", "/api/cycle-analysis"}:
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(content_length) or b"{}")
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON payload."}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/cycle-analysis":
            package_value = str(payload.get("package_path", ""))
            package_path = resolve_workspace_path(package_value)
            if package_path is None or not package_path.exists():
                self._send_json({"error": "Review package could not be resolved."}, HTTPStatus.BAD_REQUEST)
                return
            force_value = bool(payload.get("force"))
            try:
                result = run_cycle_analysis_for_package(package_path, force=force_value)
                self._send_json(result)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        video_value = str(payload.get("video_path", ""))
        video_path = resolve_workspace_path(video_value)
        if video_path is None or not video_path.exists() or video_path.suffix.lower() not in VIDEO_EXTENSIONS:
            self._send_json({"error": "Selected video could not be resolved."}, HTTPStatus.BAD_REQUEST)
            return

        person_height_value = payload.get("person_height_cm")
        person_height_cm = None
        if person_height_value not in (None, ""):
            try:
                person_height_cm = float(person_height_value)
            except (TypeError, ValueError):
                self._send_json({"error": "Height must be numeric."}, HTTPStatus.BAD_REQUEST)
                return

        try:
            result = run_analysis_for_video(video_path, person_height_cm)
            self._send_json(result)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)


def serve_browser_app(host: str, port: int, open_browser: bool) -> None:
    handler = partial(ReviewAppHandler, directory=str(workspace_root()))
    with ThreadingHTTPServer((host, port), handler) as httpd:
        url = f"http://{host}:{port}/"
        print(f"RunMattics app: {url}")
        if open_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("RunMattics app stopped.")


def main() -> None:
    args = parse_args()
    static_mode = (
        args.static_html
        or args.video is not None
        or args.output_html is not None
        or args.package is not None
        or args.csv is not None
        or args.metrics_csv is not None
    )
    if not static_mode:
        serve_browser_app(args.host, args.port, not args.no_open_browser)
        return

    video_path = resolve_review_video(args.video)
    source_video, metrics, metric_definitions, review_package = load_review_context(
        video_path,
        package_arg=args.package,
        kinematics_arg=args.csv,
        metrics_arg=args.metrics_csv,
    )
    output_html = build_output_html_path(source_video, args.output_html)
    rendered_path = render_dashboard_html(
        f"RunMattics Review - {source_video.name}",
        source_video,
        output_html,
        metrics,
        metric_definitions,
        review_package,
        review_package_path=infer_package_path(source_video, args.package),
    )

    print(f"Review dashboard: {rendered_path}")
    if not args.no_open_browser:
        webbrowser.open(rendered_path.resolve().as_uri())


if __name__ == "__main__":
    main()
