from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


Point = Tuple[float, float]


@dataclass(frozen=True)
class SegmentDefinition:
    name: str
    start: str
    end: str
    com_fraction_from_start: float
    mass_fraction: float


SEGMENTS: List[SegmentDefinition] = [
    SegmentDefinition("left_upper_arm", "left_shoulder", "left_elbow", 0.436, 0.0271),
    SegmentDefinition("right_upper_arm", "right_shoulder", "right_elbow", 0.436, 0.0271),
    SegmentDefinition("left_forearm", "left_elbow", "left_wrist", 0.430, 0.0162),
    SegmentDefinition("right_forearm", "right_elbow", "right_wrist", 0.430, 0.0162),
    SegmentDefinition("left_hand", "left_wrist", "left_hand", 0.506, 0.0061),
    SegmentDefinition("right_hand", "right_wrist", "right_hand", 0.506, 0.0061),
    SegmentDefinition("left_foot", "left_heel", "left_toe", 0.50, 0.0145),
    SegmentDefinition("right_foot", "right_heel", "right_toe", 0.50, 0.0145),
    SegmentDefinition("left_shank", "left_knee", "left_ankle", 0.433, 0.0465),
    SegmentDefinition("right_shank", "right_knee", "right_ankle", 0.433, 0.0465),
    SegmentDefinition("left_thigh", "left_hip", "left_knee", 0.433, 0.1000),
    SegmentDefinition("right_thigh", "right_hip", "right_knee", 0.433, 0.1000),
    SegmentDefinition("pelvis", "pelvis_left", "pelvis_right", 0.50, 0.1420),
    SegmentDefinition("trunk", "mid_hip", "mid_shoulder", 0.50, 0.3550),
    SegmentDefinition("head", "mid_shoulder", "head_top", 0.50, 0.0810),
]


ROTATION_COLUMNS = [f"{segment.name}_rotation_deg" for segment in SEGMENTS]
JOINT_ANGLE_COLUMNS = [
    "left_knee_flexion_deg",
    "right_knee_flexion_deg",
    "left_hip_flexion_deg",
    "right_hip_flexion_deg",
    "left_ankle_angle_deg",
    "right_ankle_angle_deg",
    "left_elbow_flexion_deg",
    "right_elbow_flexion_deg",
    "trunk_lean_deg",
    "pelvis_tilt_deg",
    "leg_separation_deg",
]


def interpolate_point(start: Point, end: Point, fraction: float) -> Point:
    return (
        start[0] + (end[0] - start[0]) * fraction,
        start[1] + (end[1] - start[1]) * fraction,
    )


def distance(point_a: Point, point_b: Point) -> float:
    return math.hypot(point_b[0] - point_a[0], point_b[1] - point_a[1])


def angle_degrees(start: Point, end: Point) -> float:
    return math.degrees(math.atan2(end[1] - start[1], end[0] - start[0]))


def average_points(*points: Point) -> Point:
    array = np.array(points, dtype=np.float64)
    return float(array[:, 0].mean()), float(array[:, 1].mean())


def wrap_angle_delta(delta_degrees: float) -> float:
    return ((delta_degrees + 180.0) % 360.0) - 180.0


def joint_angle_degrees(point_a: Point, vertex: Point, point_c: Point) -> float:
    vector_a = np.array(point_a, dtype=np.float64) - np.array(vertex, dtype=np.float64)
    vector_c = np.array(point_c, dtype=np.float64) - np.array(vertex, dtype=np.float64)
    norm_a = np.linalg.norm(vector_a)
    norm_c = np.linalg.norm(vector_c)
    if norm_a <= 1e-6 or norm_c <= 1e-6:
        return float("nan")
    cosine = float(np.dot(vector_a, vector_c) / (norm_a * norm_c))
    cosine = max(-1.0, min(1.0, cosine))
    return float(math.degrees(math.acos(cosine)))


def flexion_angle_degrees(point_a: Point, vertex: Point, point_c: Point) -> float:
    interior_angle = joint_angle_degrees(point_a, vertex, point_c)
    if math.isnan(interior_angle):
        return float("nan")
    return float(180.0 - interior_angle)


def infer_facing_direction(
    keypoints: Dict[str, Point],
    previous_mid_hip: Optional[Point],
) -> float:
    mid_hip = keypoints.get("mid_hip")
    if previous_mid_hip is not None and mid_hip is not None:
        dx = mid_hip[0] - previous_mid_hip[0]
        if abs(dx) > 1.0:
            return 1.0 if dx >= 0 else -1.0

    if "nose" in keypoints and mid_hip is not None:
        dx = keypoints["nose"][0] - mid_hip[0]
        if abs(dx) > 1.0:
            return 1.0 if dx >= 0 else -1.0

    if {"right_shoulder", "left_shoulder"}.issubset(keypoints):
        shoulder_dx = keypoints["right_shoulder"][0] - keypoints["left_shoulder"][0]
        if abs(shoulder_dx) > 1.0:
            return 1.0 if shoulder_dx >= 0 else -1.0

    if {"right_ankle", "left_ankle"}.issubset(keypoints):
        ankle_dx = keypoints["right_ankle"][0] - keypoints["left_ankle"][0]
        if abs(ankle_dx) > 1.0:
            return 1.0 if ankle_dx >= 0 else -1.0

    return 1.0


def estimate_foot_points(
    ankle: Point,
    knee: Point,
    facing_direction: float,
) -> Tuple[Point, Point]:
    shank_length = max(distance(knee, ankle), 1.0)
    toe = (ankle[0] + facing_direction * shank_length * 0.35, ankle[1] + shank_length * 0.02)
    heel = (ankle[0] - facing_direction * shank_length * 0.15, ankle[1] + shank_length * 0.02)
    return heel, toe


def build_segment_lookup(segments: Iterable[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    return {segment["segment"]: segment for segment in segments}


def has_keypoints(keypoints: Dict[str, Point], *names: str) -> bool:
    return all(name in keypoints for name in names)


def compute_joint_metrics(
    keypoints: Dict[str, Point],
    facing_direction: float,
) -> Dict[str, float]:
    ankle_mid = (
        average_points(keypoints["left_ankle"], keypoints["right_ankle"])
        if has_keypoints(keypoints, "left_ankle", "right_ankle")
        else (float("nan"), float("nan"))
    )

    trunk_lean = float("nan")
    if has_keypoints(keypoints, "mid_shoulder", "mid_hip"):
        trunk_dx = keypoints["mid_shoulder"][0] - keypoints["mid_hip"][0]
        trunk_dy = keypoints["mid_shoulder"][1] - keypoints["mid_hip"][1]
        trunk_lean = math.degrees(
            math.atan2(trunk_dx * facing_direction, max(abs(trunk_dy), 1e-6))
        )

    pelvis_tilt = float("nan")
    if has_keypoints(keypoints, "left_hip", "right_hip"):
        pelvis_dx = keypoints["right_hip"][0] - keypoints["left_hip"][0]
        pelvis_dy = keypoints["right_hip"][1] - keypoints["left_hip"][1]
        pelvis_tilt = math.degrees(math.atan2(pelvis_dy, max(abs(pelvis_dx), 1e-6)))

    return {
        "body_height_px": distance(keypoints["head_top"], ankle_mid)
        if has_keypoints(keypoints, "head_top", "left_ankle", "right_ankle")
        else float("nan"),
        "left_knee_flexion_deg": flexion_angle_degrees(
            keypoints["left_hip"], keypoints["left_knee"], keypoints["left_ankle"]
        )
        if has_keypoints(keypoints, "left_hip", "left_knee", "left_ankle")
        else float("nan"),
        "right_knee_flexion_deg": flexion_angle_degrees(
            keypoints["right_hip"], keypoints["right_knee"], keypoints["right_ankle"]
        )
        if has_keypoints(keypoints, "right_hip", "right_knee", "right_ankle")
        else float("nan"),
        "left_hip_flexion_deg": flexion_angle_degrees(
            keypoints["mid_shoulder"], keypoints["left_hip"], keypoints["left_knee"]
        )
        if has_keypoints(keypoints, "mid_shoulder", "left_hip", "left_knee")
        else float("nan"),
        "right_hip_flexion_deg": flexion_angle_degrees(
            keypoints["mid_shoulder"], keypoints["right_hip"], keypoints["right_knee"]
        )
        if has_keypoints(keypoints, "mid_shoulder", "right_hip", "right_knee")
        else float("nan"),
        "left_ankle_angle_deg": joint_angle_degrees(
            keypoints["left_knee"], keypoints["left_ankle"], keypoints["left_toe"]
        )
        if has_keypoints(keypoints, "left_knee", "left_ankle", "left_toe")
        else float("nan"),
        "right_ankle_angle_deg": joint_angle_degrees(
            keypoints["right_knee"], keypoints["right_ankle"], keypoints["right_toe"]
        )
        if has_keypoints(keypoints, "right_knee", "right_ankle", "right_toe")
        else float("nan"),
        "left_elbow_flexion_deg": flexion_angle_degrees(
            keypoints["left_shoulder"], keypoints["left_elbow"], keypoints["left_wrist"]
        )
        if has_keypoints(keypoints, "left_shoulder", "left_elbow", "left_wrist")
        else float("nan"),
        "right_elbow_flexion_deg": flexion_angle_degrees(
            keypoints["right_shoulder"], keypoints["right_elbow"], keypoints["right_wrist"]
        )
        if has_keypoints(keypoints, "right_shoulder", "right_elbow", "right_wrist")
        else float("nan"),
        "trunk_lean_deg": trunk_lean,
        "pelvis_tilt_deg": pelvis_tilt,
        "leg_separation_deg": joint_angle_degrees(
            keypoints["left_knee"], keypoints["mid_hip"], keypoints["right_knee"]
        )
        if has_keypoints(keypoints, "left_knee", "mid_hip", "right_knee")
        else float("nan"),
        "ankle_span_px": distance(keypoints["left_ankle"], keypoints["right_ankle"])
        if has_keypoints(keypoints, "left_ankle", "right_ankle")
        else float("nan"),
        "ankle_span_x_px": abs(keypoints["right_ankle"][0] - keypoints["left_ankle"][0])
        if has_keypoints(keypoints, "left_ankle", "right_ankle")
        else float("nan"),
        "toe_span_x_px": abs(keypoints["right_toe"][0] - keypoints["left_toe"][0])
        if has_keypoints(keypoints, "left_toe", "right_toe")
        else float("nan"),
        "wrist_span_px": distance(keypoints["left_wrist"], keypoints["right_wrist"])
        if has_keypoints(keypoints, "left_wrist", "right_wrist")
        else float("nan"),
        "pelvis_to_ankle_mid_px": distance(keypoints["mid_hip"], ankle_mid)
        if has_keypoints(keypoints, "mid_hip", "left_ankle", "right_ankle")
        else float("nan"),
    }


def build_frame_metrics_record(
    frame_idx: int,
    time_s: float,
    keypoints: Dict[str, Point],
    segments: Iterable[Dict[str, float]],
    whole_body_com: Optional[Point],
    scale_cm_per_pixel: Optional[float],
    facing_direction: float,
) -> Dict[str, float]:
    segment_lookup = build_segment_lookup(segments)
    record: Dict[str, float] = {
        "frame": frame_idx,
        "time_s": time_s,
        "facing_direction": facing_direction,
        "scale_cm_per_pixel": scale_cm_per_pixel if scale_cm_per_pixel is not None else np.nan,
        "whole_body_com_x_px": whole_body_com[0] if whole_body_com is not None else np.nan,
        "whole_body_com_y_px": whole_body_com[1] if whole_body_com is not None else np.nan,
    }

    for point_name, point in keypoints.items():
        record[f"{point_name}_x_px"] = point[0]
        record[f"{point_name}_y_px"] = point[1]

    for segment_name, segment in segment_lookup.items():
        record[f"{segment_name}_length_px"] = segment["length_px"]
        record[f"{segment_name}_rotation_deg"] = segment["rotation_deg"]
        if "com_x_px" in segment and "com_y_px" in segment:
            record[f"{segment_name}_com_x_px"] = segment["com_x_px"]
            record[f"{segment_name}_com_y_px"] = segment["com_y_px"]

    record.update(compute_joint_metrics(keypoints, facing_direction))
    return record


def compute_metric_derivative(
    series: pd.Series,
    time_s: pd.Series,
    *,
    wrap_angles: bool = False,
) -> pd.Series:
    delta = series.diff()
    if wrap_angles:
        delta = delta.map(lambda value: wrap_angle_delta(float(value)) if pd.notna(value) else np.nan)
    dt = time_s.diff().replace(0, np.nan)
    return delta / dt


def add_scale_converted_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
    if "scale_cm_per_pixel" not in dataframe.columns:
        return dataframe

    scale_series = dataframe["scale_cm_per_pixel"]
    if scale_series.dropna().empty:
        return dataframe

    suffix_pairs = [
        ("_velocity_x_px_s", "_velocity_x_cm_s"),
        ("_velocity_y_px_s", "_velocity_y_cm_s"),
        ("_forward_velocity_px_s", "_forward_velocity_cm_s"),
        ("_upward_velocity_px_s", "_upward_velocity_cm_s"),
        ("_speed_px_s", "_speed_cm_s"),
        ("_progress_px", "_progress_cm"),
        ("_oscillation_px", "_oscillation_cm"),
        ("_clearance_px", "_clearance_cm"),
        ("_span_px", "_span_cm"),
        ("_distance_px", "_distance_cm"),
        ("_length_px", "_length_cm"),
        ("_x_px", "_x_cm"),
        ("_y_px", "_y_cm"),
    ]

    converted_columns: Dict[str, pd.Series] = {}
    for column_name in list(dataframe.columns):
        if column_name == "scale_cm_per_pixel":
            continue
        if not pd.api.types.is_numeric_dtype(dataframe[column_name]):
            continue
        for source_suffix, target_suffix in suffix_pairs:
            if column_name.endswith(source_suffix):
                target_name = column_name[: -len(source_suffix)] + target_suffix
                if target_name not in dataframe.columns and target_name not in converted_columns:
                    converted_columns[target_name] = dataframe[column_name] * scale_series
                break

    if not converted_columns:
        return dataframe

    converted_frame = pd.DataFrame(converted_columns, index=dataframe.index)
    return pd.concat([dataframe, converted_frame], axis=1)


def annotate_support_metrics(dataframe: pd.DataFrame) -> pd.DataFrame:
    required_columns = {
        "left_ankle_y_px",
        "right_ankle_y_px",
        "left_toe_y_px",
        "right_toe_y_px",
        "left_shank_length_px",
        "right_shank_length_px",
    }
    if not required_columns.issubset(dataframe.columns):
        return dataframe

    foot_y_left = dataframe[["left_ankle_y_px", "left_toe_y_px"]].max(axis=1)
    foot_y_right = dataframe[["right_ankle_y_px", "right_toe_y_px"]].max(axis=1)
    median_shank_length = float(
        pd.concat(
            [dataframe["left_shank_length_px"], dataframe["right_shank_length_px"]],
            ignore_index=True,
        ).median()
    )
    ground_tolerance = max(4.0, median_shank_length * 0.08)
    dominance_tolerance = max(2.0, median_shank_length * 0.04)

    left_ground_level = float(np.nanpercentile(foot_y_left.to_numpy(dtype=np.float64), 90))
    right_ground_level = float(np.nanpercentile(foot_y_right.to_numpy(dtype=np.float64), 90))

    left_contact = (foot_y_left >= left_ground_level - ground_tolerance) & (
        foot_y_left >= foot_y_right - dominance_tolerance
    )
    right_contact = (foot_y_right >= right_ground_level - ground_tolerance) & (
        foot_y_right >= foot_y_left - dominance_tolerance
    )

    dataframe["left_contact"] = left_contact.astype(int)
    dataframe["right_contact"] = right_contact.astype(int)
    dataframe["double_support"] = (left_contact & right_contact).astype(int)
    dataframe["flight_phase"] = (~left_contact & ~right_contact).astype(int)
    dataframe["support_bias"] = dataframe["left_contact"] - dataframe["right_contact"]

    support_phase = np.where(
        left_contact & right_contact,
        "double",
        np.where(left_contact, "left", np.where(right_contact, "right", "flight")),
    )
    dataframe["support_phase"] = support_phase

    left_strike = left_contact & ~left_contact.shift(1, fill_value=False)
    right_strike = right_contact & ~right_contact.shift(1, fill_value=False)
    dataframe["left_foot_strike"] = left_strike.astype(int)
    dataframe["right_foot_strike"] = right_strike.astype(int)

    duration_s = float(dataframe["time_s"].iloc[-1] - dataframe["time_s"].iloc[0]) if len(dataframe) > 1 else 0.0
    step_count = int(left_strike.sum() + right_strike.sum())
    cadence_spm = np.nan
    if duration_s > 0.0 and step_count > 1:
        cadence_spm = step_count / duration_s * 60.0
    dataframe["estimated_cadence_spm"] = cadence_spm

    dataframe["left_toe_clearance_px"] = left_ground_level - dataframe["left_toe_y_px"]
    dataframe["right_toe_clearance_px"] = right_ground_level - dataframe["right_toe_y_px"]
    dataframe["swing_toe_clearance_px"] = np.where(
        dataframe["support_phase"] == "left",
        dataframe["right_toe_clearance_px"],
        np.where(
            dataframe["support_phase"] == "right",
            dataframe["left_toe_clearance_px"],
            np.maximum(dataframe["left_toe_clearance_px"], dataframe["right_toe_clearance_px"]),
        ),
    )

    return dataframe


def postprocess_frame_metrics(frame_metrics: pd.DataFrame) -> pd.DataFrame:
    if frame_metrics.empty:
        return frame_metrics

    dataframe = frame_metrics.sort_values("frame").drop_duplicates("frame").reset_index(drop=True)
    time_s = dataframe["time_s"]
    derived_columns: Dict[str, pd.Series] = {}
    clip_facing_direction = (
        float(np.sign(dataframe["facing_direction"].median()))
        if "facing_direction" in dataframe.columns and dataframe["facing_direction"].dropna().size
        else 1.0
    )
    if clip_facing_direction == 0.0:
        clip_facing_direction = 1.0

    if {"whole_body_com_x_px", "whole_body_com_y_px"}.issubset(dataframe.columns):
        whole_body_velocity_x = compute_metric_derivative(
            dataframe["whole_body_com_x_px"],
            time_s,
        )
        whole_body_velocity_y = compute_metric_derivative(
            dataframe["whole_body_com_y_px"],
            time_s,
        )
        whole_body_speed = np.hypot(
            whole_body_velocity_x,
            whole_body_velocity_y,
        )
        whole_body_forward_velocity = whole_body_velocity_x * clip_facing_direction
        whole_body_upward_velocity = -whole_body_velocity_y
        whole_body_motion_angle = pd.Series(
            np.degrees(
                np.arctan2(
                    whole_body_upward_velocity,
                    whole_body_forward_velocity,
                )
            ),
            index=dataframe.index,
        )
        stationary = whole_body_speed <= 1e-6
        whole_body_motion_angle.loc[stationary.fillna(False)] = np.nan
        center_y = float(dataframe["whole_body_com_y_px"].median())
        origin_x = float(dataframe["whole_body_com_x_px"].iloc[0])

        derived_columns["whole_body_com_velocity_x_px_s"] = whole_body_velocity_x
        derived_columns["whole_body_com_velocity_y_px_s"] = whole_body_velocity_y
        derived_columns["whole_body_com_speed_px_s"] = whole_body_speed
        derived_columns["whole_body_com_forward_velocity_px_s"] = whole_body_forward_velocity
        derived_columns["whole_body_com_upward_velocity_px_s"] = whole_body_upward_velocity
        derived_columns["whole_body_com_motion_angle_deg"] = whole_body_motion_angle
        derived_columns["whole_body_com_vertical_oscillation_px"] = center_y - dataframe["whole_body_com_y_px"]
        derived_columns["whole_body_com_forward_progress_px"] = (
            dataframe["whole_body_com_x_px"] - origin_x
        ) * clip_facing_direction

    for segment in SEGMENTS:
        prefix = segment.name
        com_x_column = f"{prefix}_com_x_px"
        com_y_column = f"{prefix}_com_y_px"
        if {com_x_column, com_y_column}.issubset(dataframe.columns):
            velocity_x_column = f"{prefix}_com_velocity_x_px_s"
            velocity_y_column = f"{prefix}_com_velocity_y_px_s"
            speed_column = f"{prefix}_com_speed_px_s"
            forward_column = f"{prefix}_com_forward_velocity_px_s"
            upward_column = f"{prefix}_com_upward_velocity_px_s"
            angle_column = f"{prefix}_com_motion_angle_deg"

            velocity_x = compute_metric_derivative(
                dataframe[com_x_column],
                time_s,
            )
            velocity_y = compute_metric_derivative(
                dataframe[com_y_column],
                time_s,
            )
            speed = np.hypot(
                velocity_x,
                velocity_y,
            )
            forward_velocity = velocity_x * clip_facing_direction
            upward_velocity = -velocity_y
            motion_angle = pd.Series(
                np.degrees(
                    np.arctan2(
                        upward_velocity,
                        forward_velocity,
                    )
                ),
                index=dataframe.index,
            )
            stationary = speed <= 1e-6
            motion_angle.loc[stationary.fillna(False)] = np.nan

            derived_columns[velocity_x_column] = velocity_x
            derived_columns[velocity_y_column] = velocity_y
            derived_columns[speed_column] = speed
            derived_columns[forward_column] = forward_velocity
            derived_columns[upward_column] = upward_velocity
            derived_columns[angle_column] = motion_angle

    for rotation_column in ROTATION_COLUMNS:
        if rotation_column in dataframe.columns:
            speed_column = rotation_column.removesuffix("_deg") + "_speed_deg_s"
            derived_columns[speed_column] = compute_metric_derivative(
                dataframe[rotation_column],
                time_s,
                wrap_angles=True,
            )

    for angle_column in JOINT_ANGLE_COLUMNS:
        if angle_column in dataframe.columns:
            speed_column = angle_column.removesuffix("_deg") + "_speed_deg_s"
            derived_columns[speed_column] = compute_metric_derivative(
                dataframe[angle_column],
                time_s,
            )

    if derived_columns:
        dataframe = pd.concat(
            [dataframe, pd.DataFrame(derived_columns, index=dataframe.index)],
            axis=1,
        )

    dataframe = annotate_support_metrics(dataframe)
    dataframe = add_scale_converted_columns(dataframe)

    return dataframe


def add_segment_rotation_speeds(kinematics: pd.DataFrame) -> pd.DataFrame:
    if kinematics.empty:
        return kinematics
    dataframe = kinematics.sort_values(["segment", "frame"]).reset_index(drop=True)
    time_deltas = dataframe.groupby("segment")["time_s"].diff().replace(0, np.nan)
    rotation_deltas = dataframe.groupby("segment")["segment_rotation_deg"].diff()
    rotation_deltas = rotation_deltas.map(
        lambda value: wrap_angle_delta(float(value)) if pd.notna(value) else np.nan
    )
    dataframe["segment_rotation_speed_deg_s"] = rotation_deltas / time_deltas
    return dataframe
