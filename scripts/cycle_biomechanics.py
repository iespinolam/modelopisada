from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import median
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from biomechanics_common import SEGMENTS


CYCLE_ANALYSIS_VERSION = 3
NORMALIZED_SAMPLE_COUNT = 101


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


def segment_label(segment_name: str) -> str:
    return SEGMENT_LABELS.get(segment_name, segment_name.replace("_", " ").title())


def _base_name_for_video(source_video: Path) -> str:
    return source_video.stem.removesuffix("_annotated")


def infer_cycle_analysis_path(
    source_video: Path,
    review_package: Optional[Dict[str, object]] = None,
) -> Path:
    if review_package is not None:
        candidate = review_package.get("cycle_analysis_path")
        if isinstance(candidate, str) and candidate:
            candidate_path = Path(candidate)
            if candidate_path.is_absolute():
                return candidate_path
    return (Path.cwd() / "outputs" / f"{_base_name_for_video(source_video)}_cycle_analysis.json").resolve()


def load_cycle_analysis(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _dependency_paths(review_package: Dict[str, object], package_path: Optional[Path]) -> List[Path]:
    dependencies: List[Path] = []
    if package_path is not None and package_path.exists():
        dependencies.append(package_path.resolve())
    for key in ("metrics_csv_path", "kinematics_csv_path"):
        value = review_package.get(key)
        if isinstance(value, str) and value:
            candidate = Path(value)
            if candidate.exists():
                dependencies.append(candidate.resolve())
    return dependencies


def _is_fresh(output_path: Path, review_package: Dict[str, object], package_path: Optional[Path]) -> bool:
    if not output_path.exists():
        return False
    output_mtime = output_path.stat().st_mtime
    for dependency in _dependency_paths(review_package, package_path):
        if dependency.stat().st_mtime > output_mtime:
            return False
    return True


def _update_review_package_cycle_path(package_path: Optional[Path], cycle_path: Path) -> None:
    if package_path is None or not package_path.exists():
        return
    try:
        package_payload = json.loads(package_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return
    cycle_path_value = str(cycle_path.resolve())
    if package_payload.get("cycle_analysis_path") == cycle_path_value:
        return
    package_payload["cycle_analysis_path"] = cycle_path_value
    package_path.write_text(json.dumps(package_payload, indent=2), encoding="utf-8")


def _infer_position_unit(metrics: pd.DataFrame) -> str:
    if {"whole_body_com_x_cm", "whole_body_com_y_cm", "body_height_cm"}.issubset(metrics.columns):
        return "cm"
    return "px"


def _point_column(point_name: str, axis: str, unit: str) -> str:
    return f"{point_name}_{axis}_{unit}"


def _segment_com_column(segment_name: str, axis: str, unit: str) -> str:
    return f"{segment_name}_com_{axis}_{unit}"


def _body_height_column(unit: str) -> str:
    return f"body_height_{unit}"


def _coerce_numeric(dataframe: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    coerced = dataframe.copy()
    for column_name in columns:
        if column_name in coerced.columns:
            coerced[column_name] = pd.to_numeric(coerced[column_name], errors="coerce")
    return coerced


def _trunk_length_series(metrics: pd.DataFrame, unit: str) -> np.ndarray:
    hip_x_column = _point_column("mid_hip", "x", unit)
    hip_y_column = _point_column("mid_hip", "y", unit)
    shoulder_x_column = _point_column("mid_shoulder", "x", unit)
    shoulder_y_column = _point_column("mid_shoulder", "y", unit)
    body_height_column = _body_height_column(unit)

    frame_count = len(metrics)
    if not {
        hip_x_column,
        hip_y_column,
        shoulder_x_column,
        shoulder_y_column,
    }.issubset(metrics.columns):
        if body_height_column in metrics.columns:
            body_height = pd.to_numeric(metrics[body_height_column], errors="coerce").to_numpy(dtype=np.float64)
            fallback = np.where(np.isfinite(body_height) & (body_height > 1e-6), body_height * 0.29, np.nan)
            fallback_series = pd.Series(fallback).interpolate(limit_direction="both").ffill().bfill()
            if fallback_series.notna().any():
                return fallback_series.to_numpy(dtype=np.float64)
        return np.ones(frame_count, dtype=np.float64)

    hip_x = pd.to_numeric(metrics[hip_x_column], errors="coerce").to_numpy(dtype=np.float64)
    hip_y = pd.to_numeric(metrics[hip_y_column], errors="coerce").to_numpy(dtype=np.float64)
    shoulder_x = pd.to_numeric(metrics[shoulder_x_column], errors="coerce").to_numpy(dtype=np.float64)
    shoulder_y = pd.to_numeric(metrics[shoulder_y_column], errors="coerce").to_numpy(dtype=np.float64)
    trunk_lengths = np.sqrt(np.square(shoulder_x - hip_x) + np.square(shoulder_y - hip_y))

    if body_height_column in metrics.columns:
        body_height = pd.to_numeric(metrics[body_height_column], errors="coerce").to_numpy(dtype=np.float64)
        fallback_lengths = np.where(np.isfinite(body_height) & (body_height > 1e-6), body_height * 0.29, np.nan)
        trunk_lengths = np.where(
            np.isfinite(trunk_lengths) & (trunk_lengths > 1e-6),
            trunk_lengths,
            fallback_lengths,
        )

    trunk_series = pd.Series(trunk_lengths).interpolate(limit_direction="both").ffill().bfill()
    if not trunk_series.notna().any():
        return np.ones(frame_count, dtype=np.float64)

    smoothed_lengths = _moving_average(trunk_series.to_numpy(dtype=np.float64), 5)
    valid_lengths = smoothed_lengths[np.isfinite(smoothed_lengths) & (smoothed_lengths > 1e-6)]
    if valid_lengths.size == 0:
        return np.ones(frame_count, dtype=np.float64)

    median_length = float(np.median(valid_lengths))
    mad = float(np.median(np.abs(valid_lengths - median_length)))
    if mad > 1e-9:
        spread = 1.4826 * mad
        lower_bound = max(median_length * 0.35, median_length - 3.0 * spread)
        upper_bound = median_length + 3.0 * spread
    else:
        lower_bound = median_length * 0.65
        upper_bound = median_length * 1.35

    clipped_lengths = np.clip(smoothed_lengths, lower_bound, upper_bound)
    clipped_lengths[~np.isfinite(clipped_lengths) | (clipped_lengths <= 1e-6)] = median_length if median_length > 1e-6 else 1.0
    return clipped_lengths


def _normalize_point(
    row: pd.Series,
    x_value: float,
    y_value: float,
    *,
    unit: str,
) -> Optional[List[float]]:
    com_x_column = f"whole_body_com_x_{unit}"
    com_y_column = f"whole_body_com_y_{unit}"
    if com_x_column not in row or com_y_column not in row:
        return None

    com_x = float(row[com_x_column])
    com_y = float(row[com_y_column])
    if not all(np.isfinite([x_value, y_value, com_x, com_y])):
        return None

    trunk_length_value = float(row.get("_cycle_trunk_length", np.nan))
    if not np.isfinite(trunk_length_value) or trunk_length_value <= 1e-6:
        trunk_length_value = 1.0

    translated_x = x_value - com_x
    translated_y = y_value - com_y
    return [translated_x / trunk_length_value, translated_y / trunk_length_value]


def _frame_segment_payload(
    row: pd.Series,
    *,
    unit: str,
) -> Dict[str, Dict[str, List[float]]]:
    segments_payload: Dict[str, Dict[str, List[float]]] = {}
    for segment in SEGMENTS:
        start_x_column = _point_column(segment.start, "x", unit)
        start_y_column = _point_column(segment.start, "y", unit)
        end_x_column = _point_column(segment.end, "x", unit)
        end_y_column = _point_column(segment.end, "y", unit)
        com_x_column = _segment_com_column(segment.name, "x", unit)
        com_y_column = _segment_com_column(segment.name, "y", unit)
        required_columns = {
            start_x_column,
            start_y_column,
            end_x_column,
            end_y_column,
            com_x_column,
            com_y_column,
        }
        if not required_columns.issubset(row.index):
            continue

        start_point = _normalize_point(
            row,
            float(row[start_x_column]),
            float(row[start_y_column]),
            unit=unit,
        )
        end_point = _normalize_point(
            row,
            float(row[end_x_column]),
            float(row[end_y_column]),
            unit=unit,
        )
        com_point = _normalize_point(
            row,
            float(row[com_x_column]),
            float(row[com_y_column]),
            unit=unit,
        )
        if start_point is None or end_point is None or com_point is None:
            continue

        segments_payload[segment.name] = {
            "start": start_point,
            "end": end_point,
            "com": com_point,
        }
    return segments_payload


def _resample_cycle_frames(
    frames: Sequence[Dict[str, object]],
    sample_count: int = NORMALIZED_SAMPLE_COUNT,
) -> List[Dict[str, object]]:
    if not frames:
        return []
    if len(frames) == 1:
        phases = np.linspace(0.0, 1.0, sample_count)
        return [
            {
                "phase": float(phase),
                "segments": frames[0]["segments"],
            }
            for phase in phases
        ]

    input_phases = np.array([float(frame.get("phase", 0.0)) for frame in frames], dtype=np.float64)
    if np.unique(input_phases).size == 1:
        input_phases = np.linspace(0.0, 1.0, len(frames))
    sample_phases = np.linspace(0.0, 1.0, sample_count)

    segment_names = sorted(
        {
            segment_name
            for frame in frames
            for segment_name in frame.get("segments", {}).keys()
        }
    )

    resampled: List[Dict[str, object]] = []
    for phase in sample_phases:
        phase_payload: Dict[str, object] = {"phase": float(phase), "segments": {}}
        for segment_name in segment_names:
            start_x_values = []
            start_y_values = []
            end_x_values = []
            end_y_values = []
            com_x_values = []
            com_y_values = []
            valid_phases = []
            for frame in frames:
                segment_payload = frame.get("segments", {}).get(segment_name)
                if not segment_payload:
                    continue
                valid_phases.append(float(frame.get("phase", 0.0)))
                start_x_values.append(float(segment_payload["start"][0]))
                start_y_values.append(float(segment_payload["start"][1]))
                end_x_values.append(float(segment_payload["end"][0]))
                end_y_values.append(float(segment_payload["end"][1]))
                com_x_values.append(float(segment_payload["com"][0]))
                com_y_values.append(float(segment_payload["com"][1]))

            if len(valid_phases) == 0:
                continue
            if len(valid_phases) == 1:
                start_point = [start_x_values[0], start_y_values[0]]
                end_point = [end_x_values[0], end_y_values[0]]
                com_point = [com_x_values[0], com_y_values[0]]
            else:
                valid_phase_array = np.array(valid_phases, dtype=np.float64)
                start_point = [
                    float(np.interp(phase, valid_phase_array, np.array(start_x_values, dtype=np.float64))),
                    float(np.interp(phase, valid_phase_array, np.array(start_y_values, dtype=np.float64))),
                ]
                end_point = [
                    float(np.interp(phase, valid_phase_array, np.array(end_x_values, dtype=np.float64))),
                    float(np.interp(phase, valid_phase_array, np.array(end_y_values, dtype=np.float64))),
                ]
                com_point = [
                    float(np.interp(phase, valid_phase_array, np.array(com_x_values, dtype=np.float64))),
                    float(np.interp(phase, valid_phase_array, np.array(com_y_values, dtype=np.float64))),
                ]
            phase_payload["segments"][segment_name] = {
                "start": start_point,
                "end": end_point,
                "com": com_point,
            }
        resampled.append(phase_payload)
    return resampled


def _cycle_feature_vector(cycle: Dict[str, object]) -> np.ndarray:
    sample_points = cycle.get("normalizedSamples", [])
    values: List[float] = []
    for sample in sample_points:
        segments = sample.get("segments", {})
        for segment in SEGMENTS:
            payload = segments.get(segment.name)
            if not payload:
                values.extend([0.0] * 6)
                continue
            values.extend(
                [
                    float(payload["start"][0]),
                    float(payload["start"][1]),
                    float(payload["com"][0]),
                    float(payload["com"][1]),
                    float(payload["end"][0]),
                    float(payload["end"][1]),
                ]
            )
    if not values:
        return np.zeros(1, dtype=np.float64)
    return np.array(values, dtype=np.float64)


def _robust_z_scores(values: Sequence[float]) -> List[float]:
    if not values:
        return []
    values_array = np.array(values, dtype=np.float64)
    center = float(np.median(values_array))
    mad = float(np.median(np.abs(values_array - center)))
    if mad <= 1e-9:
        return [0.0] * len(values)
    return (0.6745 * (values_array - center) / mad).tolist()


def _annotate_outliers(cycles: List[Dict[str, object]]) -> None:
    if not cycles:
        return

    duration_values = [float(cycle.get("durationSeconds", 0.0)) for cycle in cycles]
    duration_z_scores = _robust_z_scores(duration_values)
    detection_values = [float(cycle.get("detectionScore", 0.0)) for cycle in cycles]
    detection_z_scores = _robust_z_scores(detection_values)

    feature_vectors = [_cycle_feature_vector(cycle) for cycle in cycles]
    shape_scores: List[float] = []
    for index, vector in enumerate(feature_vectors):
        if len(feature_vectors) == 1:
            shape_scores.append(0.0)
            continue
        distances = []
        for peer_index, peer_vector in enumerate(feature_vectors):
            if index == peer_index:
                continue
            distances.append(float(np.sqrt(np.mean(np.square(vector - peer_vector)))))
        shape_scores.append(float(np.median(distances)) if distances else 0.0)
    shape_z_scores = _robust_z_scores(shape_scores)

    if detection_values:
        minimum_detection = float(np.min(detection_values))
        maximum_detection = float(np.max(detection_values))
        detection_range = maximum_detection - minimum_detection
    else:
        minimum_detection = 0.0
        detection_range = 0.0

    for cycle, duration_z, shape_score, shape_z, detection_z in zip(
        cycles,
        duration_z_scores,
        shape_scores,
        shape_z_scores,
        detection_z_scores,
    ):
        detection_confidence = 1.0
        if detection_range > 1e-9:
            detection_confidence = (float(cycle.get("detectionScore", 0.0)) - minimum_detection) / detection_range
        low_confidence_penalty = max(0.0, -float(detection_z))
        outlier_score = float(max(abs(duration_z), abs(shape_z), low_confidence_penalty))
        is_outlier = outlier_score >= 2.5 or detection_confidence < 0.2
        cycle["durationZScore"] = float(duration_z)
        cycle["shapeScore"] = float(shape_score)
        cycle["shapeZScore"] = float(shape_z)
        cycle["detectionZScore"] = float(detection_z)
        cycle["detectionConfidence"] = float(detection_confidence)
        cycle["outlierScore"] = outlier_score
        cycle["isOutlier"] = is_outlier
        cycle["includedByDefault"] = not is_outlier and detection_confidence >= 0.2


def _cycle_similarity_weights(cycles: Sequence[Dict[str, object]]) -> List[float]:
    if not cycles:
        return []
    if len(cycles) == 1:
        return [1.0]

    feature_vectors = [_cycle_feature_vector(cycle) for cycle in cycles]
    distance_matrix = np.zeros((len(cycles), len(cycles)), dtype=np.float64)
    for row_index, vector in enumerate(feature_vectors):
        for column_index in range(row_index + 1, len(feature_vectors)):
            peer_vector = feature_vectors[column_index]
            distance = float(np.sqrt(np.mean(np.square(vector - peer_vector))))
            distance_matrix[row_index, column_index] = distance
            distance_matrix[column_index, row_index] = distance

    median_distances = []
    for cycle_index in range(len(cycles)):
        peer_distances = np.delete(distance_matrix[cycle_index], cycle_index)
        median_distances.append(float(np.median(peer_distances)) if peer_distances.size else 0.0)
    medoid_index = int(np.argmin(np.array(median_distances, dtype=np.float64)))

    medoid_distances = distance_matrix[medoid_index]
    positive_distances = medoid_distances[medoid_distances > 1e-9]
    distance_scale = float(np.median(positive_distances)) if positive_distances.size else 1.0
    if distance_scale <= 1e-9:
        distance_scale = 1.0

    weights: List[float] = []
    for cycle, distance in zip(cycles, medoid_distances):
        detection_confidence = float(cycle.get("detectionConfidence", 1.0))
        detection_confidence = min(max(detection_confidence, 0.05), 1.0)
        outlier_score = max(0.0, float(cycle.get("outlierScore", 0.0)))
        similarity_weight = math.exp(-0.5 * (float(distance) / distance_scale) ** 2)
        cycle_weight = similarity_weight * (0.35 + 0.65 * detection_confidence) / (1.0 + outlier_score)
        weights.append(max(0.05, float(cycle_weight)))
    return weights


def _average_samples_from_cycles(cycles: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    if not cycles:
        return []
    sample_count = len(cycles[0].get("normalizedSamples", []))
    if sample_count == 0:
        return []

    cycle_weights = _cycle_similarity_weights(cycles)
    averaged_samples: List[Dict[str, object]] = []
    for sample_index in range(sample_count):
        sample_phase = float(cycles[0]["normalizedSamples"][sample_index].get("phase", 0.0))
        sample_payload: Dict[str, object] = {"phase": sample_phase, "segments": {}}
        for segment in SEGMENTS:
            start_points = []
            end_points = []
            com_points = []
            sample_weights = []
            for cycle, cycle_weight in zip(cycles, cycle_weights):
                segment_payload = cycle["normalizedSamples"][sample_index]["segments"].get(segment.name)
                if not segment_payload:
                    continue
                start_points.append(segment_payload["start"])
                end_points.append(segment_payload["end"])
                com_points.append(segment_payload["com"])
                sample_weights.append(cycle_weight)
            if not start_points:
                continue
            weight_array = np.array(sample_weights, dtype=np.float64)
            if not np.isfinite(weight_array).any() or float(weight_array.sum()) <= 1e-9:
                weight_array = np.ones(len(start_points), dtype=np.float64)
            sample_payload["segments"][segment.name] = {
                "start": np.average(np.array(start_points, dtype=np.float64), axis=0, weights=weight_array).tolist(),
                "end": np.average(np.array(end_points, dtype=np.float64), axis=0, weights=weight_array).tolist(),
                "com": np.average(np.array(com_points, dtype=np.float64), axis=0, weights=weight_array).tolist(),
            }
        averaged_samples.append(sample_payload)
    return averaged_samples


def _bounds_from_cycles(cycles: Sequence[Dict[str, object]]) -> Dict[str, float]:
    min_x = math.inf
    max_x = -math.inf
    min_y = math.inf
    max_y = -math.inf
    for cycle in cycles:
        for collection_name in ("nativeFrames", "normalizedSamples"):
            for frame in cycle.get(collection_name, []):
                for segment_payload in frame.get("segments", {}).values():
                    for point_key in ("start", "com", "end"):
                        point = segment_payload.get(point_key)
                        if not point or len(point) < 2:
                            continue
                        x_value = float(point[0])
                        y_value = float(point[1])
                        if not np.isfinite(x_value) or not np.isfinite(y_value):
                            continue
                        min_x = min(min_x, x_value)
                        max_x = max(max_x, x_value)
                        min_y = min(min_y, y_value)
                        max_y = max(max_y, y_value)
    if not all(np.isfinite([min_x, max_x, min_y, max_y])):
        return {"minX": -0.8, "maxX": 0.8, "minY": -0.85, "maxY": 0.85}
    pad_x = max(0.08, (max_x - min_x) * 0.12)
    pad_y = max(0.08, (max_y - min_y) * 0.12)
    return {
        "minX": float(min_x - pad_x),
        "maxX": float(max_x + pad_x),
        "minY": float(min_y - pad_y),
        "maxY": float(max_y + pad_y),
    }


def _cycle_frame_records(
    cycle_rows: pd.DataFrame,
    *,
    unit: str,
) -> List[Dict[str, object]]:
    if cycle_rows.empty:
        return []

    start_time = float(cycle_rows["time_s"].iloc[0])
    end_time = float(cycle_rows["time_s"].iloc[-1])
    duration = max(end_time - start_time, 1e-6)
    frame_records: List[Dict[str, object]] = []
    for _, row in cycle_rows.iterrows():
        relative_time = float(row["time_s"]) - start_time
        frame_records.append(
            {
                "frame": int(row["frame"]),
                "timeSeconds": relative_time,
                "phase": relative_time / duration if duration > 0 else 0.0,
                "segments": _frame_segment_payload(
                    row,
                    unit=unit,
                ),
            }
        )
    return frame_records


def _column_candidates(base_name: str, preferred_unit: str) -> List[str]:
    candidate_units = [preferred_unit]
    for unit_name in ("px", "cm"):
        if unit_name not in candidate_units:
            candidate_units.append(unit_name)
    return [f"{base_name}_{unit_name}" for unit_name in candidate_units]


def _first_series(metrics: pd.DataFrame, candidates: Sequence[str]) -> Optional[np.ndarray]:
    for column_name in candidates:
        if column_name in metrics.columns:
            values = pd.to_numeric(metrics[column_name], errors="coerce").interpolate(
                limit_direction="both"
            ).ffill().bfill()
            return values.to_numpy(dtype=np.float64)
    return None


def _moving_average(values: np.ndarray, window_frames: int) -> np.ndarray:
    window = max(1, int(window_frames))
    values_array = np.asarray(values, dtype=np.float64)
    if window <= 1:
        return values_array.copy()
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(values_array, kernel, mode="same")


def _robust_scale(values: np.ndarray) -> np.ndarray:
    values_array = np.asarray(values, dtype=np.float64)
    center = float(np.nanmedian(values_array))
    mad = float(np.nanmedian(np.abs(values_array - center)))
    if not np.isfinite(mad) or mad <= 1e-9:
        std = float(np.nanstd(values_array))
        if not np.isfinite(std) or std <= 1e-9:
            return np.zeros_like(values_array)
        mean = float(np.nanmean(values_array))
        return (values_array - mean) / std
    return 0.6745 * (values_array - center) / mad


def _local_maxima(values: np.ndarray) -> List[int]:
    values_array = np.asarray(values, dtype=np.float64)
    return [
        index
        for index in range(1, len(values_array) - 1)
        if values_array[index] >= values_array[index - 1] and values_array[index] > values_array[index + 1]
    ]


def _local_minima(values: np.ndarray) -> List[int]:
    values_array = np.asarray(values, dtype=np.float64)
    return [
        index
        for index in range(1, len(values_array) - 1)
        if values_array[index] <= values_array[index - 1] and values_array[index] < values_array[index + 1]
    ]


def _dominant_period_frames(
    values: np.ndarray,
    fps: float,
    *,
    min_seconds: float = 0.45,
    max_seconds: float = 1.6,
) -> Optional[float]:
    values_array = np.asarray(values, dtype=np.float64)
    if values_array.size < 8:
        return None
    values_array = values_array - np.nanmean(values_array)
    if not np.isfinite(values_array).all() or np.nanstd(values_array) <= 1e-6:
        return None

    min_lag = max(3, int(round(min_seconds * fps)))
    max_lag = min(values_array.size - 2, int(round(max_seconds * fps)))
    period_estimates: List[float] = []

    if max_lag > min_lag:
        autocorrelation = np.correlate(values_array, values_array, mode="full")[values_array.size - 1 :]
        search_window = autocorrelation[min_lag : max_lag + 1]
        if search_window.size:
            period_estimates.append(float(int(np.argmax(search_window)) + min_lag))

    frequencies = np.fft.rfftfreq(values_array.size, d=1.0 / max(fps, 1e-6))
    amplitudes = np.abs(np.fft.rfft(values_array))
    band = (frequencies >= 1.0 / max_seconds) & (frequencies <= 1.0 / min_seconds)
    if band.any() and float(np.nanmax(amplitudes[band])) > 1e-9:
        dominant_frequency = float(frequencies[band][int(np.argmax(amplitudes[band]))])
        if dominant_frequency > 1e-6:
            period_estimates.append(float(fps / dominant_frequency))

    if not period_estimates:
        return None
    return float(np.median(np.array(period_estimates, dtype=np.float64)))


def _estimate_stride_period_frames(metrics: pd.DataFrame, side_name: str, unit: str, fps: float) -> float:
    facing_direction = _first_series(metrics, ("facing_direction",))
    if facing_direction is None:
        facing_sign = np.ones(len(metrics), dtype=np.float64)
    else:
        facing_sign = np.sign(facing_direction)
        facing_sign[facing_sign == 0] = 1.0

    trunk_length = _first_series(metrics, ("_cycle_trunk_length",))
    if trunk_length is None:
        trunk_length = np.ones(len(metrics), dtype=np.float64)
    trunk_length = np.where(np.isfinite(trunk_length) & (trunk_length > 1e-6), trunk_length, 1.0)

    whole_body_com_x = _first_series(metrics, _column_candidates("whole_body_com_x", unit))
    toe_x = _first_series(metrics, _column_candidates(f"{side_name}_toe_x", unit))
    ankle_x = _first_series(metrics, _column_candidates(f"{side_name}_ankle_x", unit))
    toe_clearance = _first_series(metrics, _column_candidates(f"{side_name}_toe_clearance", unit))
    knee_flexion = _first_series(metrics, (f"{side_name}_knee_flexion_deg",))

    period_estimates: List[float] = []
    if whole_body_com_x is not None and toe_x is not None:
        toe_forward = _moving_average(((toe_x - whole_body_com_x) / trunk_length) * facing_sign, 5)
        period = _dominant_period_frames(toe_forward, fps)
        if period is not None:
            period_estimates.append(period)
    if whole_body_com_x is not None and ankle_x is not None:
        ankle_forward = _moving_average(((ankle_x - whole_body_com_x) / trunk_length) * facing_sign, 5)
        period = _dominant_period_frames(ankle_forward, fps)
        if period is not None:
            period_estimates.append(period)
    if toe_clearance is not None:
        period = _dominant_period_frames(_moving_average(toe_clearance / trunk_length, 5), fps)
        if period is not None:
            period_estimates.append(period)
    if knee_flexion is not None:
        period = _dominant_period_frames(_moving_average(knee_flexion, 5), fps)
        if period is not None:
            period_estimates.append(period)

    if period_estimates:
        return float(np.median(np.array(period_estimates, dtype=np.float64)))
    return float(max(10, int(round(fps * 0.65))))


def _build_side_detection_signals(
    metrics: pd.DataFrame,
    side_name: str,
    unit: str,
    stride_period_frames: float,
) -> Dict[str, np.ndarray]:
    facing_direction = _first_series(metrics, ("facing_direction",))
    facing_sign = np.sign(facing_direction) if facing_direction is not None else np.ones(len(metrics), dtype=np.float64)
    facing_sign[facing_sign == 0] = 1.0

    whole_body_com_x = _first_series(metrics, _column_candidates("whole_body_com_x", unit))
    whole_body_com_y = _first_series(metrics, _column_candidates("whole_body_com_y", unit))
    toe_x = _first_series(metrics, _column_candidates(f"{side_name}_toe_x", unit))
    ankle_x = _first_series(metrics, _column_candidates(f"{side_name}_ankle_x", unit))
    toe_y = _first_series(metrics, _column_candidates(f"{side_name}_toe_y", unit))
    ankle_y = _first_series(metrics, _column_candidates(f"{side_name}_ankle_y", unit))
    foot_com_y = _first_series(metrics, _column_candidates(f"{side_name}_foot_com_y", unit))
    toe_clearance = _first_series(metrics, _column_candidates(f"{side_name}_toe_clearance", unit))
    foot_upward_velocity = _first_series(
        metrics,
        _column_candidates(f"{side_name}_foot_com_upward_velocity", unit) + [f"{side_name}_foot_com_upward_velocity_px_s", f"{side_name}_foot_com_upward_velocity_cm_s"],
    )
    knee_speed = _first_series(metrics, (f"{side_name}_knee_flexion_speed_deg_s",))
    foot_rotation_speed = _first_series(metrics, (f"{side_name}_foot_rotation_speed_deg_s",))
    shank_rotation_speed = _first_series(metrics, (f"{side_name}_shank_rotation_speed_deg_s",))

    frame_count = len(metrics)
    zero_signal = np.zeros(frame_count, dtype=np.float64)
    trunk_length = _first_series(metrics, ("_cycle_trunk_length",))
    if trunk_length is None:
        trunk_length = np.ones(frame_count, dtype=np.float64)
    trunk_length = np.where(np.isfinite(trunk_length) & (trunk_length > 1e-6), trunk_length, 1.0)

    if whole_body_com_x is None or whole_body_com_y is None or toe_x is None or ankle_x is None or toe_y is None or ankle_y is None:
        raise RuntimeError(f"Cycle analysis is missing core foot kinematics for the {side_name} side.")

    toe_forward = ((toe_x - whole_body_com_x) / trunk_length) * facing_sign
    ankle_forward = ((ankle_x - whole_body_com_x) / trunk_length) * facing_sign
    if foot_com_y is None:
        foot_com_y = 0.5 * (toe_y + ankle_y)
    if toe_clearance is None:
        ground_level = float(np.nanpercentile(np.maximum(toe_y, ankle_y), 92))
        toe_clearance = ground_level - toe_y
    if foot_upward_velocity is None:
        foot_upward_velocity = zero_signal
    if knee_speed is None:
        knee_speed = zero_signal
    if foot_rotation_speed is None:
        foot_rotation_speed = zero_signal
    if shank_rotation_speed is None:
        shank_rotation_speed = zero_signal

    toe_vertical = (toe_y - whole_body_com_y) / trunk_length
    ankle_vertical = (ankle_y - whole_body_com_y) / trunk_length
    foot_com_vertical = (foot_com_y - whole_body_com_y) / trunk_length
    toe_clearance_scaled = toe_clearance / trunk_length
    foot_upward_velocity_scaled = foot_upward_velocity / trunk_length

    smoothing_window = max(3, int(round(stride_period_frames * 0.12)))
    final_window = max(3, int(round(stride_period_frames * 0.08)))

    toe_clearance_smoothed = _moving_average(toe_clearance_scaled, smoothing_window)
    toe_forward_smoothed = _moving_average(toe_forward, smoothing_window)
    ankle_forward_smoothed = _moving_average(ankle_forward, smoothing_window)
    toe_y_smoothed = _moving_average(toe_vertical, smoothing_window)
    ankle_y_smoothed = _moving_average(ankle_vertical, smoothing_window)
    foot_com_y_smoothed = _moving_average(foot_com_vertical, smoothing_window)
    foot_upward_velocity_smoothed = _moving_average(foot_upward_velocity_scaled, smoothing_window)
    knee_speed_smoothed = _moving_average(knee_speed, smoothing_window)
    foot_rotation_speed_smoothed = _moving_average(foot_rotation_speed, smoothing_window)
    shank_rotation_speed_smoothed = _moving_average(shank_rotation_speed, smoothing_window)

    contact_component = (
        0.38 * _robust_scale(ankle_y_smoothed)
        + 0.24 * _robust_scale(toe_y_smoothed)
        + 0.23 * _robust_scale(foot_com_y_smoothed)
        + 0.15 * _robust_scale(-toe_clearance_smoothed)
    )
    reach_component = (
        0.65 * _robust_scale(toe_forward_smoothed)
        + 0.35 * _robust_scale(ankle_forward_smoothed)
    )
    loading_component = (
        0.55 * _robust_scale(-foot_upward_velocity_smoothed)
        + 0.25 * _robust_scale(-knee_speed_smoothed)
        + 0.20 * (
            0.55 * _robust_scale(-np.abs(foot_rotation_speed_smoothed))
            + 0.45 * _robust_scale(-np.abs(shank_rotation_speed_smoothed))
        )
    )
    impact_component = _robust_scale(np.gradient(foot_upward_velocity_smoothed))
    strike_score = _moving_average(
        0.40 * contact_component
        + 0.33 * reach_component
        + 0.17 * loading_component
        + 0.10 * impact_component,
        final_window,
    )

    return {
        "toeClearance": toe_clearance_smoothed,
        "toeForward": toe_forward_smoothed,
        "contactScore": contact_component,
        "reachScore": reach_component,
        "loadingScore": loading_component,
        "impactScore": impact_component,
        "strikeScore": strike_score,
    }


def _candidate_events_for_side(
    signals: Dict[str, np.ndarray],
    stride_period_frames: float,
) -> List[Dict[str, float]]:
    strike_score = np.asarray(signals["strikeScore"], dtype=np.float64)
    toe_clearance = np.asarray(signals["toeClearance"], dtype=np.float64)
    toe_forward = np.asarray(signals["toeForward"], dtype=np.float64)
    contact_score = np.asarray(signals["contactScore"], dtype=np.float64)
    reach_score = np.asarray(signals["reachScore"], dtype=np.float64)

    candidate_indices = set(_local_maxima(strike_score))
    candidate_indices.update(_local_minima(toe_clearance))
    candidate_indices.update(_local_maxima(toe_forward))

    refine_radius = max(2, int(round(stride_period_frames * 0.16)))
    min_gap_frames = max(3, int(round(stride_period_frames * 0.45)))
    score_threshold = float(np.nanpercentile(strike_score, 50))

    refined_indices: List[int] = []
    for candidate_index in sorted(candidate_indices):
        start_index = max(0, candidate_index - refine_radius)
        end_index = min(len(strike_score) - 1, candidate_index + refine_radius)
        refined_index = int(start_index + np.argmax(strike_score[start_index : end_index + 1]))
        if reach_score[refined_index] < -0.25 and contact_score[refined_index] < 0.0:
            continue
        refined_indices.append(refined_index)

    selected_frames: List[int] = []
    for frame_index in sorted(set(refined_indices), key=lambda index: strike_score[index], reverse=True):
        if strike_score[frame_index] < score_threshold and len(selected_frames) >= 2:
            continue
        if any(abs(frame_index - existing_index) < min_gap_frames for existing_index in selected_frames):
            continue
        selected_frames.append(frame_index)

    candidates: List[Dict[str, float]] = []
    for frame_index in sorted(selected_frames):
        candidates.append(
            {
                "frame": int(frame_index),
                "score": float(strike_score[frame_index]),
                "contactScore": float(contact_score[frame_index]),
                "reachScore": float(reach_score[frame_index]),
            }
        )
    return candidates


def _alternating_event_sequence(
    left_candidates: Sequence[Dict[str, float]],
    right_candidates: Sequence[Dict[str, float]],
    stride_period_frames: float,
) -> List[Dict[str, float]]:
    combined_events = sorted(
        [
            {**candidate, "side": "left"}
            for candidate in left_candidates
        ]
        + [
            {**candidate, "side": "right"}
            for candidate in right_candidates
        ],
        key=lambda candidate: candidate["frame"],
    )
    if len(combined_events) < 3:
        return []

    half_cycle_frames = max(1.0, float(stride_period_frames) / 2.0)
    minimum_delta = max(4, int(round(half_cycle_frames * 0.5)))
    maximum_delta = max(minimum_delta + 1, int(round(half_cycle_frames * 1.9)))
    transition_reward = 0.8

    best_scores = [
        float(event["score"]) + 0.18 * float(event["contactScore"]) + 0.08 * float(event["reachScore"])
        for event in combined_events
    ]
    best_lengths = [1 for _ in combined_events]
    previous_index: List[Optional[int]] = [None for _ in combined_events]

    for event_index, event in enumerate(combined_events):
        for previous_event_index in range(event_index):
            previous_event = combined_events[previous_event_index]
            frame_delta = int(event["frame"]) - int(previous_event["frame"])
            if event["side"] == previous_event["side"]:
                continue
            if frame_delta < minimum_delta or frame_delta > maximum_delta:
                continue

            transition_score = transition_reward - 0.08 * abs(frame_delta - half_cycle_frames)
            candidate_score = best_scores[previous_event_index] + best_scores[event_index] + transition_score
            candidate_length = best_lengths[previous_event_index] + 1
            if candidate_score > best_scores[event_index] or (
                abs(candidate_score - best_scores[event_index]) <= 1e-9 and candidate_length > best_lengths[event_index]
            ):
                best_scores[event_index] = candidate_score
                best_lengths[event_index] = candidate_length
                previous_index[event_index] = previous_event_index

    end_index = max(range(len(combined_events)), key=lambda index: (best_lengths[index], best_scores[index]))
    selected_events: List[Dict[str, float]] = []
    while end_index is not None:
        selected_events.append(combined_events[end_index])
        end_index = previous_index[end_index]
    return list(reversed(selected_events))


def _cycles_from_event_sequence(
    metrics: pd.DataFrame,
    *,
    side_name: str,
    selected_events: Sequence[Dict[str, float]],
    stride_period_frames: float,
    unit: str,
) -> List[Dict[str, object]]:
    frame_lookup = {int(frame): index for index, frame in enumerate(metrics["frame"].astype(int).tolist())}
    cycles: List[Dict[str, object]] = []

    for event_index in range(len(selected_events) - 2):
        start_event, middle_event, end_event = selected_events[event_index : event_index + 3]
        if start_event["side"] != side_name or middle_event["side"] == side_name or end_event["side"] != side_name:
            continue

        start_frame = int(start_event["frame"])
        middle_frame = int(middle_event["frame"])
        end_frame = int(end_event["frame"])
        if start_frame not in frame_lookup or middle_frame not in frame_lookup or end_frame not in frame_lookup:
            continue
        if not (start_frame < middle_frame < end_frame):
            continue

        cycle_duration_frames = end_frame - start_frame
        if cycle_duration_frames < max(4, int(round(stride_period_frames * 0.55))):
            continue
        if cycle_duration_frames > max(8, int(round(stride_period_frames * 1.65))):
            continue

        midpoint_ratio = (middle_frame - start_frame) / max(cycle_duration_frames, 1)
        if midpoint_ratio < 0.28 or midpoint_ratio > 0.72:
            continue

        start_index = frame_lookup[start_frame]
        end_index = frame_lookup[end_frame]
        cycle_rows = metrics.iloc[start_index : end_index + 1].reset_index(drop=True)
        if len(cycle_rows) < 2:
            continue

        native_frames = _cycle_frame_records(
            cycle_rows,
            unit=unit,
        )
        if len(native_frames) < 2:
            continue

        duration_seconds = float(cycle_rows["time_s"].iloc[-1] - cycle_rows["time_s"].iloc[0])
        detection_score = (
            float(start_event["score"])
            + 0.85 * float(middle_event["score"])
            + float(end_event["score"])
            - 0.08 * abs(cycle_duration_frames - stride_period_frames)
            - 0.9 * abs(midpoint_ratio - 0.5)
        )
        cycles.append(
            {
                "startFrame": start_frame,
                "middleFrame": middle_frame,
                "endFrame": end_frame,
                "startTimeSeconds": float(cycle_rows["time_s"].iloc[0]),
                "middleTimeSeconds": float(
                    metrics.iloc[frame_lookup[middle_frame]]["time_s"]
                ),
                "endTimeSeconds": float(cycle_rows["time_s"].iloc[-1]),
                "durationSeconds": duration_seconds,
                "frameCount": int(len(cycle_rows)),
                "detectionScore": float(detection_score),
                "detectionComponents": {
                    "start": float(start_event["score"]),
                    "middle": float(middle_event["score"]),
                    "end": float(end_event["score"]),
                    "midpointRatio": float(midpoint_ratio),
                    "durationFrames": int(cycle_duration_frames),
                },
                "nativeFrames": native_frames,
                "normalizedSamples": _resample_cycle_frames(native_frames),
            }
        )

    cycles.sort(key=lambda cycle: cycle["startFrame"])
    for cycle_index, cycle in enumerate(cycles, start=1):
        cycle["id"] = f"{side_name}-{cycle_index:03d}"
        cycle["label"] = f"Cycle {cycle_index}"
        cycle["index"] = cycle_index

    return cycles


def _build_side_cycles(
    metrics: pd.DataFrame,
    *,
    unit: str,
    side_name: str,
    fps: float,
    selected_events: Sequence[Dict[str, float]],
    stride_period_frames: float,
    side_candidates: Sequence[Dict[str, float]],
) -> Dict[str, object]:
    strike_frames = [int(event["frame"]) for event in selected_events if event["side"] == side_name]
    cycles = _cycles_from_event_sequence(
        metrics,
        side_name=side_name,
        selected_events=selected_events,
        stride_period_frames=stride_period_frames,
        unit=unit,
    )

    _annotate_outliers(cycles)
    included_cycles = [cycle for cycle in cycles if cycle.get("includedByDefault")]
    if not included_cycles:
        included_cycles = cycles

    median_duration = float(median([cycle["durationSeconds"] for cycle in cycles])) if cycles else 0.0
    return {
        "label": f"{side_name.title()} strike cycles",
        "strikeFrames": strike_frames,
        "candidateStrikeFrames": [int(candidate["frame"]) for candidate in side_candidates],
        "stridePeriodFrames": float(stride_period_frames),
        "stridePeriodSeconds": float(stride_period_frames / max(fps, 1e-6)),
        "cycles": cycles,
        "bounds": _bounds_from_cycles(cycles),
        "medianDurationSeconds": median_duration,
        "averageCycle": _average_samples_from_cycles(included_cycles),
    }


def build_cycle_analysis_payload(
    source_video: Path,
    metrics: pd.DataFrame,
    review_package: Dict[str, object],
    *,
    package_path: Optional[Path] = None,
) -> Dict[str, object]:
    if metrics.empty:
        raise RuntimeError("Cycle analysis requires frame metrics, but the metrics table is empty.")

    metrics_frame = metrics.sort_values("frame").reset_index(drop=True).copy()
    unit = _infer_position_unit(metrics_frame)
    numeric_columns = {
        "frame",
        "time_s",
        "facing_direction",
        _body_height_column(unit),
        f"whole_body_com_x_{unit}",
        f"whole_body_com_y_{unit}",
        _point_column("mid_hip", "x", unit),
        _point_column("mid_hip", "y", unit),
        _point_column("mid_shoulder", "x", unit),
        _point_column("mid_shoulder", "y", unit),
    }
    for side_name in ("left", "right"):
        numeric_columns.update(
            {
                *_column_candidates(f"{side_name}_toe_x", unit),
                *_column_candidates(f"{side_name}_toe_y", unit),
                *_column_candidates(f"{side_name}_ankle_x", unit),
                *_column_candidates(f"{side_name}_ankle_y", unit),
                *_column_candidates(f"{side_name}_toe_clearance", unit),
                *_column_candidates(f"{side_name}_foot_com_y", unit),
                *_column_candidates(f"{side_name}_foot_com_upward_velocity", unit),
                f"{side_name}_knee_flexion_speed_deg_s",
                f"{side_name}_foot_rotation_speed_deg_s",
                f"{side_name}_shank_rotation_speed_deg_s",
            }
        )
    for segment in SEGMENTS:
        numeric_columns.update(
            {
                _point_column(segment.start, "x", unit),
                _point_column(segment.start, "y", unit),
                _point_column(segment.end, "x", unit),
                _point_column(segment.end, "y", unit),
                _segment_com_column(segment.name, "x", unit),
                _segment_com_column(segment.name, "y", unit),
            }
        )
    metrics_frame = _coerce_numeric(metrics_frame, numeric_columns)

    metrics_frame = metrics_frame.assign(_cycle_trunk_length=_trunk_length_series(metrics_frame, unit)).copy()
    fps = float(review_package.get("fps")) if review_package.get("fps") is not None else float(
        1.0 / metrics_frame["time_s"].diff().dropna().median()
    ) if metrics_frame["time_s"].diff().dropna().size else 30.0
    left_stride_period_frames = _estimate_stride_period_frames(metrics_frame, "left", unit, fps)
    right_stride_period_frames = _estimate_stride_period_frames(metrics_frame, "right", unit, fps)
    shared_stride_period_frames = float(
        np.median(np.array([left_stride_period_frames, right_stride_period_frames], dtype=np.float64))
    )
    left_signals = _build_side_detection_signals(
        metrics_frame,
        "left",
        unit,
        left_stride_period_frames,
    )
    right_signals = _build_side_detection_signals(
        metrics_frame,
        "right",
        unit,
        right_stride_period_frames,
    )
    left_candidates = _candidate_events_for_side(left_signals, left_stride_period_frames)
    right_candidates = _candidate_events_for_side(right_signals, right_stride_period_frames)
    selected_events = _alternating_event_sequence(
        left_candidates,
        right_candidates,
        shared_stride_period_frames,
    )

    reference_sides = {
        "left": _build_side_cycles(
            metrics_frame,
            unit=unit,
            side_name="left",
            fps=fps,
            selected_events=selected_events,
            stride_period_frames=left_stride_period_frames,
            side_candidates=left_candidates,
        ),
        "right": _build_side_cycles(
            metrics_frame,
            unit=unit,
            side_name="right",
            fps=fps,
            selected_events=selected_events,
            stride_period_frames=right_stride_period_frames,
            side_candidates=right_candidates,
        ),
    }

    if not any(side_payload["cycles"] for side_payload in reference_sides.values()):
        raise RuntimeError("No complete gait cycles were detected. The clip needs at least two strikes from the same foot.")

    default_side = max(
        reference_sides,
        key=lambda side_name: len(reference_sides[side_name]["cycles"]),
    )

    return {
        "version": CYCLE_ANALYSIS_VERSION,
        "sourceVideoName": source_video.name,
        "sourceVideoPath": str(source_video.resolve()),
        "packagePath": str(package_path.resolve()) if package_path is not None else None,
        "positionSourceUnit": unit,
        "normalizedPositionUnit": "trunk_lengths",
        "sampleCount": NORMALIZED_SAMPLE_COUNT,
        "defaultReferenceSide": default_side,
        "segments": [
            {
                "name": segment.name,
                "label": segment_label(segment.name),
                "startPoint": segment.start,
                "endPoint": segment.end,
            }
            for segment in SEGMENTS
        ],
        "normalization": {
            "translation": "whole-body COM centered at origin",
            "orientation": "original camera axes preserved from the review tab",
            "rotation": "none",
            "mirroring": "none",
            "scale": "each frame divided by its smoothed trunk length",
        },
        "detection": {
            "stridePeriodFrames": float(shared_stride_period_frames),
            "stridePeriodSeconds": float(shared_stride_period_frames / max(fps, 1e-6)),
            "alternatingEventSequence": selected_events,
        },
        "referenceSides": reference_sides,
    }


def load_or_create_cycle_analysis(
    source_video: Path,
    metrics: pd.DataFrame,
    review_package: Dict[str, object],
    *,
    package_path: Optional[Path] = None,
    force: bool = False,
) -> Tuple[Path, Dict[str, object]]:
    output_path = infer_cycle_analysis_path(source_video, review_package)
    if not force and _is_fresh(output_path, review_package, package_path):
        try:
            payload = load_cycle_analysis(output_path)
            if int(payload.get("version", -1)) == CYCLE_ANALYSIS_VERSION:
                return output_path, payload
        except (json.JSONDecodeError, OSError, ValueError, TypeError):
            pass

    payload = build_cycle_analysis_payload(
        source_video,
        metrics,
        review_package,
        package_path=package_path,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _update_review_package_cycle_path(package_path, output_path)
    review_package["cycle_analysis_path"] = str(output_path.resolve())
    return output_path, payload
