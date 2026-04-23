from __future__ import annotations


def build_app_config() -> dict[str, object]:
    return {
        "title": "2D Lower-Extremity Biomechanics Simulator",
        "anthropometrics": {
            "default_body_height_cm": 175.0,
            "lower_leg_ratio": 0.246,
            "foot_length_ratio": 0.152,
            "toe_length_ratio": 0.042,
            "foot_depth_ratio": 0.22,
            "heel_back_ratio": 0.30,
            "base_shank_angle_deg": 92.0,
        },
        "sampling": {
            "playback_fps": 60,
            "plot_samples": 240,
            "ik_iterations": 14,
        },
        "environment": {
            "floor_height_ratio": 0.82,
        },
        "defaults": {
            "selected_segment": "shank",
            "keyframes": [
                {
                    "id": "kf-1",
                    "label": "Heel Strike",
                    "time": 0.0,
                    "pose": {
                        "knee_x": 236.0,
                        "knee_y": 118.0,
                        "knee_flexion_deg": -8.0,
                        "ankle_flexion_deg": 6.0,
                        "toe_flexion_deg": 4.0,
                    },
                },
                {
                    "id": "kf-2",
                    "label": "Mid Stance",
                    "time": 0.85,
                    "pose": {
                        "knee_x": 278.0,
                        "knee_y": 126.0,
                        "knee_flexion_deg": 10.0,
                        "ankle_flexion_deg": -5.0,
                        "toe_flexion_deg": 2.0,
                    },
                },
                {
                    "id": "kf-3",
                    "label": "Push Off",
                    "time": 1.7,
                    "pose": {
                        "knee_x": 336.0,
                        "knee_y": 112.0,
                        "knee_flexion_deg": 28.0,
                        "ankle_flexion_deg": 22.0,
                        "toe_flexion_deg": 34.0,
                    },
                },
            ],
        },
    }
