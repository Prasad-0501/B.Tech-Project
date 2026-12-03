"""
Regression tests for walking/idle flicker fix in modules/m2_behavior_zones.py:
  1. Seated close-up person talking/swaying (h=460 px, ~60 px/s jitter) stays STATIONARY_IDLE.
  2. Real pedestrian walking (0.5-1.0 body-heights/s) transitions to NORMAL_WALKING and holds steady.
  3. High-speed runner (>= 150 px/s) transitions immediately to RUNNING_FLEEING without hysteresis delay.
Run: python tests/test_convlstm_flicker_fix.py
"""

import math
import sys
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from modules.m2_behavior_zones import YOLOConvLSTMBehaviorAnalyzer  # noqa: E402


def _det(tid: int, cx: float, cy: float, w: float, h: float):
    return {
        "track_id": tid,
        "class_id": 0,
        "class_name": "Person",
        "confidence": 0.92,
        "bbox": [int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)],
        "centroid": [int(cx), int(cy)],
    }


def test_seated_closeup_sway_does_not_flicker_to_walking():
    az = YOLOConvLSTMBehaviorAnalyzer()
    panel_states = []
    box_states = []
    t = 100.0
    for i in range(150):
        # Close-up seated person (h=460 px), nodding/talking (~12 px sway at ~1.2 Hz -> ~70 px/s peak)
        dx = 10.0 * math.sin(2 * math.pi * 1.2 * (i / 30.0))
        dy = 4.0 * math.cos(2 * math.pi * 0.9 * (i / 30.0))
        d = _det(1, 320 + dx, 250 + dy, 280, 460)
        res = az.update(detections=[d], frame_w=640, frame_h=480, timestamp=t + i / 30.0)
        panel_states.append(res["primary_behavior"])
        box_states.append(res["enriched_detections"][0]["behavior_state"])

    assert all(s == "STATIONARY_IDLE" for s in panel_states), f"Panel flickered: {set(panel_states)}"
    assert all(s == "STATIONARY_IDLE" for s in box_states), f"Box flickered: {set(box_states)}"


def test_real_walker_switches_to_normal_walking():
    az = YOLOConvLSTMBehaviorAnalyzer()
    states = []
    t = 200.0
    for i in range(90):
        # Pedestrian (h=140 px) walking steadily at 90 px/s (~0.64 body-heights/s)
        x = 80.0 + (i / 30.0) * 90.0
        d = _det(2, x, 260, 56, 140)
        res = az.update(detections=[d], frame_w=640, frame_h=480, timestamp=t + i / 30.0)
        states.append(res["primary_behavior"])

    # After the 0.6s smoothing ramp (~18-25 frames), should hold NORMAL_WALKING
    tail = states[35:]
    assert all(s == "NORMAL_WALKING" for s in tail), f"Walker tail failed: {tail}"


def test_runner_is_not_delayed_by_hysteresis():
    az = YOLOConvLSTMBehaviorAnalyzer()
    t = 300.0
    # Warm up track at idle
    for i in range(5):
        az.update(detections=[_det(3, 100, 260, 60, 160)], frame_w=640, frame_h=480, timestamp=t + i * 0.1)
    # Burst sprint at 220 px/s
    res = None
    for i in range(5, 10):
        res = az.update(detections=[_det(3, 100 + (i - 4) * 22.0, 260, 60, 160)], frame_w=640, frame_h=480, timestamp=t + i * 0.1)
    assert res["primary_behavior"] == "RUNNING_FLEEING", f"Expected RUNNING_FLEEING, got {res['primary_behavior']}"
    assert res["enriched_detections"][0]["is_moving"] is True


if __name__ == "__main__":
    test_seated_closeup_sway_does_not_flicker_to_walking()
    print("PASS  test_seated_closeup_sway_does_not_flicker_to_walking")
    test_real_walker_switches_to_normal_walking()
    print("PASS  test_real_walker_switches_to_normal_walking")
    test_runner_is_not_delayed_by_hysteresis()
    print("PASS  test_runner_is_not_delayed_by_hysteresis")
    print("\nAll flicker fix tests passed!")
