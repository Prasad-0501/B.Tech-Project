"""
Regression tests for reliable multi-person interaction & tracking logic in modules/m2_behavior_zones.py:
  1. Overlapping close-up boxes swaying/leaning stay benign (no Fight / Snatching).
  2. Two people walking calmly side-by-side with overlapping boxes do not trigger Fight or Snatching.
  3. Two pedestrians brushing past each other at normal walking speed do not trigger Snatching.
  4. Flickering / negative track IDs and sudden bbox size glitches are ignored for speed triggers.
  5. Sustained aggressive struggle between two people triggers PHYSICAL_STRUGGLE_FIGHT.
  6. Genuine close interaction followed by clear separation and sustained getaway sprint triggers THEFT_SNATCHING_ROBBERY.

Run: python tests/test_interaction_reliability.py
"""

import math
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from modules.m2_behavior_zones import YOLOConvLSTMBehaviorAnalyzer  # noqa: E402


def _det(tid: int, cx: float, cy: float, w: float, h: float):
    return {
        "track_id": tid,
        "class_id": 0,
        "class_name": "Person",
        "confidence": 0.90,
        "bbox": [int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)],
        "centroid": [int(cx), int(cy)],
    }


def test_overlapping_closeup_sway_is_benign():
    az = YOLOConvLSTMBehaviorAnalyzer()
    behaviors = []
    t = 10.0
    for i in range(90):
        ts = t + i / 30.0
        dx1 = 8.0 * math.sin(2 * math.pi * 1.0 * (i / 30.0))
        dx2 = 10.0 * math.cos(2 * math.pi * 1.1 * (i / 30.0))
        d1 = _det(1, 290 + dx1, 260, 220, 420)
        d2 = _det(2, 340 + dx2, 265, 220, 420)
        res = az.update(detections=[d1, d2], frame_w=640, frame_h=480, timestamp=ts)
        behaviors.append(res["primary_behavior"])

    assert "THEFT_SNATCHING_ROBBERY" not in behaviors, f"False theft: {set(behaviors)}"
    assert "PHYSICAL_STRUGGLE_FIGHT" not in behaviors, f"False fight: {set(behaviors)}"


def test_side_by_side_cowalkers_overlapping_do_not_trigger_fight_or_theft():
    az = YOLOConvLSTMBehaviorAnalyzer()
    behaviors = []
    t = 100.0
    for i in range(75):
        ts = t + i / 30.0
        x = 100.0 + (i / 30.0) * 110.0  # ~0.69 bh/s parallel walk
        d1 = _det(10, x, 260, 70, 160)
        d2 = _det(11, x + 35, 265, 70, 160)
        res = az.update(detections=[d1, d2], frame_w=640, frame_h=480, timestamp=ts)
        behaviors.append(res["primary_behavior"])

    assert "PHYSICAL_STRUGGLE_FIGHT" not in behaviors, f"Co-walking triggered fight: {set(behaviors)}"
    assert "THEFT_SNATCHING_ROBBERY" not in behaviors, f"Co-walking triggered theft: {set(behaviors)}"


def test_normal_passing_pedestrians_do_not_trigger_snatching():
    az = YOLOConvLSTMBehaviorAnalyzer()
    behaviors = []
    t = 200.0
    for i in range(120):
        ts = t + i / 30.0
        # Two pedestrians walking past each other at ~85 px/s (~0.53 bh/s)
        x1 = 160.0 + (i / 30.0) * 85.0
        x2 = 480.0 - (i / 30.0) * 85.0
        res = az.update(detections=[_det(21, x1, 260, 65, 160), _det(22, x2, 265, 65, 160)], frame_w=640, frame_h=480, timestamp=ts)
        behaviors.append(res["primary_behavior"])

    assert "THEFT_SNATCHING_ROBBERY" not in behaviors, f"Passing pedestrians triggered theft: {set(behaviors)}"
    assert "PHYSICAL_STRUGGLE_FIGHT" not in behaviors, f"Passing pedestrians triggered fight: {set(behaviors)}"


def test_id_flicker_and_bbox_glitch_ignored():
    az = YOLOConvLSTMBehaviorAnalyzer()
    behaviors = []
    t = 300.0
    # Stable person #30 + flickering new IDs jumping around every 2 frames
    for i in range(60):
        ts = t + i / 30.0
        d_main = _det(30, 300, 260, 100, 200)
        flicker_id = -1 if i % 3 == 0 else (40 + (i // 2))
        d_flick = _det(flicker_id, 310 + (i % 4) * 35, 260, 80, 180)
        res = az.update(detections=[d_main, d_flick], frame_w=640, frame_h=480, timestamp=ts)
        behaviors.append(res["primary_behavior"])

    assert "THEFT_SNATCHING_ROBBERY" not in behaviors, f"ID flicker triggered theft: {set(behaviors)}"
    assert "PHYSICAL_STRUGGLE_FIGHT" not in behaviors, f"ID flicker triggered fight: {set(behaviors)}"

    # Sudden bbox size jump on #30 should mark speed unreliable on that tick
    res_glitch = az.update(detections=[_det(30, 380, 260, 180, 360)], frame_w=640, frame_h=480, timestamp=t + 2.05)
    assert res_glitch["enriched_detections"][0]["speed_reliable"] is False


def test_sustained_aggressive_fight_still_detected():
    az = YOLOConvLSTMBehaviorAnalyzer()
    behaviors = []
    t = 400.0
    # Warm up two reliable tracks in proximity
    for i in range(6):
        ts = t + i * 0.05
        az.update(detections=[_det(51, 300, 260, 70, 160), _det(52, 340, 260, 70, 160)], frame_w=640, frame_h=480, timestamp=ts)

    # 1.6s of opposing, agitated struggle movement
    for i in range(6, 42):
        ts = t + i * 0.05
        phase = (i - 6) * 0.6
        x1 = 300.0 + 35.0 * math.sin(phase)
        x2 = 340.0 - 35.0 * math.sin(phase)
        y1 = 260.0 + 18.0 * math.cos(phase * 1.3)
        y2 = 260.0 - 18.0 * math.cos(phase * 1.3)
        res = az.update(detections=[_det(51, x1, y1, 70, 160), _det(52, x2, y2, 70, 160)], frame_w=640, frame_h=480, timestamp=ts)
        behaviors.append(res["primary_behavior"])

    assert "PHYSICAL_STRUGGLE_FIGHT" in behaviors, f"Expected fight detection, got: {set(behaviors)}"


def test_real_interaction_then_sprint_snatching_detected():
    az = YOLOConvLSTMBehaviorAnalyzer()
    behaviors = []
    t = 500.0
    # Phase 1: Contact/interaction for 0.6s
    for i in range(18):
        ts = t + i / 30.0
        res = az.update(detections=[_det(61, 200, 260, 65, 160), _det(62, 230 + i * 1.0, 260, 65, 160)], frame_w=640, frame_h=480, timestamp=ts)
        behaviors.append(res["primary_behavior"])

    # Phase 2: Clear separation & sustained getaway sprint (~190 px/s = 1.19 bh/s)
    for i in range(18, 45):
        ts = t + i / 30.0
        flee_x = 248.0 + (i - 17) * (190.0 / 30.0)
        res = az.update(detections=[_det(61, 200, 260, 65, 160), _det(62, flee_x, 260, 65, 160)], frame_w=640, frame_h=480, timestamp=ts)
        behaviors.append(res["primary_behavior"])

    assert "THEFT_SNATCHING_ROBBERY" in behaviors, f"Expected theft detection, got: {set(behaviors)}"


def test_closeup_webcam_phone_snatch_detected_at_cpu_fps():
    """Close-up subjects (h=360 px) at ~8.5 FPS CPU cadence: contact + rapid bolt (~185 px/s = 0.51 bh/s) triggers theft."""
    az = YOLOConvLSTMBehaviorAnalyzer()
    behaviors = []
    t = 600.0
    dt = 1.0 / 8.5  # Typical live CPU YOLO rate
    # Phase 1: Close-up interaction (~0.5s)
    for i in range(5):
        ts = t + i * dt
        res = az.update(
            detections=[_det(71, 220, 260, 140, 360), _det(72, 310, 260, 140, 360)],
            frame_w=640, frame_h=480, timestamp=ts,
        )
        behaviors.append(res["primary_behavior"])

    # Phase 2: Thief turns/bolts off-screen right at ~190 px/s (~0.53 bh/s)
    for i in range(5, 11):
        ts = t + i * dt
        flee_x = 310.0 + (i - 4) * (190.0 * dt)
        res = az.update(
            detections=[_det(71, 220, 260, 140, 360), _det(72, flee_x, 260, 100, 360)],
            frame_w=640, frame_h=480, timestamp=ts,
        )
        behaviors.append(res["primary_behavior"])

    assert "THEFT_SNATCHING_ROBBERY" in behaviors, f"Expected close-up webcam theft detection, got: {set(behaviors)}"


if __name__ == "__main__":
    for fn in [
        test_overlapping_closeup_sway_is_benign,
        test_side_by_side_cowalkers_overlapping_do_not_trigger_fight_or_theft,
        test_normal_passing_pedestrians_do_not_trigger_snatching,
        test_id_flicker_and_bbox_glitch_ignored,
        test_sustained_aggressive_fight_still_detected,
        test_real_interaction_then_sprint_snatching_detected,
        test_closeup_webcam_phone_snatch_detected_at_cpu_fps,
    ]:
        fn()
        print(f"PASS  {fn.__name__}")
    print("\nAll interaction reliability tests passed!")
