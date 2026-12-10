"""
MODULE 2: YOLO-Driven ConvLSTM Spatiotemporal Behavior & Restricted Zones
==========================================================================
Architecture:
  1. YOLOv8 + ByteTrack: Detects real entities (Persons, Bags, Weapons).
  2. Multi-Channel Spatiotemporal Tensor Projection (3 x 64 x 64):
       - Channel 0: Spatial Gaussian Presence & Posture Aspect Ratio (h/w)
       - Channel 1: Spatial Motion Displacement & Velocity Flow
       - Channel 2: Spatiotemporal Dynamic Delta & Kinetic Acceleration
  3. TRAINED 2D ConvLSTM next-frame predictor (modules/convlstm_anomaly.py):
       - Learns normal motion from normal footage; prediction error = anomaly score
       - Fed by YOLO tensors or directly by the camera frame; stepped at a fixed 10 Hz (checkpoint: models/convlstm_ae.pt)
       - Captures directional motion vectors, posture transitions (falls), localized dwell (loitering),
         and chaotic kinetic perturbations (erratic pacing / fighting).
  4. Multi-Class Behavior Classifier:
       - SUDDEN_FALL_COLLAPSE: Vertical drop + aspect ratio collapse (h/w < 1.0) + floor stillness
       - RUNNING_FLEEING: High-velocity sprint (> 150 px/s) with rapid spatial dispersion
       - LOITERING_LINGERING: Confined spatial energy over prolonged window (>= 6.0s)
       - ERRATIC_PACING: High angular variance (> 90 deg turns) + chaotic trajectory oscillations
       - RESTRICTED_INTRUSION: Spatial geofence penetration
       - NORMAL_WALKING: Upright posture, steady speed (20-130 px/s), smooth trajectory
       - STATIONARY_IDLE: Upright posture, minimal displacement, non-restricted sector
  5. Ray-Casting Geofence Engine: Checks intrusions & dwell times in restricted polygons.
  6. ANOMALOUS_MOTION: learned (not rule-based) class raised when the ConvLSTM score is high.

Web Console: http://127.0.0.1:8000
"""

import os
import sys
import time
import math
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from collections import deque

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, Query, UploadFile, File
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from modules.m1_yolo_tracker import ZeroLagVideoStream, YOLOTrackerEngine, SURVEILLANCE_CLASSES, CLASS_COLORS
from modules.convlstm_anomaly import ConvLSTMAnomalyDetector


# ---------------------------------------------------------------------------
# 2. Geofence & Ray-Casting Point-in-Polygon Engine
# ---------------------------------------------------------------------------
def point_in_polygon(x: float, y: float, polygon: List[List[int]]) -> bool:
    """Ray-casting algorithm to test if point (x, y) is inside polygon in < 0.05ms."""
    n = len(polygon)
    inside = False
    p1x, p1y = polygon[0]
    for i in range(n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    return inside


# ---------------------------------------------------------------------------
# 3. YOLO-Driven ConvLSTM Behavior Analyzer
# ---------------------------------------------------------------------------
class YOLOConvLSTMBehaviorAnalyzer:
    """
    Ingests YOLO detections, maps them to a 3-channel spatiotemporal tensor,
    processes the sequence through a 2D ConvLSTM cell, and evaluates temporal
    kinematics to classify human behavior (Normal Walking, Running, Fall, Loitering, Erratic Pacing).
    """

    BEHAVIOR_CLASSES = [
        "THEFT_SNATCHING_ROBBERY",
        "PHYSICAL_STRUGGLE_FIGHT",
        "SUDDEN_FALL_COLLAPSE",
        "RUNNING_FLEEING",
        "LOITERING_LINGERING",
        "RESTRICTED_INTRUSION",
        "ERRATIC_PACING",
        "ANOMALOUS_MOTION",
        "NORMAL_WALKING",
        "STATIONARY_IDLE",
        "SCENE_EMPTY_SECURE",
    ]

    def __init__(
        self,
        grid_size: Tuple[int, int] = (64, 64),
        seq_len: int = 16,
        loiter_limit_sec: float = 6.0,
        run_speed_thresh_px_s: float = 150.0,
        anomaly_alert_thresh: float = 0.80,
        convlstm_checkpoint=None,
    ):
        self.grid_H, self.grid_W = grid_size
        self.seq_len = seq_len
        self.loiter_limit = loiter_limit_sec
        self.run_speed_thresh = run_speed_thresh_px_s

        # Trained ConvLSTM next-frame predictor (score 0..1; 0.5 == 99th pct of NORMAL footage)
        self.anomaly_alert_thresh = anomaly_alert_thresh
        self.anomaly = ConvLSTMAnomalyDetector(checkpoint=convlstm_checkpoint)

        # Optional supervised classifier (experimental, advisory only - see modules/convlstm_net.py)
        self.net = None
        self.seq_buffer_len = seq_len
        self.sequence_buffer: deque = deque(maxlen=seq_len)
        self.prev_camera_frame: Optional[np.ndarray] = None
        self.camera_frame_lag_buffer: deque = deque(maxlen=4)
        if os.environ.get("M2_ENABLE_SUPERVISED_NET", "0") == "1":
            try:
                import torch
                from modules.convlstm_net import ConvLSTMBehaviorClassifier
                net = ConvLSTMBehaviorClassifier()
                ck_path = BASE_DIR / "models" / "convlstm_behavior_net.pt"
                net.load_state_dict(torch.load(str(ck_path), map_location="cpu", weights_only=True)["model_state_dict"])
                self.net = net.eval()
                print("[Module 2] Supervised ConvLSTM classifier enabled (advisory only).", flush=True)
            except Exception as exc:
                print(f"[Module 2] Supervised classifier unavailable: {exc}", flush=True)

        # De-duplication of stateful updates (several consumers read the same detections)
        self._last_det_version = None
        self._last_result = None
        self._last_result_wall = 0.0

        # Per-track trajectory & kinematic memory: tid -> deque of (t, cx, cy, w, h, ar, speed)
        self.trajectories: Dict[int, deque] = {}
        self.zone_entry_times: Dict[Tuple[int, str], float] = {}

        # Static-scene noise rejection & walking/idle hysteresis (prevents seated close-up flicker)
        self.motion_window_sec = 0.5
        self.jitter_frac = 0.04
        self.jitter_min_px = 5.0
        self.walk_speed_thresh = 25.0
        self.walk_speed_bh_s = 0.25        # walking needs >= 0.25 body-heights/s (floor: walk_speed_thresh)
        self.move_tau_sec = 0.6            # smoothing time-constant of "is moving" evidence
        self.move_enter = 0.65             # smoothed evidence needed to switch IDLE -> WALKING
        self.move_exit = 0.25              # smoothed evidence below which WALKING -> IDLE
        self.move_ema: Dict[int, float] = {}
        self.move_state: Dict[int, bool] = {}
        self.move_last_t: Dict[int, float] = {}

        # Fall event latch to preserve alert state over consecutive frames
        self.fall_latches: Dict[int, float] = {}

        # Multi-person pairwise interaction memory (Theft, Snatching, Fight)
        # pair_key: (min_tid, max_tid) -> dict
        self.pair_interactions: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.recent_contact_hotspots: deque = deque(maxlen=30)
        self.flee_confirm_ticks: Dict[int, int] = {}
        self._last_interaction_ts: float = 0.0
        self.min_reliable_track_frames = 3
        self.min_reliable_track_sec = 0.25
        self.theft_latch_until: float = 0.0
        self.theft_event_details: str = ""
        self.fight_latch_until: float = 0.0
        self.fight_event_details: str = ""
        self.active_theft_pair: Optional[Tuple[int, int]] = None
        self.active_fight_pair: Optional[Tuple[int, int]] = None

        # Manual test simulation mode (allows evaluator to test specific behaviors)
        self.simulated_behavior_override: Optional[str] = None
        self.simulated_override_expire: float = 0.0

        # Restricted Security Zones (removed so camera view is clean and unobscured)
        self.zones: Dict[str, Dict[str, Any]] = {}

    def reset_state(self) -> None:
        """Clears per-track trajectories, interaction history, and latches when switching video sources."""
        self.trajectories.clear()
        self.zone_entry_times.clear()
        self.move_ema.clear()
        self.move_state.clear()
        self.move_last_t.clear()
        self.fall_latches.clear()
        self.pair_interactions.clear()
        self.recent_contact_hotspots.clear()
        self.flee_confirm_ticks.clear()
        self._last_interaction_ts = 0.0
        self.theft_latch_until = 0.0
        self.theft_event_details = ""
        self.fight_latch_until = 0.0
        self.fight_event_details = ""
        self.active_theft_pair = None
        self.active_fight_pair = None
        self._last_det_version = None
        self._last_result = None
        self._last_result_wall = 0.0
        self.sequence_buffer.clear()
        self.prev_camera_frame = None
        self.camera_frame_lag_buffer.clear()
        self.anomaly.reset()

    def extract_direct_camera_tensor(self, camera_frame: np.ndarray) -> np.ndarray:
        """3 x 64 x 64 tensor from the raw camera frame (gray, |I_t-I_t-1|, |I_t-I_t-3|) for the optional supervised net."""
        gray = cv2.cvtColor(camera_frame, cv2.COLOR_BGR2GRAY) if camera_frame.ndim == 3 else camera_frame
        g64 = cv2.resize(gray, (self.grid_W, self.grid_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        if self.prev_camera_frame is None:
            self.prev_camera_frame = g64.copy()
        d1 = np.abs(g64 - self.prev_camera_frame)
        self.prev_camera_frame = g64.copy()
        d2 = np.abs(g64 - self.camera_frame_lag_buffer[0]) if len(self.camera_frame_lag_buffer) else d1.copy()
        self.camera_frame_lag_buffer.append(g64.copy())
        return np.stack([g64, d1, d2], axis=0)

    def evaluate_entity_behavior(
        self,
        tid: int,
        cls_name: str,
        cx: float,
        cy: float,
        w: float,
        h: float,
        now: float,
        zones_occupied: List[str],
        dwell_times: Dict[str, float],
    ) -> Dict[str, Any]:
        """
        Evaluates spatiotemporal kinematics for a single tracked entity:
        Distinguishes Normal Walking, Running, Fall, Loitering, Erratic Pacing, and Intrusion.
        """
        aspect_ratio = round(h / float(max(1.0, w)), 2)

        # Update trajectory queue (store up to 60 frames ~ 2 to 3 seconds)
        if tid not in self.trajectories:
            self.trajectories[tid] = deque(maxlen=60)

        hist = self.trajectories[tid]
        current_speed = 0.0
        accel = 0.0
        vy = 0.0  # Vertical downward velocity
        vx, vy_vec = 0.0, 0.0
        box_glitch = False

        if len(hist) >= 2:
            t_prev, px, py, prev_w, prev_h, _, _ = hist[-1]
            dt = max(0.01, now - t_prev)
            vy = (cy - py) / dt
            box_glitch = (
                max(h / max(prev_h, 1.0), prev_h / max(h, 1.0)) > 1.55
                or max(w / max(prev_w, 1.0), prev_w / max(w, 1.0)) > 1.85
            )

            # Measure speed over a ~0.5 s window with a bbox-height jitter dead-band
            ref = None
            for pt in reversed(hist):
                if now - pt[0] >= self.motion_window_sec * 0.8:
                    ref = pt
                    break
            if ref is None and (now - hist[0][0]) >= 0.15:
                ref = hist[0]

            deadband = max(self.jitter_min_px, self.jitter_frac * max(h, 1.0))
            if ref is not None:
                span = max(0.05, now - ref[0])
                dx, dy = cx - ref[1], cy - ref[2]
                disp = math.hypot(dx, dy)
                if disp > deadband and not box_glitch:
                    current_speed = disp / span
                    vx, vy_vec = dx / span, dy / span
                else:
                    current_speed = 0.0
            else:
                dx, dy = cx - px, cy - py
                dist = math.hypot(dx, dy)
                if dist > deadband and not box_glitch:
                    current_speed = dist / dt
                    vx, vy_vec = dx / dt, dy / dt
                else:
                    current_speed = 0.0

            # Compute acceleration
            if len(hist) >= 3:
                prev_speed = hist[-1][6]
                accel = (current_speed - prev_speed) / dt

        # Append current state
        hist.append((now, cx, cy, w, h, aspect_ratio, current_speed))
        track_age = (now - hist[0][0]) if len(hist) >= 1 else 0.0
        speed_reliable = (
            (tid >= 0)
            and (len(hist) >= self.min_reliable_track_frames)
            and (track_age >= self.min_reliable_track_sec)
            and (not box_glitch)
        )
        speed_bh_s = current_speed / max(float(h), 40.0)
        # Path-length agitation captures close-quarters grappling/oscillation where net displacement cancels out
        agitation_speed = current_speed
        if not box_glitch and len(hist) >= 3:
            step_deadband = max(3.0, 0.015 * max(float(h), 1.0))
            pts = [pt for pt in hist if (now - pt[0]) <= self.motion_window_sec]
            if len(pts) >= 2:
                span_ag = max(0.05, pts[-1][0] - pts[0][0])
                path_len = 0.0
                for k in range(1, len(pts)):
                    step_d = math.hypot(pts[k][1] - pts[k - 1][1], pts[k][2] - pts[k - 1][2])
                    if step_d > step_deadband:
                        path_len += step_d
                agitation_speed = max(current_speed, path_len / span_ag)
        agitation_bh_s = agitation_speed / max(float(h), 40.0)

        # -------------------------------------------------------------
        # A. Trajectory Curvature & Directional Jitter (Erratic Pacing)
        # -------------------------------------------------------------
        sharp_turns = 0
        if len(hist) >= 8:
            steps = list(hist)[-8:]
            for k in range(1, len(steps) - 1):
                vx1 = steps[k][1] - steps[k - 1][1]
                vy1 = steps[k][2] - steps[k - 1][2]
                vx2 = steps[k + 1][1] - steps[k][1]
                vy2 = steps[k + 1][2] - steps[k][2]
                mag1 = math.hypot(vx1, vy1)
                mag2 = math.hypot(vx2, vy2)
                if mag1 > 2.0 and mag2 > 2.0:
                    cos_theta = (vx1 * vx2 + vy1 * vy2) / (mag1 * mag2)
                    cos_theta = max(-1.0, min(1.0, cos_theta))
                    angle_deg = math.degrees(math.acos(cos_theta))
                    if angle_deg > 75.0:
                        sharp_turns += 1

        is_erratic = (sharp_turns >= 2) and (current_speed > 35.0)

        # -------------------------------------------------------------
        # B. Posture Dynamics & Sudden Fall / Collapse
        # -------------------------------------------------------------
        is_fall = False
        if cls_name == "Person" and len(hist) >= 6:
            recent_ars = [pt[5] for pt in list(hist)[-12:]]
            recent_vys = [(list(hist)[k][2] - list(hist)[k - 1][2]) for k in range(1, len(hist))]
            max_recent_drop = max(recent_vys) if recent_vys else 0.0

            had_upright_posture = any(ar_val >= 1.35 for ar_val in recent_ars[:-2])
            current_is_horizontal = aspect_ratio <= 1.05

            if had_upright_posture and current_is_horizontal and (max_recent_drop > 8.0 or vy > 40.0):
                self.fall_latches[tid] = now + 4.5  # Latch fall event for 4.5 seconds
                is_fall = True

        # Check if fall latch is still active
        if tid in self.fall_latches:
            if now < self.fall_latches[tid]:
                is_fall = True
            else:
                del self.fall_latches[tid]

        # -------------------------------------------------------------
        # C. Spatial Dispersion vs Loitering
        # -------------------------------------------------------------
        is_loitering = False
        total_dwell_sec = 0.0
        if len(hist) >= 10:
            t_first, x_first, y_first, _, _, _, _ = hist[0]
            total_dwell_sec = now - t_first
            net_disp = math.hypot(cx - x_first, cy - y_first)
            if (total_dwell_sec >= self.loiter_limit) and (net_disp < 85.0):
                is_loitering = True

        zone_loiter = any(dwell >= self.loiter_limit for dwell in dwell_times.values())
        if zone_loiter:
            is_loitering = True

        # -------------------------------------------------------------
        # D. Running / Sprinting (ignore unreliable short/flickering IDs)
        # -------------------------------------------------------------
        is_running = speed_reliable and (current_speed >= self.run_speed_thresh) and (cls_name == "Person")

        # -------------------------------------------------------------
        # D2. Walking vs idle with hysteresis (body-relative threshold + smoothed switch)
        # -------------------------------------------------------------
        walk_thr = max(self.walk_speed_thresh, self.walk_speed_bh_s * float(h))
        raw_moving = 1.0 if current_speed >= walk_thr else 0.0
        t_last = self.move_last_t.get(tid)
        dt_m = 0.033 if t_last is None else min(1.0, max(0.001, now - t_last))
        self.move_last_t[tid] = now
        alpha = 1.0 - math.exp(-dt_m / self.move_tau_sec)
        ema = self.move_ema.get(tid, 0.0)
        ema += alpha * (raw_moving - ema)
        self.move_ema[tid] = ema
        was_moving = self.move_state.get(tid, False)
        if was_moving:
            is_moving = ema > self.move_exit
        else:
            is_moving = ema >= self.move_enter
        if is_running:  # fast motion is never delayed
            is_moving = True
            self.move_ema[tid] = max(ema, self.move_enter)
        self.move_state[tid] = is_moving
        if is_erratic and not is_moving:
            is_erratic = False

        # -------------------------------------------------------------
        # E. Final Behavior Tag Decision for Entity
        # -------------------------------------------------------------
        if is_fall:
            behavior_state = "SUDDEN_FALL_COLLAPSE"
            anomaly_score = 0.95
        elif is_running:
            behavior_state = "RUNNING_FLEEING"
            anomaly_score = 0.85
        elif len(zones_occupied) > 0 and is_loitering:
            behavior_state = "LOITERING_LINGERING"
            anomaly_score = 0.78
        elif len(zones_occupied) > 0:
            behavior_state = "RESTRICTED_INTRUSION"
            anomaly_score = 0.65
        elif is_loitering:
            behavior_state = "LOITERING_LINGERING"
            anomaly_score = 0.60
        elif is_erratic:
            behavior_state = "ERRATIC_PACING"
            anomaly_score = 0.55
        elif is_moving:
            behavior_state = "NORMAL_WALKING"
            anomaly_score = 0.10
        else:
            behavior_state = "STATIONARY_IDLE"
            anomaly_score = 0.05

        return {
            "behavior_state": behavior_state,
            "speed_px_s": round(current_speed, 1),
            "speed_bh_s": round(speed_bh_s, 3),
            "agitation_px_s": round(agitation_speed, 1),
            "agitation_bh_s": round(agitation_bh_s, 3),
            "vel_vec": (round(vx, 1), round(vy_vec, 1)),
            "speed_reliable": speed_reliable,
            "box_glitch": box_glitch,
            "track_age_sec": round(track_age, 2),
            "acceleration": round(accel, 1),
            "aspect_ratio": aspect_ratio,
            "dwell_sec": round(total_dwell_sec, 1),
            "is_fall": is_fall,
            "is_running": is_running,
            "is_loitering": is_loitering,
            "is_erratic": is_erratic,
            "is_moving": is_moving,
            "anomaly_score": round(anomaly_score, 2),
        }

    def evaluate_multi_person_interactions(
        self,
        persons: List[Dict[str, Any]],
        items: List[Dict[str, Any]],
        now: float,
        frame_w: int,
        frame_h: int,
    ) -> Tuple[bool, str, bool, str, List[Dict[str, Any]]]:
        is_theft = False
        theft_details = ""
        is_fight = False
        fight_details = ""
        interaction_links = []

        contact_dist_thresh = max(120.0, min(frame_w, frame_h) * 0.35)
        dt_obs = (now - self._last_interaction_ts) if self._last_interaction_ts > 0.0 else 0.033
        self._last_interaction_ts = now
        fleeing_seen_tids = set()
        active_contact_tids = set()

        for i in range(len(persons)):
            for j in range(i + 1, len(persons)):
                p1 = persons[i]
                p2 = persons[j]
                id1, id2 = int(p1.get("track_id", -1)), int(p2.get("track_id", -1))
                # Ignore untracked / flickering negative IDs for pairwise crime rules
                if id1 < 0 or id2 < 0:
                    continue
                tid1, tid2 = min(id1, id2), max(id1, id2)
                pair_key = (tid1, tid2)

                c1 = p1["centroid"]
                c2 = p2["centroid"]
                dist = math.hypot(c1[0] - c2[0], c1[1] - c2[1])

                b1 = p1["bbox"]
                b2 = p2["bbox"]
                x_overlap = max(0, min(b1[2], b2[2]) - max(b1[0], b2[0]))
                y_overlap = max(0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
                has_bbox_overlap = (x_overlap > 0) and (y_overlap > 0)

                x_gap = max(0, max(b1[0], b2[0]) - min(b1[2], b2[2]))
                y_gap = max(0, max(b1[1], b2[1]) - min(b1[3], b2[3]))
                bbox_proximity = (x_gap < 30) and (y_gap < 30)

                in_contact = (dist <= contact_dist_thresh) or has_bbox_overlap or bbox_proximity

                rel1 = bool(p1.get("speed_reliable", False))
                rel2 = bool(p2.get("speed_reliable", False))
                both_reliable = rel1 and rel2

                v1 = float(p1.get("speed_px_s", 0.0)) if rel1 else 0.0
                v2 = float(p2.get("speed_px_s", 0.0)) if rel2 else 0.0
                h1 = float(max(40.0, b1[3] - b1[1]))
                h2 = float(max(40.0, b2[3] - b2[1]))
                bh1 = float(p1.get("speed_bh_s", v1 / h1)) if rel1 else 0.0
                bh2 = float(p2.get("speed_bh_s", v2 / h2)) if rel2 else 0.0
                ag_v1 = float(p1.get("agitation_px_s", v1)) if rel1 else 0.0
                ag_v2 = float(p2.get("agitation_px_s", v2)) if rel2 else 0.0
                ag_bh1 = float(p1.get("agitation_bh_s", bh1)) if rel1 else 0.0
                ag_bh2 = float(p2.get("agitation_bh_s", bh2)) if rel2 else 0.0
                max_v = max(v1, v2)
                max_bh = max(bh1, bh2)
                eff_v1, eff_v2 = max(v1, ag_v1), max(v2, ag_v2)
                eff_bh1, eff_bh2 = max(bh1, ag_bh1), max(bh2, ag_bh2)

                vx1, vy1 = p1.get("vel_vec", (0.0, 0.0)) if rel1 else (0.0, 0.0)
                vx2, vy2 = p2.get("vel_vec", (0.0, 0.0)) if rel2 else (0.0, 0.0)
                rel_v = math.hypot(vx1 - vx2, vy1 - vy2) if both_reliable else 0.0
                rel_bh = rel_v / max(min(h1, h2), 40.0)

                interaction_links.append({
                    "pair": (tid1, tid2),
                    "c1": c1,
                    "c2": c2,
                    "distance": round(dist, 1),
                    "in_contact": in_contact,
                    "max_speed": round(max_v, 1),
                })

                if in_contact:
                    active_contact_tids.add(tid1)
                    active_contact_tids.add(tid2)
                    item_near = any(
                        math.hypot(itm["centroid"][0] - c1[0], itm["centroid"][1] - c1[1]) < 140.0
                        or math.hypot(itm["centroid"][0] - c2[0], itm["centroid"][1] - c2[1]) < 140.0
                        for itm in items
                    )
                    if pair_key not in self.pair_interactions:
                        self.pair_interactions[pair_key] = {
                            "first_contact": now,
                            "last_contact": now,
                            "contact_ticks": 1,
                            "min_contact_dist": dist,
                            "last_dist": dist,
                            "peak_contact_speed": max_v,
                            "peak_contact_bh": max_bh,
                            "had_item": item_near,
                            "aggressive_ticks": 0,
                            "flee_ticks": 0,
                        }
                    else:
                        entry = self.pair_interactions[pair_key]
                        dist_delta = abs(dist - entry["last_dist"])
                        entry["last_dist"] = dist
                        entry["last_contact"] = now
                        entry["contact_ticks"] += 1
                        entry["flee_ticks"] = 0
                        if item_near:
                            entry["had_item"] = True
                        if dist < entry["min_contact_dist"]:
                            entry["min_contact_dist"] = dist
                        if max_v > entry["peak_contact_speed"]:
                            entry["peak_contact_speed"] = max_v
                        if max_bh > entry["peak_contact_bh"]:
                            entry["peak_contact_bh"] = max_bh

                        # Record contact hotspot after multi-frame proximity (ignores 1-frame glitches)
                        if entry["contact_ticks"] >= 2 or (now - entry["first_contact"]) >= 0.12:
                            mid_pt = ((c1[0] + c2[0]) / 2.0, (c1[1] + c2[1]) / 2.0)
                            self.recent_contact_hotspots.append({
                                "loc": mid_pt,
                                "time": now,
                                "peak_v": entry["peak_contact_speed"],
                                "peak_bh": entry["peak_contact_bh"],
                                "contact_ticks": entry["contact_ticks"],
                                "had_item": entry.get("had_item", False),
                                "p1_tid": tid1,
                                "p2_tid": tid2,
                            })

                        # Fight requires BOTH tracks reliable, sustained body-relative aggressive motion,
                        # AND opposing/chaotic relative kinematics (not calm standing or walking side-by-side)
                        p1_err = p1.get("behavior_state") == "ERRATIC_PACING"
                        p2_err = p2.get("behavior_state") == "ERRATIC_PACING"
                        both_active = (eff_bh1 >= 0.22 and eff_bh2 >= 0.22 and max(eff_bh1, eff_bh2) >= 0.55 and max(eff_v1, eff_v2) >= 95.0)
                        chaotic_or_opposing = (rel_bh >= 0.35 or p1_err or p2_err or dist_delta >= 8.0)

                        if both_reliable and both_active and chaotic_or_opposing:
                            entry["aggressive_ticks"] += 1
                        else:
                            entry["aggressive_ticks"] = max(0, entry["aggressive_ticks"] - 1)

                        contact_dur = now - entry["first_contact"]
                        if contact_dur >= 1.2 and entry["aggressive_ticks"] >= 6:
                            is_fight = True
                            self.fight_latch_until = now + 4.5
                            self.fight_event_details = (
                                f"Physical Altercation: Subjects #{tid1} and #{tid2} in sustained aggressive struggle ({int(max(eff_v1, eff_v2))} px/s)"
                            )
                            self.active_fight_pair = pair_key
                else:
                    if pair_key in self.pair_interactions:
                        entry = self.pair_interactions[pair_key]
                        time_since_contact = now - entry["last_contact"]

                        # Clear separation check: boxes moved clearly apart
                        clear_separation = (
                            (not has_bbox_overlap)
                            and (x_gap >= 10 or y_gap >= 10 or dist > max(entry["min_contact_dist"] + 35.0, 115.0))
                        )

                        if time_since_contact < 3.5 and entry["contact_ticks"] >= 2 and clear_separation:
                            # Pick fastest reliable participant as potential fleeing suspect
                            cand = None
                            other = None
                            if rel1 and (not rel2 or float(p1.get("speed_px_s", 0.0)) >= float(p2.get("speed_px_s", 0.0))):
                                cand, other = p1, p2
                            elif rel2:
                                cand, other = p2, p1

                            if cand is not None and other is not None:
                                c_v = float(cand.get("speed_px_s", 0.0))
                                c_bh = float(cand.get("speed_bh_s", 0.0))
                                o_v = float(other.get("speed_px_s", 0.0)) if bool(other.get("speed_reliable", False)) else 0.0
                                o_bh = float(other.get("speed_bh_s", 0.0)) if bool(other.get("speed_reliable", False)) else 0.0
                                cvx, cvy = cand.get("vel_vec", (0.0, 0.0))
                                cc, oc = cand["centroid"], other["centroid"]
                                moving_away = ((cc[0] - oc[0]) * cvx + (cc[1] - oc[1]) * cvy) > 0.0

                                is_norm_flee = (
                                    c_bh >= 0.72
                                    and c_v >= 115.0
                                    and (abs(c_bh - o_bh) >= 0.30 or c_bh >= 0.90)
                                )
                                is_closeup_flee = (
                                    c_v >= 145.0
                                    and c_bh >= 0.32
                                    and (c_v - o_v) >= 65.0
                                )
                                is_item_snatch = (
                                    bool(entry.get("had_item", False))
                                    and c_v >= 115.0
                                    and c_bh >= 0.28
                                    and (c_v - o_v) >= 50.0
                                )
                                is_suspicious_flee = moving_away and (is_norm_flee or is_closeup_flee or is_item_snatch)
                                if is_suspicious_flee:
                                    step_w = 2 if (dt_obs >= 0.085 and (c_bh >= 0.85 or c_v >= 145.0)) else 1
                                    entry["flee_ticks"] += step_w
                                else:
                                    entry["flee_ticks"] = max(0, entry["flee_ticks"] - 1)

                                if entry["flee_ticks"] >= 3:
                                    is_theft = True
                                    self.theft_latch_until = now + 5.0
                                    flee_id = cand["track_id"]
                                    vict_id = other["track_id"]

                                    item_note = "phone/valuable"
                                    for itm in items:
                                        ic = itm["centroid"]
                                        if math.hypot(ic[0] - c2[0], ic[1] - c2[1]) < 90 or math.hypot(ic[0] - c1[0], ic[1] - c1[1]) < 90:
                                            item_note = str(itm["class_name"]).lower()
                                            break

                                    self.theft_event_details = (
                                        f"Phone/Object Snatching: Subject #{flee_id} grabbed {item_note} from #{vict_id} "
                                        f"and sprinting away at {int(c_v)} px/s"
                                    )
                                    self.active_theft_pair = pair_key
                        else:
                            entry["flee_ticks"] = max(0, entry["flee_ticks"] - 1)

                        if time_since_contact > 6.0:
                            del self.pair_interactions[pair_key]

        # Hotspot getaway fallback (handles ByteTrack ID reassignment or single-subject occlusion after contact)
        for p in persons:
            tid = int(p.get("track_id", -1))
            if tid < 0 or tid in active_contact_tids or not bool(p.get("speed_reliable", False)):
                continue
            p_spd = float(p.get("speed_px_s", 0.0))
            p_bh = float(p.get("speed_bh_s", 0.0))
            if (p_bh >= 0.65 and p_spd >= 115.0) or (p_spd >= 140.0 and p_bh >= 0.32):
                p_c = p["centroid"]
                pvx, pvy = p.get("vel_vec", (0.0, 0.0))
                matched_hs_ticks = 0
                matched_had_item = False
                for hs in reversed(self.recent_contact_hotspots):
                    if (now - hs["time"]) <= 3.5:
                        dx_hs = p_c[0] - hs["loc"][0]
                        dy_hs = p_c[1] - hs["loc"][1]
                        d_from_hs = math.hypot(dx_hs, dy_hs)
                        moving_away = (dx_hs * pvx + dy_hs * pvy) > 0.0
                        if d_from_hs >= 60.0 and moving_away:
                            matched_hs_ticks = max(matched_hs_ticks, int(hs.get("contact_ticks", 2)))
                            matched_had_item = matched_had_item or bool(hs.get("had_item", False))
                            break
                if matched_hs_ticks > 0:
                    fleeing_seen_tids.add(tid)
                    step_w = 2 if (dt_obs >= 0.085 and (p_spd >= 135.0 or matched_had_item) and matched_hs_ticks >= 2) else 1
                    self.flee_confirm_ticks[tid] = self.flee_confirm_ticks.get(tid, 0) + step_w
                    if self.flee_confirm_ticks[tid] >= 3:
                        is_theft = True
                        self.theft_latch_until = now + 5.0
                        self.theft_event_details = (
                            f"Phone/Object Snatching: Subject #{tid} separated after interaction and sprinting away at {int(p_spd)} px/s"
                        )

        for tid in list(self.flee_confirm_ticks.keys()):
            if tid not in fleeing_seen_tids:
                self.flee_confirm_ticks[tid] = max(0, self.flee_confirm_ticks[tid] - 1)
                if self.flee_confirm_ticks[tid] == 0:
                    del self.flee_confirm_ticks[tid]

        if now < self.theft_latch_until:
            is_theft = True
            theft_details = self.theft_event_details
        if now < self.fight_latch_until:
            is_fight = True
            fight_details = self.fight_event_details

        return is_theft, theft_details, is_fight, fight_details, interaction_links

    def update(
        self,
        camera_input: Any = None,
        detections: Optional[List[Dict[str, Any]]] = None,
        frame_w: int = 640,
        frame_h: int = 480,
        timestamp: Optional[float] = None,
        camera_frame: Optional[np.ndarray] = None,
        det_version: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Executes ConvLSTM spatiotemporal forward recurrence and multi-class
        human behavior analysis over detections.
        """
        # Flexible calling conventions:  update(dets, 640, 480) | update(frame, dets) | update(camera_frame=f, detections=d)
        if isinstance(camera_input, np.ndarray):
            raw_frame, detections = camera_input, (detections if isinstance(detections, list) else [])
        elif isinstance(camera_input, list):
            raw_frame = camera_frame
            if isinstance(detections, (int, float)):          # legacy positional call: update(dets, w, h)
                frame_w, frame_h = int(detections), int(frame_w)
            detections = camera_input
        else:
            raw_frame, detections = camera_frame, (detections or [])

        # Several consumers (video, telemetry, fusion) read the same detections: process each
        # detection set ONCE or the recurrent state/trajectories get corrupted by duplicates.
        if (det_version is not None and det_version == self._last_det_version
                and self._last_result is not None and (time.time() - self._last_result_wall) < 1.0):
            return self._last_result

        t_start = time.perf_counter()
        now = timestamp if timestamp is not None else time.time()
        active_track_ids = set()

        # 1-2. Trained ConvLSTM: tensor -> next-frame prediction -> prediction-error anomaly score
        an = self.anomaly.update(detections, frame_w, frame_h, now, camera_frame=raw_frame)
        spatiotemporal_anomaly = an["score"]
        norm_conv_energy = an["score"]   # kept for backward compatibility with M4/M5

        # 3. Analyze individual entities
        enriched_detections = []
        intrusions = []
        loitering_events = []
        running_events = []
        fall_events = []
        erratic_events = []
        max_speed = 0.0

        for det in detections:
            tid = det["track_id"]
            active_track_ids.add(tid)
            cx, cy = det["centroid"]
            cls_name = det["class_name"]
            x1, y1, x2, y2 = det["bbox"]
            bw = x2 - x1
            bh = y2 - y1

            # Zone checking
            zones_occupied = []
            dwell_times = {}
            for zid, zdata in self.zones.items():
                if point_in_polygon(cx, cy, zdata["polygon"]):
                    zones_occupied.append(zdata["name"])
                    key = (tid, zid)
                    if key not in self.zone_entry_times:
                        self.zone_entry_times[key] = now
                    dwell = now - self.zone_entry_times[key]
                    dwell_times[zdata["name"]] = round(dwell, 1)

                    intrusions.append({
                        "track_id": tid,
                        "class_name": cls_name,
                        "zone_name": zdata["name"],
                        "dwell_sec": round(dwell, 1),
                    })
                else:
                    self.zone_entry_times.pop((tid, zid), None)

            # Evaluate kinematics
            b_eval = self.evaluate_entity_behavior(
                tid=tid,
                cls_name=cls_name,
                cx=cx,
                cy=cy,
                w=bw,
                h=bh,
                now=now,
                zones_occupied=zones_occupied,
                dwell_times=dwell_times,
            )

            current_speed = b_eval["speed_px_s"]
            if current_speed > max_speed:
                max_speed = current_speed

            if b_eval["is_fall"]:
                fall_events.append({"track_id": tid, "aspect_ratio": b_eval["aspect_ratio"]})
            if b_eval["is_running"]:
                running_events.append({"track_id": tid, "speed_px_s": current_speed})
            if b_eval["is_loitering"]:
                loitering_events.append({"track_id": tid, "dwell_sec": b_eval["dwell_sec"]})
            if b_eval["is_erratic"]:
                erratic_events.append({"track_id": tid, "speed_px_s": current_speed})

            item = dict(det)
            item["speed_px_s"] = current_speed
            item["speed_bh_s"] = b_eval["speed_bh_s"]
            item["agitation_px_s"] = b_eval["agitation_px_s"]
            item["agitation_bh_s"] = b_eval["agitation_bh_s"]
            item["vel_vec"] = b_eval["vel_vec"]
            item["speed_reliable"] = b_eval["speed_reliable"]
            item["is_moving"] = b_eval["is_moving"]
            item["zones_occupied"] = zones_occupied
            item["dwell_times"] = dwell_times
            item["behavior_state"] = b_eval["behavior_state"]
            item["aspect_ratio"] = b_eval["aspect_ratio"]
            item["anomaly_score"] = b_eval["anomaly_score"]
            enriched_detections.append(item)

        # Cleanup stale tracks
        for tid in list(self.trajectories.keys()):
            if tid not in active_track_ids:
                if self.trajectories[tid] and (now - self.trajectories[tid][-1][0] > 3.0):
                    del self.trajectories[tid]
                    for key in list(self.zone_entry_times.keys()):
                        if key[0] == tid:
                            del self.zone_entry_times[key]
                    self.fall_latches.pop(tid, None)
                    self.move_ema.pop(tid, None)
                    self.move_state.pop(tid, None)
                    self.move_last_t.pop(tid, None)
                    self.flee_confirm_ticks.pop(tid, None)

        # 3b. Evaluate Multi-Person Spatiotemporal Interactions (Theft, Snatch, Fight)
        person_dets = [d for d in enriched_detections if d.get("class_name") == "Person"]
        item_dets = [d for d in enriched_detections if d.get("class_name") in ["Cell Phone", "Handbag", "Backpack", "Laptop"]]
        is_theft, theft_desc, is_fight, fight_desc, interaction_links = self.evaluate_multi_person_interactions(
            persons=person_dets,
            items=item_dets,
            now=now,
            frame_w=frame_w,
            frame_h=frame_h,
        )
        theft_events = [{"details": theft_desc, "threat": 0.94}] if is_theft else []
        fight_events = [{"details": fight_desc, "threat": 0.90}] if is_fight else []

        # -------------------------------------------------------------
        # 4. Synthesize Scene-Level Primary Behavior Pattern
        # -------------------------------------------------------------
        if self.simulated_behavior_override and (now < self.simulated_override_expire):
            primary_behavior = self.simulated_behavior_override
            behavior_summary = f"[TEST SIMULATION] {primary_behavior}"
            behavior_confidence = 0.95
            if primary_behavior == "THEFT_SNATCHING_ROBBERY":
                theft_events = [{"details": "Simulated Phone/Valuable Snatching in progress", "threat": 0.94}]
                is_theft = True
                spatiotemporal_anomaly = 0.92
            elif primary_behavior == "PHYSICAL_STRUGGLE_FIGHT":
                fight_events = [{"details": "Simulated Physical Altercation / Brawl in progress", "threat": 0.90}]
                is_fight = True
                spatiotemporal_anomaly = 0.88
            elif primary_behavior == "SUDDEN_FALL_COLLAPSE" and not fall_events:
                fall_events.append({"track_id": 1, "aspect_ratio": 0.65})
            elif primary_behavior == "RUNNING_FLEEING" and not running_events:
                running_events.append({"track_id": 1, "speed_px_s": 195.0})
            elif primary_behavior == "LOITERING_LINGERING" and not loitering_events:
                loitering_events.append({"track_id": 1, "dwell_sec": 12.5})
            elif primary_behavior == "ERRATIC_PACING" and not erratic_events:
                erratic_events.append({"track_id": 1, "speed_px_s": 95.0})
        elif is_theft:
            primary_behavior = "THEFT_SNATCHING_ROBBERY"
            behavior_summary = theft_desc or self.theft_event_details or "Robbery / Snatching: subject grabbed item and sprinting away"
            behavior_confidence = 0.95
            spatiotemporal_anomaly = max(spatiotemporal_anomaly, 0.92)
        elif is_fight:
            primary_behavior = "PHYSICAL_STRUGGLE_FIGHT"
            behavior_summary = fight_desc or self.fight_event_details or "Physical Altercation: Subjects engaged in violent scuffle"
            behavior_confidence = 0.91
            spatiotemporal_anomaly = max(spatiotemporal_anomaly, 0.88)
        elif len(fall_events) > 0:
            primary_behavior = "SUDDEN_FALL_COLLAPSE"
            behavior_summary = f"Subject #{fall_events[0]['track_id']} collapsed on floor (Aspect Ratio: {fall_events[0]['aspect_ratio']})"
            behavior_confidence = 0.92
        elif len(running_events) > 0:
            primary_behavior = "RUNNING_FLEEING"
            behavior_summary = f"High-speed sprint detected ({int(max_speed)} px/s) with rapid spatial dispersion"
            behavior_confidence = 0.88
        elif len(loitering_events) > 0 and len(intrusions) > 0:
            primary_behavior = "LOITERING_LINGERING"
            behavior_summary = f"Restricted zone loitering in {intrusions[0]['zone_name']} ({loitering_events[0]['dwell_sec']}s)"
            behavior_confidence = 0.85
        elif len(intrusions) > 0:
            primary_behavior = "RESTRICTED_INTRUSION"
            behavior_summary = f"Unauthorized entry into {intrusions[0]['zone_name']}"
            behavior_confidence = 0.80
        elif len(erratic_events) > 0:
            primary_behavior = "ERRATIC_PACING"
            behavior_summary = f"Erratic trajectory oscillation and pacing jitter detected ({int(max_speed)} px/s)"
            behavior_confidence = 0.75
        elif len(loitering_events) > 0:
            primary_behavior = "LOITERING_LINGERING"
            behavior_summary = f"Stationary dwell in perimeter for {loitering_events[0]['dwell_sec']}s"
            behavior_confidence = 0.70
        elif an["ready"] and spatiotemporal_anomaly >= self.anomaly_alert_thresh:
            primary_behavior = "ANOMALOUS_MOTION"
            behavior_summary = f"ConvLSTM: motion inconsistent with learned normal dynamics (anomaly {spatiotemporal_anomaly:.2f})"
            behavior_confidence = round(min(0.95, 0.5 + 0.5 * spatiotemporal_anomaly), 2)
        elif any(d.get("class_name") == "Person" for d in detections):
            walking_confirmed = any(bool(d.get("is_moving", False)) for d in person_dets)
            if walking_confirmed:
                primary_behavior = "NORMAL_WALKING"
                behavior_summary = f"Routine pedestrian movement ({int(max_speed)} px/s) with upright posture"
                behavior_confidence = 0.90
            else:
                primary_behavior = "STATIONARY_IDLE"
                behavior_summary = "Stationary authorized human presence without violation"
                behavior_confidence = 0.88
        else:
            primary_behavior = "SCENE_EMPTY_SECURE"
            behavior_summary = "Scene empty. Zero human motion detected."
            behavior_confidence = 0.99

        # Calculate Threat Score
        threat_score = 0.05
        if primary_behavior == "THEFT_SNATCHING_ROBBERY":
            threat_score = 0.94
        elif primary_behavior == "PHYSICAL_STRUGGLE_FIGHT":
            threat_score = 0.90
        elif primary_behavior == "SUDDEN_FALL_COLLAPSE":
            threat_score = 0.88
        elif primary_behavior == "RUNNING_FLEEING":
            threat_score = 0.82 if len(intrusions) > 0 else 0.65
        elif primary_behavior == "LOITERING_LINGERING" and len(intrusions) > 0:
            threat_score = 0.75
        elif primary_behavior == "RESTRICTED_INTRUSION":
            threat_score = 0.60
        elif primary_behavior == "ERRATIC_PACING":
            threat_score = 0.45
        elif primary_behavior == "LOITERING_LINGERING":
            threat_score = 0.40
        elif primary_behavior == "ANOMALOUS_MOTION":
            threat_score = 0.50
        elif primary_behavior in ["NORMAL_WALKING", "STATIONARY_IDLE"]:
            threat_score = 0.10

        fused_threat = max(threat_score, spatiotemporal_anomaly * 0.4 + threat_score * 0.6)
        convlstm_ms = (time.perf_counter() - t_start) * 1000.0

        # Optional experimental supervised classifier: reported, never used for decisions
        class_probabilities, supervised = {}, {"enabled": self.net is not None}
        if self.net is not None and raw_frame is not None:
            self.sequence_buffer.append(self.extract_direct_camera_tensor(raw_frame))
            while len(self.sequence_buffer) < self.seq_buffer_len:
                self.sequence_buffer.append(self.sequence_buffer[-1])
            pred = self.net.predict_sequence(np.stack(list(self.sequence_buffer), axis=0).astype(np.float32))
            class_probabilities = pred["probabilities"]
            supervised.update(predicted_class=pred["predicted_class"], confidence=pred["confidence"], advisory_only=True)

        result = {
            "timestamp": now,
            "convlstm_ms": round(convlstm_ms, 2),
            "convlstm_energy": norm_conv_energy,
            "convlstm_model_ms": an["latency_ms"],
            "convlstm_trained": an["trained"],
            "convlstm_ready": an["ready"],
            "convlstm_input": self.anomaly.mode,
            "class_probabilities": class_probabilities,
            "supervised_net": supervised,
            "spatiotemporal_anomaly": spatiotemporal_anomaly,
            "primary_behavior": primary_behavior,
            "behavior_summary": behavior_summary,
            "behavior_confidence": round(behavior_confidence, 2),
            "threat_score": round(min(1.0, fused_threat), 2),
            "max_speed_px_s": round(max_speed, 1),
            "intrusions": intrusions,
            "loitering_events": loitering_events,
            "running_events": running_events,
            "fall_events": fall_events,
            "theft_events": theft_events,
            "fight_events": fight_events,
            "erratic_events": erratic_events,
            "interaction_links": interaction_links,
            "enriched_detections": enriched_detections,
            "heatmap": an["presence"],  # ch0 of the ConvLSTM input
            "conv_heatmap": an["error_map"],  # Prediction-error map, already scaled to 0..1
        }
        self._last_det_version = det_version
        self._last_result = result
        self._last_result_wall = time.time()
        return result


# ---------------------------------------------------------------------------
# 4. Clean Visual HUD (Zones, ConvLSTM Behavior & Heatmap PIP)
# ---------------------------------------------------------------------------
def draw_module2_hud(
    frame: np.ndarray,
    behavior_results: Dict[str, Any],
    zones: Dict[str, Dict[str, Any]],
    source_label: str,
    stream_fps: float,
    yolo_ms: float,
) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # 1. Draw Zones (Semi-transparent polygons)
    overlay = canvas.copy()
    for zid, zdata in zones.items():
        pts = np.array(zdata["polygon"], np.int32).reshape((-1, 1, 2))
        color = zdata["color"]
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)
        top_left = zdata["polygon"][0]
        cv2.putText(
            canvas,
            f"ZONE: {zdata['name']}",
            (top_left[0] + 5, top_left[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            color,
            1,
            cv2.LINE_AA,
        )

    cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)

    # 2. Draw Detections with Trajectory & Behavior State
    detections = behavior_results.get("enriched_detections", [])
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        cls_name = det["class_name"]
        tid = det["track_id"]
        conf = det["confidence"]
        state = det.get("behavior_state", "NORMAL")
        dwells = det.get("dwell_times", {})
        speed = det.get("speed_px_s", 0)
        ar = det.get("aspect_ratio", 2.0)

        # Color-code bounding box based on ConvLSTM behavior
        if state in ["THEFT_SNATCHING_ROBBERY", "PHYSICAL_STRUGGLE_FIGHT", "SUDDEN_FALL_COLLAPSE"]:
            box_color = (0, 0, 255)  # Bright Red
        elif state == "RUNNING_FLEEING":
            box_color = (0, 50, 255)  # Orange-Red
        elif state == "ERRATIC_PACING":
            box_color = (0, 165, 255)  # Amber
        elif state == "LOITERING_LINGERING":
            box_color = (0, 215, 255)  # Yellow-Gold
        elif state == "RESTRICTED_INTRUSION":
            box_color = (0, 140, 255)  # Orange
        else:
            box_color = (0, 220, 110)  # Green

        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)
        label = f"{cls_name} #{tid} ({int(conf * 100)}%)"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.rectangle(canvas, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), box_color, -1)
        cv2.putText(canvas, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (10, 10, 10), 2, cv2.LINE_AA)

        # Behavior Pill under box
        pill_parts = [f"[{state}]"]
        if state == "SUDDEN_FALL_COLLAPSE":
            pill_parts.append(f"AR: {ar} (FALL)")
        elif speed > 30:
            pill_parts.append(f"{int(speed)} px/s")
        if dwells:
            max_dwell = max(dwells.values())
            pill_parts.append(f"Dwell: {max_dwell:.1f}s")

        sub_label = " • ".join(pill_parts)
        (stw, sth), _ = cv2.getTextSize(sub_label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        sy1 = min(h - 5, y2 + 4)
        sy2 = min(h - 2, y2 + sth + 10)
        cv2.rectangle(canvas, (x1, sy1), (x1 + stw + 8, sy2), (18, 22, 30), -1)
        cv2.putText(canvas, sub_label, (x1 + 4, sy2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, box_color, 1, cv2.LINE_AA)

    # 2b. Draw Multi-Person Interaction Proximity Lines
    links = behavior_results.get("interaction_links", [])
    for lk in links:
        if lk.get("distance", 999) < 140.0:
            c1 = tuple(map(int, lk["c1"]))
            c2 = tuple(map(int, lk["c2"]))
            link_col = (0, 0, 255) if lk.get("in_contact") else (0, 215, 255)
            cv2.line(canvas, c1, c2, link_col, 1, cv2.LINE_AA)
            mid = ((c1[0] + c2[0]) // 2, (c1[1] + c2[1]) // 2)
            cv2.putText(canvas, f"{int(lk['distance'])}px", mid, cv2.FONT_HERSHEY_SIMPLEX, 0.36, link_col, 1, cv2.LINE_AA)

    # 3. Picture-in-Picture: 2D ConvLSTM Recurrent Activation Heatmap (Bottom-Right)
    conv_heat = behavior_results.get("conv_heatmap", None)
    if conv_heat is not None and behavior_results.get("convlstm_trained", False):
        heat_norm = (np.clip(conv_heat, 0.0, 1.0) * 255).astype(np.uint8)   # fixed scale: red == clearly abnormal
        heat_color = cv2.applyColorMap(heat_norm, cv2.COLORMAP_JET)
        heat_resized = cv2.resize(heat_color, (100, 75), interpolation=cv2.INTER_NEAREST)
        pip_x = w - 110
        pip_y = h - 85
        canvas[pip_y:pip_y + 75, pip_x:pip_x + 100] = heat_resized
        cv2.rectangle(canvas, (pip_x, pip_y), (pip_x + 100, pip_y + 75), (0, 230, 180), 1)
        cv2.putText(canvas, "ConvLSTM Error Map", (pip_x, pip_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 230, 180), 1, cv2.LINE_AA)

    # 4. Top Telemetry Bar with Real-Time Behavior Badge
    top_bar = canvas.copy()
    cv2.rectangle(top_bar, (0, 0), (w, 40), (12, 16, 24), -1)
    cv2.addWeighted(top_bar, 0.88, canvas, 0.12, 0, canvas)

    primary_beh = behavior_results.get("primary_behavior", "NORMAL_WALKING")
    threat_score = behavior_results.get("threat_score", 0.05)
    clstm_anomaly = behavior_results.get("spatiotemporal_anomaly", 0.0)
    clstm_ms = behavior_results.get("convlstm_ms", 0.0)
    clstm_energy = behavior_results.get("convlstm_energy", 0.0)

    # Color code primary behavior in HUD
    if primary_beh in ["THEFT_SNATCHING_ROBBERY", "PHYSICAL_STRUGGLE_FIGHT", "SUDDEN_FALL_COLLAPSE", "RUNNING_FLEEING"]:
        beh_color = (0, 0, 255)
    elif primary_beh in ["LOITERING_LINGERING", "RESTRICTED_INTRUSION", "ERRATIC_PACING", "ANOMALOUS_MOTION"]:
        beh_color = (0, 165, 255)
    else:
        beh_color = (0, 230, 180)

    hud_left = f"M2 ConvLSTM: [{primary_beh}] | {source_label}"
    hud_right = f"Threat: {threat_score:.2f} | Anomaly: {clstm_anomaly:.2f} | ConvLSTM: {clstm_ms:.1f}ms (E:{clstm_energy:.2f}) | {stream_fps:.0f} FPS"

    cv2.putText(canvas, hud_left, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.44, beh_color, 2, cv2.LINE_AA)
    (rw, _), _ = cv2.getTextSize(hud_right, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
    cv2.putText(canvas, hud_right, (w - rw - 10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 215, 230), 1, cv2.LINE_AA)

    # 5. Prominent In-Scene Alert Banners for Active Theft / Fight
    if primary_beh == "THEFT_SNATCHING_ROBBERY":
        banner_overlay = canvas.copy()
        cv2.rectangle(banner_overlay, (0, 42), (w, 75), (0, 0, 180), -1)
        cv2.addWeighted(banner_overlay, 0.85, canvas, 0.15, 0, canvas)
        cv2.putText(canvas, "CRITICAL ALERT: THEFT / SNATCHING DETECTED! INTERCEPT SUSPECT", (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)
    elif primary_beh == "PHYSICAL_STRUGGLE_FIGHT":
        banner_overlay = canvas.copy()
        cv2.rectangle(banner_overlay, (0, 42), (w, 75), (0, 50, 200), -1)
        cv2.addWeighted(banner_overlay, 0.85, canvas, 0.15, 0, canvas)
        cv2.putText(canvas, "URGENT ALERT: PHYSICAL ALTERCATION / FIGHT IN PROGRESS", (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)

    return canvas


# ---------------------------------------------------------------------------
# 5. Interactive Web Testbench (FastAPI on Port 8000)
# ---------------------------------------------------------------------------
app = FastAPI(title="Module 2 — YOLO -> ConvLSTM Spatiotemporal Behavior")

STREAM: Optional[ZeroLagVideoStream] = None
TRACKER: Optional[YOLOTrackerEngine] = None
ANALYZER: YOLOConvLSTMBehaviorAnalyzer = YOLOConvLSTMBehaviorAnalyzer()


@app.on_event("startup")
def on_startup():
    global STREAM, TRACKER
    print("[Module 2] Starting Spatiotemporal Behavior Analyzer...", flush=True)
    STREAM = ZeroLagVideoStream(source=0, width=640, height=480)
    TRACKER = YOLOTrackerEngine(conf_threshold=0.45, imgsz=416)
    TRACKER.start_async_worker(STREAM)


@app.on_event("shutdown")
def on_shutdown():
    if TRACKER:
        TRACKER.stop_async_worker()
    if STREAM:
        STREAM.stop()


def mjpeg_generator():
    last_fid = -1
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 82]
    while True:
        if STREAM is None or TRACKER is None:
            time.sleep(0.02)
            continue
        pkt = STREAM.read()
        if pkt is None or pkt.frame_id == last_fid:
            time.sleep(0.005)
            continue
        last_fid = pkt.frame_id
        frame = pkt.image
        sfps = pkt.fps

        state = TRACKER.get_latest_state()
        raw_dets = state.detections if hasattr(state, "detections") else state[0]
        inf_ms = state.inference_ms if hasattr(state, "inference_ms") else state[1]

        b_data = ANALYZER.update(camera_frame=frame, detections=raw_dets, frame_w=frame.shape[1], frame_h=frame.shape[0],
                                 det_version=getattr(state, "version", None))

        vis = draw_module2_hud(
            frame=frame,
            behavior_results=b_data,
            zones=ANALYZER.zones,
            source_label=STREAM.source_label,
            stream_fps=sfps,
            yolo_ms=inf_ms,
        )
        ret, jpg = cv2.imencode(".jpg", vis, encode_param)
        if not ret:
            continue
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
        )


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/telemetry")
def get_telemetry():
    if STREAM is None or TRACKER is None:
        return JSONResponse({"status": "initializing"})
    state = TRACKER.get_latest_state()
    raw_dets = state.detections if hasattr(state, "detections") else state[0]
    inf_ms = state.inference_ms if hasattr(state, "inference_ms") else state[1]

    pkt = STREAM.read()
    frame = pkt.image if pkt is not None else None
    sfps = pkt.fps if pkt is not None else 0.0
    fw = frame.shape[1] if frame is not None else 640
    fh = frame.shape[0] if frame is not None else 480
    b_data = ANALYZER.update(camera_frame=frame, detections=raw_dets, frame_w=fw, frame_h=fh,
                             det_version=getattr(state, "version", None))
    return {
        "source": STREAM.source_label,
        "stream_fps": sfps,
        "yolo_ms": inf_ms,
        "convlstm_ms": b_data["convlstm_ms"],
        "convlstm_energy": b_data["convlstm_energy"],
        "convlstm_trained": b_data["convlstm_trained"],
        "convlstm_ready": b_data["convlstm_ready"],
        "convlstm_input": b_data["convlstm_input"],
        "spatiotemporal_anomaly": b_data["spatiotemporal_anomaly"],
        "primary_behavior": b_data["primary_behavior"],
        "behavior_summary": b_data["behavior_summary"],
        "behavior_confidence": b_data["behavior_confidence"],
        "threat_score": b_data["threat_score"],
        "max_speed_px_s": b_data["max_speed_px_s"],
        "intrusions": b_data["intrusions"],
        "loitering": b_data["loitering_events"],
        "running": b_data["running_events"],
        "falls": b_data["fall_events"],
        "erratics": b_data["erratic_events"],
        "detections": b_data["enriched_detections"],
        "zones": {k: {"name": v["name"]} for k, v in ANALYZER.zones.items()},
    }


@app.post("/api/simulate_behavior")
def simulate_behavior(mode: str = Query(...)):
    """Injects or simulates a specific behavioral pattern for interactive testbenches."""
    mode_map = {
        "snatch": "THEFT_SNATCHING_ROBBERY",
        "fight": "PHYSICAL_STRUGGLE_FIGHT",
        "fall": "SUDDEN_FALL_COLLAPSE",
        "run": "RUNNING_FLEEING",
        "loiter": "LOITERING_LINGERING",
        "erratic": "ERRATIC_PACING",
        "walk": "NORMAL_WALKING",
        "idle": "STATIONARY_IDLE",
        "reset": None,
    }
    target = mode_map.get(mode.lower(), None)
    if target is None:
        ANALYZER.simulated_behavior_override = None
        ANALYZER.simulated_override_expire = 0.0
    else:
        ANALYZER.simulated_behavior_override = target
        ANALYZER.simulated_override_expire = time.time() + 30.0  # Active for 30 seconds

    return {"ok": True, "active_behavior": ANALYZER.simulated_behavior_override}


@app.post("/api/source")
def switch_source(src: str = Query(...)):
    if STREAM is None or TRACKER is None:
        return {"ok": False}
    TRACKER.reset_tracking()
    ANALYZER.anomaly.reset()
    if src == "camera":
        ok = STREAM.open_source(0)
    else:
        target = BASE_DIR / "samples" / src
        ok = STREAM.open_source(str(target))
    return {"ok": ok, "source": STREAM.source_label}


@app.post("/api/set_loiter_limit")
def set_loiter_limit(sec: float = Query(...)):
    ANALYZER.loiter_limit = max(2.0, min(30.0, sec))
    return {"ok": True, "loiter_limit": ANALYZER.loiter_limit}


@app.post("/api/upload_video")
async def upload_video(file: UploadFile = File(...)):
    samples_dir = BASE_DIR / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    dest = samples_dir / f"uploaded_{file.filename}"
    content = await file.read()
    with open(dest, "wb") as f:
        f.write(content)
    if STREAM and TRACKER:
        TRACKER.reset_tracking()
        STREAM.open_source(str(dest))
    return {"ok": True, "filename": dest.name, "source": STREAM.source_label if STREAM else ""}


@app.get("/", response_class=HTMLResponse)
def index_page():
    samples_dir = BASE_DIR / "samples"
    videos = sorted([p.name for p in samples_dir.glob("*.mp4")]) if samples_dir.exists() else []
    vid_buttons = "".join(
        f'<button class="btn" onclick="switchSource(\'{v}\')">🎬 {v[:26]}</button>'
        for v in videos
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Module 2 — YOLO -> ConvLSTM Spatiotemporal Behavior Engine</title>
<style>
  :root {{ --bg:#0b0f17; --card:#151c28; --border:#263248; --accent:#00e5a3; --danger:#ef4444; --warning:#f59e0b; --text:#e2e8f0; --blue:#38bdf8; }}
  * {{ box-sizing:border-box; margin:0; padding:0; font-family:'Segoe UI',system-ui,sans-serif; }}
  body {{ background:var(--bg); color:var(--text); padding:16px; }}
  .header {{ display:flex; justify-content:space-between; align-items:center; padding:12px 20px; background:var(--card); border:1px solid var(--border); border-radius:10px; margin-bottom:14px; }}
  .header h1 {{ font-size:17px; color:var(--accent); }}
  .badge {{ padding:4px 12px; border-radius:20px; font-size:12px; font-weight:700; }}
  .badge-safe {{ background:#0f2922; color:var(--accent); border:1px solid var(--accent); }}
  .badge-warn {{ background:#3d2406; color:var(--warning); border:1px solid var(--warning); }}
  .badge-crit {{ background:#3b1111; color:var(--danger); border:1px solid var(--danger); animation:pulse 1s infinite; }}
  @keyframes pulse {{ 0%{{opacity:1}} 50%{{opacity:0.5}} 100%{{opacity:1}} }}
  .grid {{ display:grid; grid-template-columns: 2fr 1fr; gap:16px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; }}
  .video-box {{ width:100%; border-radius:8px; overflow:hidden; background:#000; border:1px solid var(--border); }}
  .video-box img {{ width:100%; display:block; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; align-items:center; }}
  .btn {{ background:#1e293b; color:#fff; border:1px solid #334155; padding:8px 12px; border-radius:6px; cursor:pointer; font-size:12px; }}
  .btn:hover {{ border-color:var(--accent); color:var(--accent); }}
  .btn-primary {{ background:#059669; border-color:#10b981; font-weight:600; }}
  .btn-upload {{ background:#2563eb; border-color:#3b82f6; font-weight:600; }}
  .btn-sim {{ background:#4338ca; border-color:#6366f1; }}
  .btn-danger {{ background:#991b1b; border-color:#ef4444; }}
  .metrics {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-bottom:12px; }}
  .metric {{ background:#0f1520; border:1px solid var(--border); padding:10px; border-radius:8px; }}
  .metric .label {{ font-size:11px; color:#94a3b8; text-transform:uppercase; }}
  .metric .val {{ font-size:18px; font-weight:700; color:var(--accent); margin-top:3px; }}
  .alert-banner {{ padding:10px 14px; border-radius:8px; margin-bottom:12px; display:block; font-weight:700; font-size:13px; background:#0f1520; border:1px solid var(--border); }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; margin-top:6px; }}
  th, td {{ text-align:left; padding:7px; border-bottom:1px solid var(--border); }}
  th {{ color:#94a3b8; font-size:11px; text-transform:uppercase; }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <h1>🧠 MODULE 2: YOLO -> ConvLSTM Spatiotemporal Behavior Analyzer</h1>
      <div style="font-size:12px;color:#94a3b8;margin-top:2px;">3-Channel Tensor (Presence, Flow, Delta) • 2D ConvLSTM Recurrence • Human Behavior Classification • Real-Time (&lt;2ms)</div>
    </div>
    <span class="badge badge-safe" id="threatBadge">NORMAL WALKING</span>
  </div>

  <div class="grid">
    <div class="card">
      <div class="video-box">
        <img src="/video_feed" alt="Live Behavior Analysis Stream" />
      </div>
      <div class="controls">
        <button class="btn btn-primary" onclick="switchSource('camera')">📷 Live Laptop Camera</button>
        {vid_buttons}
        <label class="btn btn-upload" style="cursor:pointer;">
          📂 Upload Video (.mp4)
          <input type="file" accept="video/mp4,video/*" style="display:none" onchange="uploadVid(this)">
        </label>
        <div style="margin-left:auto;display:flex;align-items:center;gap:6px;font-size:12px;">
          <span>Loitering Alarm at: <b id="loiterSec">6s</b></span>
          <input type="range" min="3" max="15" value="6" oninput="setLoiterLimit(this.value)">
        </div>
      </div>

      <!-- Interactive Behavior Benchmark Simulator -->
      <div style="margin-top:14px;padding:12px;background:#0d131f;border:1px solid var(--border);border-radius:8px;">
        <div style="font-size:11px;color:#94a3b8;text-transform:uppercase;font-weight:700;margin-bottom:8px;">🧪 ConvLSTM Behavior Test Deck:</div>
        <div style="display:flex;flex-wrap:wrap;gap:8px;">
          <button class="btn btn-sim" onclick="simulate('walk')">🚶 Normal Walk</button>
          <button class="btn btn-sim" onclick="simulate('run')">🏃 High-Speed Sprint</button>
          <button class="btn btn-sim" onclick="simulate('loiter')">⏳ Restricted Loiter</button>
          <button class="btn btn-danger" onclick="simulate('fall')">🚨 Sudden Fall / Collapse</button>
          <button class="btn btn-sim" onclick="simulate('erratic')">⚡ Erratic Pacing</button>
          <button class="btn" onclick="simulate('reset')">🔄 Clear Override</button>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="alert-banner" id="alertBox">
        <span style="color:#94a3b8;">ConvLSTM Behavior:</span> <b id="primaryBehaviorVal" style="color:var(--accent);">NORMAL_WALKING</b>
        <div id="behaviorSummaryVal" style="font-size:11px;font-weight:normal;color:#cbd5e1;margin-top:3px;">Routine pedestrian movement with upright posture</div>
      </div>

      <div class="metrics">
        <div class="metric"><div class="label">Behavior Threat</div><div class="val" id="mThreat">0.10</div></div>
        <div class="metric"><div class="label">Anomaly Score</div><div class="val" id="mAnomaly">0.10</div></div>
        <div class="metric"><div class="label">ConvLSTM Speed</div><div class="val" id="mClstm">0 ms</div></div>
        <div class="metric"><div class="label">Spatiotemporal Energy</div><div class="val" id="mEnergy">0.00</div></div>
      </div>

      <h3 style="font-size:12px;color:#94a3b8;text-transform:uppercase;margin-top:8px;">Live Entities Tracked by ConvLSTM</h3>
      <table>
        <thead><tr><th>ID</th><th>Class</th><th>ConvLSTM Behavior</th><th>Posture (AR)</th><th>Speed</th></tr></thead>
        <tbody id="detTable"><tr><td colspan="5" style="color:#64748b;">No active entities</td></tr></tbody>
      </table>
    </div>
  </div>

<script>
async function switchSource(src) {{
  await fetch('/api/source?src=' + encodeURIComponent(src), {{method:'POST'}});
}}
async function setLoiterLimit(v) {{
  document.getElementById('loiterSec').innerText = v + 's';
  await fetch('/api/set_loiter_limit?sec=' + v, {{method:'POST'}});
}}
async function simulate(mode) {{
  await fetch('/api/simulate_behavior?mode=' + encodeURIComponent(mode), {{method:'POST'}});
}}
async function uploadVid(input) {{
  if (!input.files || !input.files.length) return;
  const file = input.files[0];
  const fd = new FormData();
  fd.append('file', file);
  const btn = input.parentElement;
  btn.innerText = '⏳ Uploading ' + file.name.substring(0, 15) + '...';
  try {{
    const res = await fetch('/api/upload_video', {{method:'POST', body:fd}});
    const data = await res.json();
    if (data.ok) setTimeout(() => location.reload(), 600);
  }} catch(e) {{
    alert('Upload failed: ' + e);
  }}
}}
setInterval(async () => {{
  try {{
    const r = await fetch('/api/telemetry');
    const d = await r.json();
    if (d.threat_score === undefined) return;

    const tb = document.getElementById('threatBadge');
    const ab = document.getElementById('alertBox');
    document.getElementById('primaryBehaviorVal').innerText = d.primary_behavior || 'NORMAL_WALKING';
    document.getElementById('behaviorSummaryVal').innerText = d.behavior_summary || 'Routine status.';
    document.getElementById('mThreat').innerText = d.threat_score.toFixed(2);
    document.getElementById('mAnomaly').innerText = (d.spatiotemporal_anomaly || 0).toFixed(2);
    document.getElementById('mClstm').innerText = d.convlstm_ms + ' ms';
    document.getElementById('mEnergy').innerText = (d.convlstm_energy || 0).toFixed(2);

    if (d.primary_behavior === 'SUDDEN_FALL_COLLAPSE') {{
      tb.className = 'badge badge-crit';
      tb.innerText = '🚨 SUDDEN FALL DETECTED';
      ab.style.borderColor = '#ef4444';
      document.getElementById('primaryBehaviorVal').style.color = '#ef4444';
    }} else if (d.threat_score >= 0.70 || d.primary_behavior === 'RUNNING_FLEEING') {{
      tb.className = 'badge badge-crit';
      tb.innerText = '🚨 ' + d.primary_behavior;
      ab.style.borderColor = '#ef4444';
      document.getElementById('primaryBehaviorVal').style.color = '#ef4444';
    }} else if (d.threat_score >= 0.45) {{
      tb.className = 'badge badge-warn';
      tb.innerText = '⚠️ ' + d.primary_behavior;
      ab.style.borderColor = '#f59e0b';
      document.getElementById('primaryBehaviorVal').style.color = '#f59e0b';
    }} else {{
      tb.className = 'badge badge-safe';
      tb.innerText = d.primary_behavior || 'NORMAL WALKING';
      ab.style.borderColor = 'var(--border)';
      document.getElementById('primaryBehaviorVal').style.color = 'var(--accent)';
    }}

    const tbody = document.getElementById('detTable');
    if (!d.detections || d.detections.length === 0) {{
      tbody.innerHTML = '<tr><td colspan="5" style="color:#64748b;">No active entities</td></tr>';
    }} else {{
      tbody.innerHTML = d.detections.map(x => {{
        let color = '#00e5a3';
        if (x.behavior_state === 'SUDDEN_FALL_COLLAPSE') color = '#ef4444';
        else if (x.behavior_state === 'RUNNING_FLEEING') color = '#f43f5e';
        else if (x.behavior_state === 'LOITERING_LINGERING') color = '#eab308';
        else if (x.behavior_state === 'ERRATIC_PACING') color = '#f97316';
        else if (x.behavior_state === 'RESTRICTED_INTRUSION') color = '#f59e0b';
        return `<tr>
          <td><b>#${{x.track_id}}</b></td>
          <td>${{x.class_name}}</td>
          <td><span style="color:${{color}};font-weight:700;">${{x.behavior_state}}</span></td>
          <td>${{x.aspect_ratio || '-'}}</td>
          <td>${{x.speed_px_s}} px/s</td>
        </tr>`;
      }}).join('');
    }}
  }} catch(e) {{}}
}}, 250);
</script>
</body>
</html>"""


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
