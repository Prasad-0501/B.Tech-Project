"""
SMARTGUARD: UNIFIED MULTI-MODAL EDGE AI SURVEILLANCE MISSION CONTROL
=====================================================================
Integrates:
  - Module 1: YOLOv8 Object Detection & ByteTrack Kalman Tracking
  - Module 2: Spatial Heatmap Projection & 2D ConvLSTM Spatiotemporal Behavior
  - Module 3: Google YAMNet Audio AI (AudioSet 521 Classes)
  - Module 4: Multi-Modal Fusion, Cross-Modal Synergy & SQLite Evidence Logger
  - Module 5: On-Device Cognitive LLM (takes ConvLSTM + YAMNet outputs -> decides action)

Mission Control: http://127.0.0.1:8000
"""

import os
import sys
import time
import json
import threading
from pathlib import Path
from typing import List, Dict, Any, Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, Query, UploadFile, File
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Import our verified modules
from modules.m1_yolo_tracker import ZeroLagVideoStream, YOLOTrackerEngine, CLASS_COLORS, safe_sample_path, list_samples
from modules.m2_behavior_zones import YOLOConvLSTMBehaviorAnalyzer, draw_module2_hud
from modules.m3_audio_ast import AudioStreamManager, AUDIO_SAMPLES_DIR
from modules.m4_fusion_engine import MultiModalFusionEngine, SNAPSHOTS_DIR
from modules.m4_rule_fusion import RuleBasedFusionEngine
from modules.m5_llm_dispatcher import LLMCognitiveDispatcher
from modules.iot_buzzer import SmartGuardIoTController

app = FastAPI(title="SmartGuard Multi-Modal Edge AI Surveillance")

# Mount snapshots directory to serve captured evidence images in UI
app.mount("/snapshots", StaticFiles(directory=str(SNAPSHOTS_DIR)), name="snapshots")

# Global subsystem state
STREAM: Optional[ZeroLagVideoStream] = None
TRACKER: Optional[YOLOTrackerEngine] = None
BEHAVIOR: YOLOConvLSTMBehaviorAnalyzer = YOLOConvLSTMBehaviorAnalyzer()
AUDIO_MGR: Optional[AudioStreamManager] = None
FUSION: MultiModalFusionEngine = MultiModalFusionEngine()
RULE_ENGINE: RuleBasedFusionEngine = RuleBasedFusionEngine()
LLM_DISPATCHER: Optional[LLMCognitiveDispatcher] = None
IOT_BUZZER: SmartGuardIoTController = SmartGuardIoTController()
LLM_LOCK = threading.Lock()
LLM_WAKE_EVENT = threading.Event()
LLM_WORKER_RUNNING = False
LLM_THREAD: Optional[threading.Thread] = None

LATEST_FUSION_RESULT: Dict[str, Any] = {
    "threat_level": "NORMAL",
    "fused_score": 0.05,
    "visual_score": 0.05,
    "audio_score": 0.05,
    "behavior_score": 0.05,
    "synergy_boost": 0.0,
    "behavior_desc": "Normal Movement",
    "top_sound": "Silence",
    "audio_cat": "Normal Ambient",
}

LATEST_LLM_STATE: Dict[str, Any] = {
    "telemetry": {},
    "fused_score": 0.05,
    "rule_id": "R17_SECURE_AMBIENT_BASELINE",
    "threat_level": "NORMAL",
}

LATEST_LLM_DECISION: Dict[str, Any] = {
    "incident_type": "PERIMETER_SECURE_BASELINE",
    "decided_action": "MONITOR_ONLY",
    "human_reasoning": "ConvLSTM and Google YAMNet report routine baseline conditions. No action required.",
    "dispatch_brief": "Passive surveillance monitoring active.",
    "action_status": "PASSIVE_MONITORING",
    "latency_ms": 0.0,
    "rule_id": "R17_SECURE_AMBIENT_BASELINE",
    "inputs_used": {"convlstm_behavior": "NORMAL_WALKING", "audio_event": "Silence"},
    "updated_at": 0.0,
}


def _execute_llm_action(decision: Dict[str, Any], score: float, rule_id: str, telemetry: Dict[str, Any]) -> str:
    """Translates LLM decision into an explicit surveillance system response."""
    action = str(decision.get("decided_action", "MONITOR_ONLY")).upper()
    if "LOCKDOWN" in action or "LOCK_SECTOR" in action:
        status = "SECTOR_LOCKDOWN_AND_ALARM"
    elif "INTERCEPT" in action or "DISPATCH" in action:
        status = "SECURITY_DISPATCH_ALERT"
    elif "SIREN" in action:
        status = "EMERGENCY_SIREN_PROTOCOL"
    elif "INTERCOM" in action:
        status = "INTERCOM_WARNING_ISSUED"
    else:
        status = "PASSIVE_MONITORING"

    if status != "PASSIVE_MONITORING":
        print(
            f"[Module 5 LLM Action] {action} ({status}) | Score={score:.2f} | "
            f"ConvLSTM={telemetry.get('convlstm_behavior')} | YAMNet={telemetry.get('audio_event')} | "
            f"Reason: {decision.get('human_reasoning', '')}",
            flush=True,
        )
    if IOT_BUZZER is not None:
        with LLM_LOCK:
            t_lvl = str(LATEST_LLM_STATE.get("threat_level", "NORMAL"))
        IOT_BUZZER.update_from_surveillance(
            threat_level=t_lvl,
            decided_action=action,
            fused_score=score,
            behavior=str(telemetry.get("convlstm_behavior", "")),
        )
    return status


def _build_llm_telemetry(raw_dets: List[Dict[str, Any]], b_data: Dict[str, Any], a_data: Dict[str, Any], rule_res: Dict[str, Any]) -> Dict[str, Any]:
    """Extracts ConvLSTM + Google YAMNet structured telemetry for the LLM."""
    base = dict(rule_res.get("inputs_summary", {}))
    base.update({
        "convlstm_behavior": b_data.get("primary_behavior", "NORMAL_WALKING"),
        "convlstm_confidence": round(float(b_data.get("behavior_confidence", 0.0)), 2),
        "spatiotemporal_anomaly": round(float(b_data.get("spatiotemporal_anomaly", 0.0)), 2),
        "convlstm_energy": round(float(b_data.get("convlstm_energy", 0.0)), 2),
        "behavior_summary": b_data.get("behavior_summary", ""),
        "audio_event": a_data.get("top_yamnet_class", "Silence"),
        "audio_category": a_data.get("surveillance_category", "Normal Ambient"),
        "audio_threat": round(float(a_data.get("threat_score", 0.05)), 2),
        "audio_db": round(float(a_data.get("db_level", -65.0)), 1),
        "dominant_hz": round(float(a_data.get("dominant_hz", 0.0)), 0),
        "voice_detected": bool(a_data.get("voice_detected", False)),
        "voice_status": a_data.get("voice_status", "Silent / Ambient"),
        "yolo_persons": sum(1 for d in raw_dets if d.get("class_name") == "Person"),
    })
    return base


def _sync_fusion_and_llm_state(raw_dets: List[Dict[str, Any]], b_data: Dict[str, Any], a_data: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Computes fusion/rule outputs and updates LATEST_FUSION_RESULT & LATEST_LLM_STATE."""
    global LATEST_FUSION_RESULT
    if IOT_BUZZER.should_damp_live_mic(a_data.get("source", "")):
        if str(a_data.get("surveillance_category", "")) == "Siren / Security Alarm":
            a_data = dict(a_data)
            a_data["surveillance_category"] = "Normal Ambient"
            a_data["threat_score"] = 0.05
    fusion_res = FUSION.fuse(
        visual_data={"detections": raw_dets},
        behavior_data=b_data,
        audio_data=a_data,
    )
    rule_res = RULE_ENGINE.evaluate({"detections": raw_dets}, b_data, a_data)
    rule_score = float(rule_res.get("fused_score", 0.05))
    llm_score = max(float(fusion_res.get("fused_score", 0.05)), rule_score)
    llm_telem = _build_llm_telemetry(raw_dets, b_data, a_data, rule_res)
    eff_threat = rule_res.get("threat_level", fusion_res.get("threat_level", "NORMAL"))
    if fusion_res.get("threat_level") == "CRITICAL":
        eff_threat = "CRITICAL"
    elif eff_threat != "CRITICAL" and fusion_res.get("threat_level") == "WARNING":
        eff_threat = "WARNING"

    # Keep dashboard Fusion Dial & incident logger synchronized with deterministic Rule Engine escalations
    fusion_res["fused_score"] = round(llm_score, 2)
    fusion_res["threat_level"] = eff_threat
    if rule_score >= float(fusion_res.get("behavior_score", 0.0)) and rule_res.get("rule_id", "") != "R17_SECURE_AMBIENT_BASELINE":
        fusion_res["behavior_score"] = round(max(float(fusion_res.get("behavior_score", 0.05)), float(b_data.get("threat_score", 0.05))), 2)
        if rule_res.get("reasoning"):
            fusion_res["summary"] = str(rule_res["reasoning"])
    if eff_threat in ("WARNING", "CRITICAL") and not fusion_res.get("should_record", False):
        now_ts = time.time()
        if now_ts - FUSION.last_incident_time > FUSION.incident_cooldown_sec:
            FUSION.last_incident_time = now_ts
            fusion_res["should_record"] = True
            if not fusion_res.get("summary"):
                fusion_res["summary"] = str(rule_res.get("reasoning") or fusion_res.get("behavior_desc", "Security Event"))

    prev_threat = "NORMAL"
    with LLM_LOCK:
        prev_threat = str(LATEST_LLM_STATE.get("threat_level", "NORMAL"))
        LATEST_LLM_STATE["telemetry"] = llm_telem
        LATEST_LLM_STATE["fused_score"] = llm_score
        LATEST_LLM_STATE["rule_id"] = rule_res.get("rule_id", "R17_SECURE_AMBIENT_BASELINE")
        LATEST_LLM_STATE["threat_level"] = eff_threat
        cur_dec = dict(LATEST_LLM_DECISION)

    if eff_threat == "CRITICAL" and prev_threat != "CRITICAL":
        LLM_WAKE_EVENT.set()

    IOT_BUZZER.update_from_surveillance(
        threat_level=eff_threat,
        decided_action=str(cur_dec.get("decided_action", "MONITOR_ONLY")),
        fused_score=llm_score,
        behavior=str(b_data.get("primary_behavior", "")),
    )

    fusion_res["detections"] = raw_dets
    fusion_res["b_data"] = b_data
    LATEST_FUSION_RESULT = fusion_res
    return fusion_res, cur_dec


def _llm_worker():
    global LATEST_LLM_DECISION
    last_run_time = 0.0
    last_sig = None

    while LLM_WORKER_RUNNING:
        woken = LLM_WAKE_EVENT.wait(timeout=0.30)
        if woken:
            LLM_WAKE_EVENT.clear()
        if LLM_DISPATCHER is None:
            continue
        try:
            with LLM_LOCK:
                st = dict(LATEST_LLM_STATE)
            telemetry = st.get("telemetry") or {}
            if not telemetry:
                continue

            score = float(st.get("fused_score", 0.05))
            rule_id = str(st.get("rule_id", "R17_SECURE_AMBIENT_BASELINE"))
            threat_level = str(st.get("threat_level", "NORMAL"))
            sig = (
                threat_level,
                telemetry.get("convlstm_behavior"),
                telemetry.get("audio_category"),
                telemetry.get("audio_event") if score >= 0.40 else "",
            )

            now = time.time()
            is_elevated = (score >= 0.40) or (threat_level in ("WARNING", "CRITICAL"))
            cooldown = 2.5 if is_elevated else 4.5
            sig_changed = (sig != last_sig)

            if last_run_time == 0.0 or woken or (sig_changed and (now - last_run_time) >= 0.5) or (is_elevated and (now - last_run_time) >= cooldown):
                last_run_time = now
                last_sig = sig
                dec, lat_ms = LLM_DISPATCHER.reason(telemetry, score, rule_id)
                act_status = _execute_llm_action(dec, score, rule_id, telemetry)
                with LLM_LOCK:
                    LATEST_LLM_DECISION = {
                        "incident_type": dec.get("incident_type", "MONITORING"),
                        "decided_action": dec.get("decided_action", "MONITOR_ONLY"),
                        "human_reasoning": dec.get("human_reasoning", ""),
                        "dispatch_brief": dec.get("dispatch_brief", ""),
                        "action_status": act_status,
                        "latency_ms": lat_ms,
                        "rule_id": rule_id,
                        "inputs_used": {
                            "convlstm_behavior": telemetry.get("convlstm_behavior", "NORMAL_WALKING"),
                            "spatiotemporal_anomaly": telemetry.get("spatiotemporal_anomaly", 0.0),
                            "audio_event": telemetry.get("audio_event", "Silence"),
                            "audio_category": telemetry.get("audio_category", "Normal Ambient"),
                            "audio_db": telemetry.get("audio_db", -65.0),
                            "voice_detected": telemetry.get("voice_detected", False),
                        },
                        "updated_at": now,
                    }
        except Exception:
            pass


@app.on_event("startup")
def on_startup():
    global STREAM, TRACKER, AUDIO_MGR, LLM_DISPATCHER, LLM_WORKER_RUNNING, LLM_THREAD
    print("=" * 70, flush=True)
    print("  [+] SMARTGUARD MULTI-MODAL EDGE AI SURVEILLANCE RUNNING", flush=True)
    print("  [+] Vision Engine   : YOLOv8n + ByteTrack (MS COCO)", flush=True)
    print("  [+] Behavior Engine : 2D ConvLSTM Spatiotemporal Heatmaps", flush=True)
    print("  [+] Acoustic AI     : Google YAMNet (AudioSet 521 Classes)", flush=True)
    print("  [+] Cognitive LLM   : Qwen2.5-0.5B-Instruct Action Reasoner", flush=True)
    print("  [+] Mission Control : http://127.0.0.1:8000", flush=True)
    print("=" * 70, flush=True)

    LLM_DISPATCHER = LLMCognitiveDispatcher()
    IOT_BUZZER.start()
    STREAM = ZeroLagVideoStream(source=0, width=640, height=480)
    TRACKER = YOLOTrackerEngine(conf_threshold=0.35, imgsz=416)
    TRACKER.start_async_worker(STREAM)
    AUDIO_MGR = AudioStreamManager()
    LLM_WORKER_RUNNING = True
    LLM_THREAD = threading.Thread(target=_llm_worker, daemon=True)
    LLM_THREAD.start()


@app.on_event("shutdown")
def on_shutdown():
    global LLM_WORKER_RUNNING
    LLM_WORKER_RUNNING = False
    if LLM_THREAD and LLM_THREAD.is_alive():
        LLM_THREAD.join(timeout=1.0)
    if TRACKER:
        TRACKER.stop_async_worker()
    if STREAM:
        STREAM.stop()
    if AUDIO_MGR:
        AUDIO_MGR.stop()
    IOT_BUZZER.stop()


# ---------------------------------------------------------------------------
# MJPEG Video Feed with Full Visual Telemetry
# ---------------------------------------------------------------------------
def mjpeg_generator():
    global LATEST_FUSION_RESULT
    last_fid = -1
    last_loop = -1
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 82]

    while True:
        try:
            if STREAM is None or TRACKER is None or AUDIO_MGR is None:
                time.sleep(0.02)
                continue

            cur_loop = getattr(STREAM, "loop_count", 0)
            if last_loop != -1 and cur_loop != last_loop:
                TRACKER.reset_tracking()
                BEHAVIOR.reset_state()
            last_loop = cur_loop

            pkt = STREAM.read()
            if pkt is None or pkt.frame_id == last_fid:
                time.sleep(0.005)
                continue
            last_fid = pkt.frame_id
            frame = pkt.image
            sfps = pkt.fps

            # 1. Vision Detections
            state = TRACKER.get_latest_state()
            raw_dets = state.detections if hasattr(state, "detections") else state[0]
            inf_ms = state.inference_ms if hasattr(state, "inference_ms") else state[1]

            # 2. Spatiotemporal Behavior (ConvLSTM) - Fed directly with camera frame!
            fw = frame.shape[1]
            fh = frame.shape[0]
            det_ver = getattr(state, "version", None)
            det_ts = getattr(state, "frame_ts", None)
            b_data = BEHAVIOR.update(camera_frame=frame, detections=raw_dets, frame_w=fw, frame_h=fh, timestamp=det_ts, det_version=det_ver)

            # 3. Audio AI (Google YAMNet)
            a_data = AUDIO_MGR.get_state()

            # 4. Multi-Modal Fusion Engine + Rule Classifier + LLM Telemetry Feed
            fusion_res, cur_dec = _sync_fusion_and_llm_state(raw_dets, b_data, a_data)

            # 5. Draw Visual HUD
            vis = draw_module2_hud(
                frame=frame,
                behavior_results=b_data,
                zones=BEHAVIOR.zones,
                source_label=STREAM.source_label,
                stream_fps=sfps,
                yolo_ms=inf_ms,
            )

            # 6. Automatic Snapshot Capture on Incident (include LLM action & reasoning)
            if fusion_res.get("should_record", False):
                snap_name = f"incident_{int(time.time())}.jpg"
                snap_path = SNAPSHOTS_DIR / snap_name
                cv2.imwrite(str(snap_path), vis)
                log_rec = dict(fusion_res)
                if cur_dec.get("decided_action"):
                    log_rec["behavior_desc"] = cur_dec["decided_action"]
                    log_rec["summary"] = f"[{cur_dec['decided_action']}] {cur_dec.get('human_reasoning', fusion_res.get('summary', ''))}"
                FUSION.log_incident_to_db(log_rec, snapshot_path=f"/snapshots/{snap_name}")

            ret, jpg = cv2.imencode(".jpg", vis, encode_param)
            if not ret:
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
            )
        except Exception as gen_err:
            time.sleep(0.02)
            continue


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# ---------------------------------------------------------------------------
# Telemetry & Control API Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/telemetry")
def get_telemetry():
    if STREAM is None or TRACKER is None or AUDIO_MGR is None:
        return JSONResponse({"status": "initializing"})

    pkt = STREAM.read()
    sfps = pkt.fps if pkt is not None else 0.0
    state = TRACKER.get_latest_state()
    inf_ms = state.inference_ms if hasattr(state, "inference_ms") else state[1]
    raw_dets = state.detections if hasattr(state, "detections") else state[0]
    a_data = AUDIO_MGR.get_state()
    b_data = LATEST_FUSION_RESULT.get("b_data", {})
    if not b_data and BEHAVIOR:
        b_data = getattr(BEHAVIOR, "_last_result", {}) or {}

    with LLM_LOCK:
        llm_dec = dict(LATEST_LLM_DECISION)

    return {
        "source": STREAM.source_label,
        "audio_source": a_data.get("source", "Mic"),
        "stream_fps": sfps,
        "yolo_ms": inf_ms,
        "audio_db": a_data.get("db_level", -60.0),
        "top_sound": a_data.get("top_yamnet_class", "Silence"),
        "audio_category": a_data.get("surveillance_category", "Normal Ambient"),
        "audio_confidence": a_data.get("confidence", 0.98),
        "voice_detected": a_data.get("voice_detected", False),
        "voice_status": a_data.get("voice_status", "Silent / Ambient"),
        "dominant_hz": a_data.get("dominant_hz", 0.0),
        "mic_muted": a_data.get("mic_muted", False),
        # ConvLSTM Spatiotemporal Outputs
        "convlstm_behavior": b_data.get("primary_behavior", "NORMAL_WALKING"),
        "convlstm_summary": b_data.get("behavior_summary", "Normal Movement"),
        "convlstm_confidence": b_data.get("behavior_confidence", 0.95),
        "convlstm_anomaly": b_data.get("spatiotemporal_anomaly", 0.05),
        "convlstm_energy": b_data.get("convlstm_energy", 0.05),
        "convlstm_ms": b_data.get("convlstm_ms", 1.5),
        "convlstm_trained": b_data.get("convlstm_trained", True),
        "convlstm_ready": b_data.get("convlstm_ready", True),
        "convlstm_input": b_data.get("convlstm_input", "camera"),
        # LLM Cognitive Action Outputs (ConvLSTM + Google YAMNet -> Action)
        "llm_ready": bool(LLM_DISPATCHER and LLM_DISPATCHER.is_ready),
        "llm_model": LLMCognitiveDispatcher.MODEL_ID,
        "llm_incident_type": llm_dec.get("incident_type", "PERIMETER_SECURE_BASELINE"),
        "llm_decided_action": llm_dec.get("decided_action", "MONITOR_ONLY"),
        "llm_human_reasoning": llm_dec.get("human_reasoning", ""),
        "llm_dispatch_brief": llm_dec.get("dispatch_brief", ""),
        "llm_action_status": llm_dec.get("action_status", "PASSIVE_MONITORING"),
        "llm_latency_ms": llm_dec.get("latency_ms", 0.0),
        "llm_rule_id": llm_dec.get("rule_id", "R17_SECURE_AMBIENT_BASELINE"),
        "llm_inputs_used": llm_dec.get("inputs_used", {}),
        # Fusion scores
        "fused_threat": LATEST_FUSION_RESULT.get("threat_level", "NORMAL"),
        "fused_score": LATEST_FUSION_RESULT.get("fused_score", 0.05),
        "visual_score": LATEST_FUSION_RESULT.get("visual_score", 0.05),
        "audio_score": LATEST_FUSION_RESULT.get("audio_score", 0.05),
        "behavior_score": LATEST_FUSION_RESULT.get("behavior_score", 0.05),
        "synergy_boost": LATEST_FUSION_RESULT.get("synergy_boost", 0.0),
        "behavior_desc": LATEST_FUSION_RESULT.get("behavior_desc", "Normal Movement"),
        "detected_count": len(raw_dets),
        "detections": raw_dets,
        "iot": IOT_BUZZER.get_state(),
    }


@app.post("/api/force_reason")
def force_reason():
    """Runs immediate LLM reasoning & action selection on current ConvLSTM + YAMNet outputs."""
    global LATEST_LLM_DECISION
    if STREAM is None or TRACKER is None or AUDIO_MGR is None or LLM_DISPATCHER is None:
        return {"ok": False, "error": "System initializing"}

    pkt = STREAM.read()
    frame = pkt.image if pkt is not None else None
    state = TRACKER.get_latest_state()
    raw_dets = state.detections if hasattr(state, "detections") else state[0]
    b_data = LATEST_FUSION_RESULT.get("b_data") or getattr(BEHAVIOR, "_last_result", {}) or {}
    if not b_data and frame is not None:
        b_data = BEHAVIOR.update(camera_frame=frame, detections=raw_dets, frame_w=frame.shape[1], frame_h=frame.shape[0], det_version=getattr(state, "version", None))
    a_data = AUDIO_MGR.get_state()

    rule_res = RULE_ENGINE.evaluate({"detections": raw_dets}, b_data, a_data)
    fusion_res = FUSION.fuse({"detections": raw_dets}, b_data, a_data)
    score = max(float(fusion_res.get("fused_score", 0.05)), float(rule_res.get("fused_score", 0.05)))
    rule_id = str(rule_res.get("rule_id", "R17_SECURE_AMBIENT_BASELINE"))
    telemetry = _build_llm_telemetry(raw_dets, b_data, a_data, rule_res)

    dec, lat_ms = LLM_DISPATCHER.reason(telemetry, score, rule_id)
    act_status = _execute_llm_action(dec, score, rule_id, telemetry)
    updated = {
        "incident_type": dec.get("incident_type", "MONITORING"),
        "decided_action": dec.get("decided_action", "MONITOR_ONLY"),
        "human_reasoning": dec.get("human_reasoning", ""),
        "dispatch_brief": dec.get("dispatch_brief", ""),
        "action_status": act_status,
        "latency_ms": lat_ms,
        "rule_id": rule_id,
        "inputs_used": {
            "convlstm_behavior": telemetry.get("convlstm_behavior", "NORMAL_WALKING"),
            "spatiotemporal_anomaly": telemetry.get("spatiotemporal_anomaly", 0.0),
            "audio_event": telemetry.get("audio_event", "Silence"),
            "audio_category": telemetry.get("audio_category", "Normal Ambient"),
            "audio_db": telemetry.get("audio_db", -65.0),
            "voice_detected": telemetry.get("voice_detected", False),
        },
        "updated_at": time.time(),
    }
    with LLM_LOCK:
        LATEST_LLM_DECISION = updated
    return {"ok": True, "decision": updated}


@app.get("/api/incidents")
def get_incidents():
    return FUSION.get_recent_incidents(limit=10)


@app.get("/api/iot/status")
def iot_status():
    return {"ok": True, "iot": IOT_BUZZER.get_state()}


@app.post("/api/iot/buzzer/test")
def iot_buzzer_test():
    return {"ok": True, "iot": IOT_BUZZER.trigger_test(duration_s=1.5)}


@app.post("/api/iot/buzzer/silence")
def iot_buzzer_silence():
    return {"ok": True, "iot": IOT_BUZZER.silence(cooldown_s=12.0)}


@app.post("/api/iot/buzzer/arm")
def iot_buzzer_arm(enabled: bool = Query(...)):
    return {"ok": True, "iot": IOT_BUZZER.set_armed(enabled)}


@app.post("/api/iot/buzzer/browser")
def iot_buzzer_browser(enabled: bool = Query(...)):
    return {"ok": True, "iot": IOT_BUZZER.set_browser_enabled(enabled)}


@app.post("/api/iot/buzzer/pc_speaker")
def iot_buzzer_pc_speaker(enabled: bool = Query(...)):
    return {"ok": True, "iot": IOT_BUZZER.set_pc_speaker_enabled(enabled)}


@app.post("/api/iot/buzzer/mode")
def iot_buzzer_mode(mode: str = Query("active")):
    return {"ok": True, "iot": IOT_BUZZER.set_buzzer_mode(mode)}


@app.post("/api/iot/gate/close")
def iot_gate_close():
    return {"ok": True, "iot": IOT_BUZZER.close_gate()}


@app.post("/api/iot/gate/open")
def iot_gate_open():
    return {"ok": True, "iot": IOT_BUZZER.open_gate(cooldown_s=10.0)}


@app.post("/api/iot/gate/auto")
def iot_gate_auto(enabled: bool = Query(...)):
    return {"ok": True, "iot": IOT_BUZZER.set_gate_auto_lock(enabled)}


@app.post("/api/iot/reconnect")
def iot_reconnect():
    return {"ok": True, "iot": IOT_BUZZER.reconnect()}


@app.post("/api/switch_video")
def switch_video(src: str = Query(...)):
    if STREAM is None or TRACKER is None:
        return {"ok": False}
    if src == "camera":
        ok = STREAM.open_source(0)
    else:
        target = BASE_DIR / "samples" / src
        ok = STREAM.open_source(str(target))
    TRACKER.reset_tracking()
    BEHAVIOR.reset_state()
    LLM_WAKE_EVENT.set()
    return {"ok": ok, "source": STREAM.source_label}


@app.post("/api/switch_audio")
def switch_audio(src: str = Query(...)):
    if AUDIO_MGR is None:
        return {"ok": False}
    if src == "mic":
        ok = AUDIO_MGR.start_live_mic()
    else:
        target = AUDIO_SAMPLES_DIR / src
        ok = AUDIO_MGR.load_audio_file(target)

    if ok and TRACKER is not None:
        # Wait briefly for AudioStreamManager's first YAMNet classification on the new source
        deadline = time.time() + 0.35
        a_data = AUDIO_MGR.get_state()
        while time.time() < deadline:
            a_data = AUDIO_MGR.get_state()
            if src == "mic" or str(a_data.get("source", "")).endswith(src):
                if src == "mic" or a_data.get("top_yamnet_class") != "Silence" or "ambient" in src.lower():
                    break
            time.sleep(0.03)
        state = TRACKER.get_latest_state()
        raw_dets = state.detections if hasattr(state, "detections") else state[0]
        b_data = LATEST_FUSION_RESULT.get("b_data") or getattr(BEHAVIOR, "_last_result", {}) or {}
        _sync_fusion_and_llm_state(raw_dets, b_data, a_data)
        LLM_WAKE_EVENT.set()
    return {"ok": ok, "source": AUDIO_MGR.current_source}


@app.post("/api/upload_video")
async def upload_video(file: UploadFile = File(...)):
    samples_dir = BASE_DIR / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    dest = samples_dir / f"uploaded_{file.filename}"
    content = await file.read()
    with open(dest, "wb") as f:
        f.write(content)
    if STREAM and TRACKER:
        STREAM.open_source(str(dest))
        TRACKER.reset_tracking()
        BEHAVIOR.reset_state()
        LLM_WAKE_EVENT.set()
    return {"ok": True, "filename": dest.name}


# ---------------------------------------------------------------------------
# Unified Mission Control Web UI
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def index_page():
    samples_dir = BASE_DIR / "samples"
    videos = sorted([p.name for p in samples_dir.glob("*.mp4")]) if samples_dir.exists() else []
    vid_buttons = "".join(
        f'<button class="btn" onclick="switchVideo(\'{v}\')">🎬 {v[:22]}</button>'
        for v in videos
    )

    audio_files = sorted([p.name for p in AUDIO_SAMPLES_DIR.glob("*.wav")])
    audio_buttons = "".join(
        f'<button class="btn btn-audio" onclick="switchAudio(\'{a}\')">🔊 {a.replace(".wav","").replace("_"," ").title()[:18]}</button>'
        for a in audio_files
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>SmartGuard — Multi-Modal Edge AI Surveillance</title>
<style>
  :root {{ --bg:#090d16; --card:#131a29; --card-header:#182235; --border:#223049; --accent:#00e5a3; --danger:#ef4444; --warning:#f59e0b; --text:#e2e8f0; }}
  * {{ box-sizing:border-box; margin:0; padding:0; font-family:'Segoe UI',system-ui,sans-serif; }}
  body {{ background:var(--bg); color:var(--text); padding:16px; }}
  .header {{ display:flex; justify-content:space-between; align-items:center; padding:14px 22px; background:var(--card); border:1px solid var(--border); border-radius:10px; margin-bottom:14px; }}
  .header h1 {{ font-size:18px; color:var(--accent); display:flex; align-items:center; gap:8px; }}
  .badge {{ padding:5px 14px; border-radius:20px; font-size:12px; font-weight:700; letter-spacing:0.5px; }}
  .badge-safe {{ background:#0f2922; color:var(--accent); border:1px solid var(--accent); }}
  .badge-warn {{ background:#3d2406; color:var(--warning); border:1px solid var(--warning); }}
  .badge-crit {{ background:#3b1111; color:var(--danger); border:1px solid var(--danger); animation:pulse 1s infinite; }}
  @keyframes pulse {{ 0%{{opacity:1}} 50%{{opacity:0.5}} 100%{{opacity:1}} }}
  .layout {{ display:grid; grid-template-columns: 2fr 1fr; gap:16px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; margin-bottom:16px; }}
  .card-title {{ font-size:12px; color:#94a3b8; text-transform:uppercase; font-weight:700; margin-bottom:12px; display:flex; justify-content:space-between; }}
  .video-box {{ width:100%; border-radius:8px; overflow:hidden; background:#000; border:1px solid var(--border); position:relative; }}
  .video-box img {{ width:100%; display:block; }}
  .controls-bar {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; align-items:center; }}
  .btn {{ background:#1e293b; color:#fff; border:1px solid #334155; padding:8px 12px; border-radius:6px; cursor:pointer; font-size:12px; transition:0.15s; }}
  .btn:hover {{ border-color:var(--accent); color:var(--accent); }}
  .btn-primary {{ background:#059669; border-color:#10b981; font-weight:600; }}
  .btn-upload {{ background:#2563eb; border-color:#3b82f6; font-weight:600; }}
  .btn-audio {{ background:#312e81; border-color:#4338ca; }}
  .meter-container {{ background:#0d131f; border:1px solid var(--border); border-radius:8px; padding:14px; margin-bottom:12px; }}
  .meter-bar {{ background:#1e293b; height:16px; border-radius:8px; overflow:hidden; margin-top:6px; }}
  .meter-fill {{ height:100%; width:0%; transition:width 0.2s; }}
  .fusion-dial {{ text-align:center; padding:14px; background:#0d131f; border:1px solid var(--border); border-radius:8px; margin-bottom:12px; }}
  .fusion-score {{ font-size:38px; font-weight:800; color:var(--accent); }}
  .grid-metrics {{ display:grid; grid-template-columns: repeat(3, 1fr); gap:8px; margin-bottom:12px; }}
  .metric-pill {{ background:#0d131f; border:1px solid var(--border); padding:10px; border-radius:6px; text-align:center; }}
  .metric-label {{ font-size:10px; color:#94a3b8; text-transform:uppercase; }}
  .metric-val {{ font-size:16px; font-weight:700; color:var(--accent); margin-top:3px; }}
  .incident-row {{ display:flex; gap:10px; padding:10px; border-bottom:1px solid var(--border); font-size:12px; align-items:center; }}
  .incident-snap {{ width:60px; height:42px; border-radius:4px; object-fit:cover; border:1px solid var(--border); background:#000; }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <h1>🛡️ SMARTGUARD: Multi-Modal Edge AI Surveillance</h1>
      <div style="font-size:12px;color:#94a3b8;margin-top:2px;">YOLOv8 + ByteTrack • 2D ConvLSTM Spatiotemporal • Google YAMNet AudioSet • Cross-Modal Fusion</div>
    </div>
    <span class="badge badge-safe" id="threatBadge">NORMAL MONITORING</span>
  </div>

  <div class="layout">
    <!-- Left Column: Vision & Video Feed -->
    <div>
      <div class="card">
        <div class="card-title">
          <span>Live Visual Stream (YOLOv8 + ConvLSTM Heatmap)</span>
          <span id="srcLabel" style="color:var(--accent);">Camera 0</span>
        </div>
        <div class="video-box">
          <img src="/video_feed" alt="Surveillance Video Feed" />
        </div>
        <div class="controls-bar">
          <button class="btn btn-primary" onclick="switchVideo('camera')">📷 Live Camera</button>
          {vid_buttons}
          <label class="btn btn-upload" style="cursor:pointer;">
            📂 Upload MP4 <input type="file" accept="video/mp4,video/*" style="display:none" onchange="uploadVid(this)">
          </label>
        </div>
      </div>

      <!-- ConvLSTM Spatiotemporal Anomaly Channel -->
      <div class="card">
        <div class="card-title">
          <span>🧠 ConvLSTM Spatiotemporal Anomaly Engine (Next-Frame Error)</span>
          <span id="clstmInputBadge" style="color:var(--accent);font-size:11px;text-transform:none;">Mode: Camera Direct (64×64)</span>
        </div>
        <div class="meter-container" style="margin-top:0;margin-bottom:0;">
          <div style="display:flex;justify-content:space-between;font-size:12px;">
            <span>Spatiotemporal Anomaly Score: <b id="clstmScoreVal">0.05</b></span>
            <span>Predicted State: <b id="clstmBehaviorBadge" style="color:var(--accent);">NORMAL_WALKING</b></span>
          </div>
          <div class="meter-bar">
            <div class="meter-fill" id="clstmMeterFill" style="background:linear-gradient(90deg, #00e5a3, #f59e0b, #ef4444);width:5%;"></div>
          </div>
          <div style="display:flex;justify-content:space-between;font-size:11px;color:#94a3b8;margin-top:8px;">
            <span>Summary: <b id="clstmSummaryText" style="color:#cbd5e1;">Normal Dynamics</b></span>
            <span id="clstmStatsText">1.5 ms | Energy: 0.05</span>
          </div>
        </div>
      </div>

      <!-- Audio Anomaly Controls -->
      <div class="card">
        <div class="card-title">
          <span>Acoustic Anomaly Channel (Google YAMNet AudioSet)</span>
          <span id="audioSrcBadge" style="color:var(--accent);font-size:11px;text-transform:none;">Mic</span>
        </div>
        <div class="controls-bar" style="margin-top:0;">
          <button class="btn btn-primary" onclick="switchAudio('mic')">🎙️ Live Laptop Mic</button>
          {audio_buttons}
        </div>
        <div class="meter-container" style="margin-top:12px;margin-bottom:0;">
          <div style="display:flex;justify-content:space-between;font-size:12px;">
            <span>Microphone Sound Level: <b id="dbVal">-60 dB</b></span>
            <span>Acoustic AI: <b id="topSound" style="color:var(--accent);">Silence</b></span>
          </div>
          <div class="meter-bar">
            <div class="meter-fill" id="meterFill" style="background:linear-gradient(90deg, #00e5a3, #f59e0b, #ef4444);"></div>
          </div>
          <div style="display:flex;justify-content:space-between;font-size:11px;color:#94a3b8;margin-top:8px;">
            <span>Voice / VAD: <b id="voiceStatusText" style="color:#cbd5e1;">Silent / Ambient</b></span>
            <span id="pitchHzText">Pitch: 0 Hz</span>
          </div>
        </div>
      </div>
    </div>

    <!-- Right Column: Decision Fusion & Incidents -->
    <div>
      <!-- Fusion Dial -->
      <div class="card">
        <div class="card-title">Multi-Modal Threat Fusion Engine</div>
        <div class="fusion-dial">
          <div style="font-size:11px;color:#94a3b8;text-transform:uppercase;">Fused Decision Score (S<sub>fused</sub>)</div>
          <div class="fusion-score" id="fusedScore">0.05</div>
          <div id="threatStatusText" style="font-size:13px;font-weight:700;color:var(--accent);">NORMAL MONITORING</div>
        </div>
        <div class="grid-metrics">
          <div class="metric-pill"><div class="metric-label">Visual (YOLO)</div><div class="metric-val" id="mVis">0.05</div></div>
          <div class="metric-pill"><div class="metric-label">Acoustic (YAMNet)</div><div class="metric-val" id="mAud">0.05</div></div>
          <div class="metric-pill"><div class="metric-label">Behavior (LSTM)</div><div class="metric-val" id="mBeh">0.05</div></div>
        </div>
        <div style="font-size:11px;color:#94a3b8;background:#0d131f;padding:8px;border-radius:6px;border:1px solid var(--border);">
          <b>Cross-Modal Synergy:</b> <span id="mSyn" style="color:var(--accent);">+0.00</span> | 
          <b>Behavior:</b> <span id="mDesc" style="color:#e2e8f0;">Normal Movement</span>
        </div>
      </div>

      <!-- Cognitive LLM Decision & Action Engine -->
      <div class="card">
        <div class="card-title">
          <span>🤖 Cognitive LLM Action Engine (ConvLSTM + YAMNet)</span>
          <span id="llmReadyBadge" style="color:var(--accent);font-size:11px;text-transform:none;">Qwen2.5-0.5B</span>
        </div>
        <div style="font-size:11px;color:#94a3b8;background:#0d131f;padding:8px;border-radius:6px;border:1px solid var(--border);margin-bottom:10px;">
          <b>Inputs:</b> ConvLSTM=<span id="llmInConv" style="color:#e2e8f0;">NORMAL_WALKING</span> | YAMNet=<span id="llmInAud" style="color:#e2e8f0;">Silence</span>
        </div>
        <div id="llmActionBox" style="background:#0f2922;border:1px solid var(--accent);color:var(--accent);padding:10px;border-radius:8px;text-align:center;font-weight:800;font-size:13px;letter-spacing:0.4px;margin-bottom:10px;">
          MONITOR_ONLY
        </div>
        <div style="font-size:12px;color:#cbd5e1;background:#0d131f;padding:10px;border-radius:6px;border:1px solid var(--border);margin-bottom:10px;">
          <div style="display:flex;justify-content:space-between;font-size:11px;color:#94a3b8;margin-bottom:4px;">
            <span>Incident: <b id="llmIncidentVal" style="color:#38bdf8;">PERIMETER_SECURE_BASELINE</b></span>
            <span id="llmLatVal">0 ms</span>
          </div>
          <div id="llmReasonVal" style="font-size:12px;line-height:1.4;color:#e2e8f0;">Waiting for LLM cycle...</div>
          <div style="font-size:11px;color:#94a3b8;margin-top:6px;"><b>Dispatch Brief:</b> <span id="llmBriefVal">Passive surveillance active.</span></div>
        </div>
        <button class="btn btn-primary" style="width:100%;" onclick="forceReason()">⚡ Evaluate ConvLSTM + YAMNet with LLM Now</button>
      </div>

      <!-- IoT Smart Buzzer, Auto-Gate & Status LEDs -->
      <div class="card">
        <div class="card-title">
          <span>🚨 IoT Smart Buzzer, Gate & LEDs (Arduino + Browser)</span>
          <span id="iotConnBadge" style="color:var(--warning);font-size:11px;text-transform:none;">Checking COM...</span>
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;background:#0d131f;border:1px solid var(--border);border-radius:8px;padding:10px;margin-bottom:8px;">
          <div>
            <div style="font-size:11px;color:#94a3b8;">Siren & LED State</div>
            <div id="iotSirenState" style="font-size:15px;font-weight:800;color:var(--accent);">IDLE / ARMED</div>
            <div id="iotReasonText" style="font-size:11px;color:#94a3b8;margin-top:2px;">Triggers on THEFT / CRITICAL / LOCKDOWN</div>
          </div>
          <span id="iotModeTag" class="badge badge-safe">ACTIVE 5V</span>
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;background:#0d131f;border:1px solid var(--border);border-radius:8px;padding:10px;margin-bottom:10px;">
          <div>
            <div style="font-size:11px;color:#94a3b8;">Automatic Gate (Servo D9) & LEDs (D10/D11)</div>
            <div id="iotGateState" style="font-size:14px;font-weight:800;color:var(--accent);">🚧 GATE OPEN (0°)</div>
          </div>
          <span id="iotLedBadge" class="badge badge-safe">🟢 GREEN ON</span>
        </div>
        <div class="controls-bar" style="margin-top:0;">
          <button class="btn btn-primary" onclick="iotAction('/api/iot/buzzer/test')">🔔 Test Buzzer</button>
          <button class="btn" style="background:#7f1d1d;border-color:#ef4444;" onclick="iotAction('/api/iot/buzzer/silence')">🔇 Silence</button>
          <button class="btn" style="background:#7f1d1d;border-color:#f59e0b;" onclick="iotAction('/api/iot/gate/close')">🔒 Close Gate</button>
          <button class="btn btn-primary" onclick="iotAction('/api/iot/gate/open')">🔓 Open Gate</button>
          <button class="btn" id="iotGateAutoBtn" onclick="toggleGateAuto()">⚡ Auto-Gate: ON</button>
          <button class="btn" id="iotArmBtn" onclick="toggleIotArm()">🛡️ Mute All</button>
          <button class="btn" id="iotModeBtn" onclick="toggleIotMode()">⚙️ Mode: Active</button>
          <button class="btn" id="iotBrowserBtn" onclick="toggleIotBrowser()">🔊 Browser: ON</button>
          <button class="btn" id="iotPcBtn" onclick="toggleIotPc()">💻 PC Beep: OFF</button>
          <button class="btn" onclick="iotAction('/api/iot/reconnect')">🔄 Reconnect USB</button>
        </div>
      </div>

      <!-- Real-time Incident Gallery -->
      <div class="card" style="margin-bottom:0;">
        <div class="card-title">Live Security Incident Log (SQLite + Evidence)</div>
        <div id="incidentList" style="max-height:240px;overflow-y:auto;">
          <div style="color:#64748b;font-size:12px;padding:12px;text-align:center;">No incidents recorded yet. System secure.</div>
        </div>
      </div>
    </div>
  </div>

<script>
async function switchVideo(src) {{
  await fetch('/api/switch_video?src=' + encodeURIComponent(src), {{method:'POST'}});
}}
async function switchAudio(src) {{
  await fetch('/api/switch_audio?src=' + encodeURIComponent(src), {{method:'POST'}});
}}
async function uploadVid(input) {{
  if (!input.files || !input.files.length) return;
  const fd = new FormData();
  fd.append('file', input.files[0]);
  await fetch('/api/upload_video', {{method:'POST', body:fd}});
  setTimeout(() => location.reload(), 600);
}}
async function forceReason() {{
  document.getElementById('llmReasonVal').innerText = 'Running Qwen2.5-0.5B cognitive reasoning on live ConvLSTM + YAMNet outputs...';
  await fetch('/api/force_reason', {{method:'POST'}});
}}

let iotLatestState = {{ armed: true, browser_enabled: true, pc_speaker_enabled: false, buzzer_mode: 'active', gate_closed: false, gate_auto_lock: true }};
let webAudioCtx = null;
let webSirenTimer = null;
let webSirenPhase = false;

function ensureAudioCtx() {{
  if (!webAudioCtx) {{
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (Ctx) webAudioCtx = new Ctx();
  }}
  if (webAudioCtx && webAudioCtx.state === 'suspended') {{
    webAudioCtx.resume().catch(() => {{}});
  }}
}}

function playBrowserTone(freq, durSec) {{
  if (!webAudioCtx || webAudioCtx.state !== 'running') return;
  try {{
    const osc = webAudioCtx.createOscillator();
    const gain = webAudioCtx.createGain();
    osc.type = 'square';
    osc.frequency.setValueAtTime(freq, webAudioCtx.currentTime);
    gain.gain.setValueAtTime(0.08, webAudioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, webAudioCtx.currentTime + durSec);
    osc.connect(gain);
    gain.connect(webAudioCtx.destination);
    osc.start();
    osc.stop(webAudioCtx.currentTime + durSec);
  }} catch(e) {{}}
}}

function syncBrowserSiren(shouldRing) {{
  if (shouldRing) {{
    if (!webSirenTimer) {{
      ensureAudioCtx();
      webSirenTimer = setInterval(() => {{
        webSirenPhase = !webSirenPhase;
        playBrowserTone(webSirenPhase ? 1950 : 1350, 0.22);
      }}, 260);
      playBrowserTone(1950, 0.22);
    }}
  }} else if (webSirenTimer) {{
    clearInterval(webSirenTimer);
    webSirenTimer = null;
  }}
}}

async function iotAction(url) {{
  ensureAudioCtx();
  await fetch(url, {{method:'POST'}});
}}
async function toggleIotArm() {{
  ensureAudioCtx();
  await fetch('/api/iot/buzzer/arm?enabled=' + (!iotLatestState.armed), {{method:'POST'}});
}}
async function toggleIotMode() {{
  const next = iotLatestState.buzzer_mode === 'passive' ? 'active' : 'passive';
  await fetch('/api/iot/buzzer/mode?mode=' + next, {{method:'POST'}});
}}
async function toggleIotBrowser() {{
  ensureAudioCtx();
  await fetch('/api/iot/buzzer/browser?enabled=' + (!iotLatestState.browser_enabled), {{method:'POST'}});
}}
async function toggleIotPc() {{
  await fetch('/api/iot/buzzer/pc_speaker?enabled=' + (!iotLatestState.pc_speaker_enabled), {{method:'POST'}});
}}
async function toggleGateAuto() {{
  await fetch('/api/iot/gate/auto?enabled=' + (!iotLatestState.gate_auto_lock), {{method:'POST'}});
}}

setInterval(async () => {{
  try {{
    // 1. Fetch live telemetry
    const r = await fetch('/api/telemetry');
    const d = await r.json();
    if (!d.source) return;

    document.getElementById('srcLabel').innerText = d.source;
    document.getElementById('dbVal').innerText = d.audio_db + ' dB';
    document.getElementById('topSound').innerText = d.top_sound + ' (' + d.audio_category + ')';
    document.getElementById('audioSrcBadge').innerText = d.audio_source || 'Mic';
    document.getElementById('pitchHzText').innerText = 'Pitch: ' + Math.round(d.dominant_hz || 0) + ' Hz';
    const vsEl = document.getElementById('voiceStatusText');
    vsEl.innerText = d.voice_status || 'Silent / Ambient';
    if (d.mic_muted) {{
      vsEl.style.color = '#ef4444';
    }} else if (d.voice_detected) {{
      vsEl.style.color = '#00e5a3';
    }} else {{
      vsEl.style.color = '#cbd5e1';
    }}

    // Mic meter
    const pct = Math.max(0, Math.min(100, ((d.audio_db + 80) / 80) * 100));
    document.getElementById('meterFill').style.width = pct + '%';

    // ConvLSTM Anomaly Meter & Telemetry
    const anomVal = typeof d.convlstm_anomaly === 'number' ? d.convlstm_anomaly : 0.05;
    document.getElementById('clstmScoreVal').innerText = anomVal.toFixed(2);
    document.getElementById('clstmBehaviorBadge').innerText = d.convlstm_behavior || 'NORMAL_WALKING';
    document.getElementById('clstmSummaryText').innerText = d.convlstm_summary || 'Normal Dynamics';
    document.getElementById('clstmStatsText').innerText = (d.convlstm_ms || 0).toFixed(1) + ' ms | Energy: ' + (d.convlstm_energy || 0).toFixed(2);
    document.getElementById('clstmInputBadge').innerText = 'Mode: ' + (d.convlstm_input === 'camera' ? 'Camera Direct (64×64)' : 'YOLO Track Detections');

    const clstmPct = Math.max(0, Math.min(100, anomVal * 100));
    document.getElementById('clstmMeterFill').style.width = clstmPct + '%';

    const clBadge = document.getElementById('clstmBehaviorBadge');
    if (anomVal >= 0.80 || ['THEFT_SNATCHING_ROBBERY', 'PHYSICAL_STRUGGLE_FIGHT', 'SUDDEN_FALL_COLLAPSE'].includes(d.convlstm_behavior)) {{
      clBadge.style.color = '#ef4444';
    }} else if (anomVal >= 0.50 || ['LOITERING_LINGERING', 'RESTRICTED_INTRUSION', 'ERRATIC_PACING', 'ANOMALOUS_MOTION'].includes(d.convlstm_behavior)) {{
      clBadge.style.color = '#f59e0b';
    }} else {{
      clBadge.style.color = '#00e5a3';
    }}

    // Fusion metrics
    document.getElementById('fusedScore').innerText = d.fused_score.toFixed(2);
    document.getElementById('mVis').innerText = d.visual_score.toFixed(2);
    document.getElementById('mAud').innerText = d.audio_score.toFixed(2);
    document.getElementById('mBeh').innerText = d.behavior_score.toFixed(2);
    document.getElementById('mSyn').innerText = '+' + d.synergy_boost.toFixed(2);
    document.getElementById('mDesc').innerText = d.behavior_desc;

    // Cognitive LLM Decision & Action updates
    const llmIn = d.llm_inputs_used || {{}};
    document.getElementById('llmReadyBadge').innerText = d.llm_ready ? 'Qwen2.5-0.5B READY' : 'Fallback Mode';
    document.getElementById('llmInConv').innerText = (llmIn.convlstm_behavior || d.convlstm_behavior || 'NORMAL_WALKING') + ' (' + ((llmIn.spatiotemporal_anomaly ?? d.convlstm_anomaly) || 0).toFixed(2) + ')';
    document.getElementById('llmInAud').innerText = (llmIn.audio_event || d.top_sound || 'Silence') + ' (' + ((llmIn.audio_db ?? d.audio_db) || -65) + ' dB)';
    document.getElementById('llmIncidentVal').innerText = d.llm_incident_type || 'PERIMETER_SECURE_BASELINE';
    document.getElementById('llmLatVal').innerText = Math.round(d.llm_latency_ms || 0) + ' ms';
    document.getElementById('llmReasonVal').innerText = d.llm_human_reasoning || 'Monitoring sector.';
    document.getElementById('llmBriefVal').innerText = d.llm_dispatch_brief || 'Passive surveillance.';

    const act = d.llm_decided_action || 'MONITOR_ONLY';
    const actBox = document.getElementById('llmActionBox');
    actBox.innerText = act;
    if (act.includes('LOCK') || act.includes('DISPATCH') || act.includes('INTERCEPT') || act.includes('SIREN')) {{
      actBox.style.background = '#3b1111';
      actBox.style.borderColor = '#ef4444';
      actBox.style.color = '#ef4444';
    }} else if (act.includes('INTERCOM') || act.includes('WARNING') || act.includes('MONITOR_TRACK')) {{
      actBox.style.background = '#3d2406';
      actBox.style.borderColor = '#f59e0b';
      actBox.style.color = '#f59e0b';
    }} else {{
      actBox.style.background = '#0f2922';
      actBox.style.borderColor = 'var(--accent)';
      actBox.style.color = 'var(--accent)';
    }}

    const tb = document.getElementById('threatBadge');
    const fScore = document.getElementById('fusedScore');
    const tText = document.getElementById('threatStatusText');

    if (d.fused_threat === 'CRITICAL') {{
      tb.className = 'badge badge-crit';
      tb.innerText = '🚨 CRITICAL SECURITY BREACH';
      fScore.style.color = '#ef4444';
      tText.style.color = '#ef4444';
      tText.innerText = '🚨 CRITICAL BREACH - DISPATCH';
    }} else if (d.fused_threat === 'WARNING') {{
      tb.className = 'badge badge-warn';
      tb.innerText = '⚠️ ELEVATED SUSPICION';
      fScore.style.color = '#f59e0b';
      tText.style.color = '#f59e0b';
      tText.innerText = '⚠️ ELEVATED SUSPICION';
    }} else {{
      tb.className = 'badge badge-safe';
      tb.innerText = 'NORMAL MONITORING';
      fScore.style.color = '#00e5a3';
      tText.style.color = '#00e5a3';
      tText.innerText = 'NORMAL MONITORING';
    }}

    if (d.iot) {{
      iotLatestState = d.iot;
      const cBadge = document.getElementById('iotConnBadge');
      const sState = document.getElementById('iotSirenState');
      const rText = document.getElementById('iotReasonText');
      const mTag = document.getElementById('iotModeTag');

      if (d.iot.arduino_ready) {{
        cBadge.style.color = '#00e5a3';
        cBadge.innerText = 'Arduino Ready (' + (d.iot.port || 'USB') + ')';
      }} else if (d.iot.arduino_connected) {{
        cBadge.style.color = '#f59e0b';
        cBadge.innerText = (d.iot.port || 'USB') + ' Open (Upload .ino)';
      }} else {{
        cBadge.style.color = '#94a3b8';
        cBadge.innerText = 'USB Disconnected (Browser Fallback)';
      }}

      if (d.iot.buzzer_active) {{
        sState.style.color = '#ef4444';
        sState.innerText = '🚨 SIREN RINGING';
        mTag.className = 'badge badge-crit';
      }} else if (!d.iot.armed) {{
        sState.style.color = '#94a3b8';
        sState.innerText = '🔇 MUTED';
        mTag.className = 'badge badge-warn';
      }} else {{
        sState.style.color = '#00e5a3';
        sState.innerText = 'IDLE / ARMED';
        mTag.className = 'badge badge-safe';
      }}
      mTag.innerText = (d.iot.buzzer_mode === 'passive' ? 'PASSIVE TONE' : 'ACTIVE 5V');
      rText.innerText = d.iot.last_error || ('Status: ' + (d.iot.trigger_reason || 'IDLE'));

      document.getElementById('iotArmBtn').innerText = d.iot.armed ? '🛡️ Mute All' : '🛡️ Arm All';
      document.getElementById('iotModeBtn').innerText = '⚙️ Mode: ' + (d.iot.buzzer_mode === 'passive' ? 'Passive' : 'Active');
      document.getElementById('iotBrowserBtn').innerText = '🔊 Browser: ' + (d.iot.browser_enabled ? 'ON' : 'OFF');
      document.getElementById('iotPcBtn').innerText = '💻 PC Beep: ' + (d.iot.pc_speaker_enabled ? 'ON' : 'OFF');

      const gState = document.getElementById('iotGateState');
      const lBadge = document.getElementById('iotLedBadge');
      if (d.iot.gate_closed) {{
        gState.style.color = '#ef4444';
        gState.innerText = '🔒 GATE LOCKED CLOSED (90°)';
      }} else {{
        gState.style.color = '#00e5a3';
        gState.innerText = '🚧 GATE OPEN (0°)';
      }}
      if (d.iot.led_state === 'RED_FLASH') {{
        lBadge.className = 'badge badge-crit';
        lBadge.innerText = '🔴 RED FLASH';
      }} else if (d.iot.led_state === 'RED_SOLID') {{
        lBadge.className = 'badge badge-warn';
        lBadge.innerText = '🔴 RED LOCKED';
      }} else {{
        lBadge.className = 'badge badge-safe';
        lBadge.innerText = '🟢 GREEN ON';
      }}
      document.getElementById('iotGateAutoBtn').innerText = '⚡ Auto-Gate: ' + (d.iot.gate_auto_lock ? 'ON' : 'OFF');

      syncBrowserSiren(Boolean(d.iot.buzzer_active && d.iot.armed && d.iot.browser_enabled));
    }}
  }} catch(e) {{}}
}}, 250);

// Poll incidents every 2 seconds
setInterval(async () => {{
  try {{
    const res = await fetch('/api/incidents');
    const list = await res.json();
    const box = document.getElementById('incidentList');
    if (!list || list.length === 0) {{
      box.innerHTML = '<div style="color:#64748b;font-size:12px;padding:12px;text-align:center;">No incidents recorded yet. System secure.</div>';
      return;
    }}
    box.innerHTML = list.map(inc => `
      <div class="incident-row">
        ${{inc.snapshot_path ? `<a href="${{inc.snapshot_path}}" target="_blank"><img class="incident-snap" src="${{inc.snapshot_path}}" alt="Snapshot"></a>` : ''}}
        <div style="flex:1;">
          <div style="display:flex;justify-content:space-between;font-weight:700;">
            <span style="color:${{inc.threat_level==='CRITICAL'?'#ef4444':'#f59e0b'}};">${{inc.threat_level}} (${{inc.fused_score.toFixed(2)}})</span>
            <span style="color:#64748b;font-size:11px;">${{inc.timestamp.split(' ')[1]}}</span>
          </div>
          <div style="font-size:11px;color:#cbd5e1;margin-top:2px;">${{inc.llm_summary || inc.llm_reasoning || inc.behavior_type || 'Security Event'}}</div>
        </div>
      </div>
    `).join('');
  }} catch(e) {{}}
}}, 2000);
</script>
</body>
</html>"""


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
