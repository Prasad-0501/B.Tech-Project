"""
Integration test verifying the Cognitive LLM takes ConvLSTM + Google YAMNet outputs
and produces valid security actions via run_surveillance helpers and LLMCognitiveDispatcher.
Run: python tests/test_llm_surveillance_integration.py
"""

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from modules.m4_rule_fusion import RuleBasedFusionEngine  # noqa: E402
from modules.m5_llm_dispatcher import LLMCognitiveDispatcher  # noqa: E402
import run_surveillance as rs  # noqa: E402


def test_build_telemetry_and_action_execution():
    b_data = {
        "primary_behavior": "THEFT_SNATCHING_ROBBERY",
        "behavior_confidence": 0.94,
        "spatiotemporal_anomaly": 0.91,
        "convlstm_energy": 0.85,
        "behavior_summary": "Rapid snatch and flee detected",
        "theft_events": [{"details": "Subject #2 snatched object"}],
    }
    a_data = {
        "top_yamnet_class": "Screaming, shout",
        "surveillance_category": "Scream / Distress",
        "threat_score": 0.90,
        "db_level": -12.0,
        "dominant_hz": 980.0,
        "voice_detected": False,
        "voice_status": "Acoustic Threat: Screaming, shout",
    }
    dets = [{"track_id": 1, "class_name": "Person", "confidence": 0.9, "bbox": [100, 100, 180, 300], "centroid": [140, 200]}]

    rule_res = RuleBasedFusionEngine().evaluate({"detections": dets}, b_data, a_data)
    telem = rs._build_llm_telemetry(dets, b_data, a_data, rule_res)

    assert telem["convlstm_behavior"] == "THEFT_SNATCHING_ROBBERY"
    assert telem["spatiotemporal_anomaly"] == 0.91
    assert telem["audio_event"] == "Screaming, shout"
    assert telem["audio_category"] == "Scream / Distress"
    assert telem["audio_db"] == -12.0

    disp = LLMCognitiveDispatcher()
    dec, lat_ms = disp.reason(telem, rule_res["fused_score"], rule_res["rule_id"])
    print(f"Theft+Scream -> action={dec['decided_action']} ({lat_ms:.1f}ms) | incident={dec['incident_type']}")
    assert dec["decided_action"] in disp.PERMITTED_ACTIONS or "ALERT" in dec["decided_action"] or "DISPATCH" in dec["decided_action"]

    status = rs._execute_llm_action(dec, rule_res["fused_score"], rule_res["rule_id"], telem)
    assert status != "PASSIVE_MONITORING"

    # Baseline calm state -> PASSIVE_MONITORING
    calm_b = {"primary_behavior": "NORMAL_WALKING", "spatiotemporal_anomaly": 0.05, "convlstm_energy": 0.05, "behavior_summary": "Normal"}
    calm_a = {"top_yamnet_class": "Silence", "surveillance_category": "Normal Ambient", "threat_score": 0.05, "db_level": -65.0, "dominant_hz": 0.0, "voice_detected": False}
    calm_rule = RuleBasedFusionEngine().evaluate({"detections": []}, calm_b, calm_a)
    calm_telem = rs._build_llm_telemetry([], calm_b, calm_a, calm_rule)
    calm_dec, _ = disp.reason(calm_telem, calm_rule["fused_score"], calm_rule["rule_id"])
    print(f"Calm baseline -> action={calm_dec['decided_action']} | incident={calm_dec['incident_type']}")
    assert calm_dec["decided_action"] in disp.PERMITTED_ACTIONS


if __name__ == "__main__":
    test_build_telemetry_and_action_execution()
    print("\nLLM integration tests passed!")
