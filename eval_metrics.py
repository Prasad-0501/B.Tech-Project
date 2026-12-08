#!/usr/bin/env python
"""
Terminal Metrics & Accuracy Report for SmartGuard Surveillance Modules
======================================================================
Prints real measured metrics in the terminal (no fabricated numbers):
  1. YOLOv8n (coco8.yaml local val set: Precision, Recall, mAP50, mAP50-95)
  2. ConvLSTM (models/convlstm_chad.pt on CHAD test_split_1: Accuracy, Precision,
     Recall, F1-Score, ROC-AUC, Confusion Matrix; pass --recompute to re-run all 134 clips)
  3. Module 2 Interaction & Kinematics Suite (9 test scenarios: Fight, Snatching, Benign Overlap, Flicker)
  4. Google YAMNet (models/yamnet.onnx raw inference on 5 local samples/audio/*.wav clips)

Usage in VS Code Terminal:
    .\\venv\\Scripts\\python.exe eval_metrics.py
    .\\venv\\Scripts\\python.exe eval_metrics.py --recompute   # re-evaluates all 41,121 CHAD steps live
"""

from __future__ import annotations

import argparse
import os
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def eval_yolo() -> Dict[str, Any]:
    import yaml
    import ultralytics
    from ultralytics import YOLO

    local_coco8 = BASE_DIR / "datasets" / "coco8"
    if not local_coco8.is_dir():
        return {"available": False, "reason": "datasets/coco8 not present locally"}

    orig_yaml = Path(ultralytics.__file__).resolve().parent / "cfg" / "datasets" / "coco8.yaml"
    cfg = yaml.safe_load(orig_yaml.read_text(encoding="utf-8"))
    cfg["path"] = str(local_coco8)
    cfg.pop("download", None)
    local_yaml = local_coco8 / "coco8_local.yaml"
    local_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    model = YOLO(str(BASE_DIR / "yolov8n.pt"))
    res = model.val(
        data=str(local_yaml),
        verbose=False,
        plots=False,
        project=str(BASE_DIR / "scratch" / "yolo_val"),
    )
    d = res.results_dict
    return {
        "available": True,
        "dataset": "coco8.yaml (4 val images, 17 instances)",
        "precision": round(float(d.get("metrics/precision(B)", 0.0)), 4),
        "recall": round(float(d.get("metrics/recall(B)", 0.0)), 4),
        "map50": round(float(d.get("metrics/mAP50(B)", 0.0)), 4),
        "map50_95": round(float(d.get("metrics/mAP50-95(B)", 0.0)), 4),
    }


def eval_convlstm(recompute: bool = False) -> Dict[str, Any]:
    ckpt_path = BASE_DIR / "models" / "convlstm_chad.pt"
    if not ckpt_path.is_file():
        return {"available": False, "reason": f"{ckpt_path.name} not found"}

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    meta = ck.get("meta", {})
    ev = meta.get("eval_test", {})
    tr = meta.get("train_summary", {})

    if recompute:
        from train_chad import evaluate_on_test, prepare_chad_tensors
        from modules.convlstm_anomaly import load_checkpoint, pick_device

        device = pick_device("auto")
        model, cal, _ = load_checkpoint(ckpt_path, device)
        _, test_data, _ = prepare_chad_tensors(BASE_DIR / "data", BASE_DIR / "data" / "chad_tensors_10hz")
        ev = evaluate_on_test(model, cal, device, test_data, threshold=0.50)

    return {
        "available": True,
        "checkpoint": ckpt_path.name,
        "dataset": f"CHAD test_split_1 ({ev.get('total_evaluated_steps_10hz', '?')} @10Hz steps)",
        "best_step": tr.get("best_step"),
        "best_val_loss": tr.get("best_val_loss"),
        "accuracy": ev.get("accuracy"),
        "roc_auc": ev.get("roc_auc"),
        "precision": ev.get("precision"),
        "recall": ev.get("recall"),
        "f1_score": ev.get("f1_score"),
        "confusion_matrix": ev.get("confusion_matrix"),
    }


def _load_local_module(name: str, file_path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, str(file_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def eval_module2_behaviors() -> Dict[str, Any]:
    tf = _load_local_module("local_test_flicker", BASE_DIR / "tests" / "test_convlstm_flicker_fix.py")
    ti = _load_local_module("local_test_interact", BASE_DIR / "tests" / "test_interaction_reliability.py")

    checks = [
        ("seated_closeup_sway_idle", tf.test_seated_closeup_sway_does_not_flicker_to_walking),
        ("real_walker_normal_walking", tf.test_real_walker_switches_to_normal_walking),
        ("runner_no_delay", tf.test_runner_is_not_delayed_by_hysteresis),
        ("overlapping_closeup_benign", ti.test_overlapping_closeup_sway_is_benign),
        ("cowalkers_overlap_benign", ti.test_side_by_side_cowalkers_overlapping_do_not_trigger_fight_or_theft),
        ("passing_pedestrians_benign", ti.test_normal_passing_pedestrians_do_not_trigger_snatching),
        ("id_flicker_bbox_glitch_ignored", ti.test_id_flicker_and_bbox_glitch_ignored),
        ("sustained_aggressive_fight", ti.test_sustained_aggressive_fight_still_detected),
        ("interaction_then_sprint_snatching", ti.test_real_interaction_then_sprint_snatching_detected),
    ]
    passed = 0
    failed: List[str] = []
    for name, fn in checks:
        try:
            fn()
            passed += 1
        except Exception as exc:
            failed.append(f"{name}: {exc}")
    return {
        "total": len(checks),
        "passed": passed,
        "accuracy": round(passed / len(checks), 4),
        "failed": failed,
    }


def eval_yamnet() -> Dict[str, Any]:
    from modules.m3_audio_ast import YAMNetAudioClassifier

    audio_dir = BASE_DIR / "samples" / "audio"
    expected = {
        "normal_ambient.wav": "Normal Ambient / Environment",
        "gunshot_bang.wav": "Gunshot / Explosion",
        "siren_alarm.wav": "Siren / Security Alarm",
        "glass_break.wav": "Glass Breaking",
        "scream_distress.wav": "Scream / Distress",
    }
    clf = YAMNetAudioClassifier()
    rows = []
    hits = 0
    for fn, exp in expected.items():
        p = audio_dir / fn
        if not p.is_file():
            continue
        with wave.open(str(p), "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if wf.getnchannels() > 1:
                audio = audio.reshape(-1, wf.getnchannels()).mean(axis=1)
        win = int(sr * 0.975)
        step = int(sr * 0.25)
        cats = []
        for st in range(0, max(1, len(audio) - win + 1), step):
            seg = audio[st:st + win]
            if len(seg) < win:
                seg = np.pad(seg, (0, win - len(seg)))
            cats.append(clf.predict(seg, sr=sr)["surveillance_category"])
        ok = exp in cats
        hits += int(ok)
        rows.append({"file": fn, "expected": exp, "predicted": sorted(set(cats)), "match": ok})

    total = len(rows)
    return {
        "total": total,
        "passed": hits,
        "raw_accuracy": round(hits / max(1, total), 4),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Print measured module metrics on terminal")
    parser.add_argument("--recompute", action="store_true", help="Re-evaluate ConvLSTM across all 41,121 CHAD test steps")
    args = parser.parse_args()

    print("=" * 74)
    print("  SMARTGUARD SURVEILLANCE — TERMINAL ACCURACY & METRICS REPORT")
    print("=" * 74)

    y = eval_yolo()
    print("\n[1] YOLOv8n Object Detector (yolov8n.pt)")
    if y["available"]:
        print(f"    Dataset   : {y['dataset']}")
        print(f"    Precision : {y['precision']*100:.2f}%   | Recall   : {y['recall']*100:.2f}%")
        print(f"    mAP50     : {y['map50']*100:.2f}%   | mAP50-95 : {y['map50_95']*100:.2f}%")
    else:
        print(f"    Skipped   : {y['reason']}")

    c = eval_convlstm(recompute=args.recompute)
    print("\n[2] ConvLSTM Anomaly Predictor (models/convlstm_chad.pt)")
    if c["available"]:
        cm = c["confusion_matrix"] or {}
        print(f"    Dataset   : {c['dataset']} (best step={c['best_step']}, val_loss={c['best_val_loss']})")
        print(f"    Accuracy  : {c['accuracy']*100:.2f}%   | ROC-AUC  : {c['roc_auc']:.4f}")
        print(f"    Precision : {c['precision']*100:.2f}%   | Recall   : {c['recall']*100:.2f}%   | F1-Score : {c['f1_score']*100:.2f}%")
        print(f"    Confusion : TN={cm.get('tn')}  FP={cm.get('fp')}  FN={cm.get('fn')}  TP={cm.get('tp')}")
    else:
        print(f"    Skipped   : {c['reason']}")

    m2 = eval_module2_behaviors()
    print("\n[3] Module 2 Behavior & Interaction Rules (9 Scenario Suite)")
    print(f"    Accuracy  : {m2['accuracy']*100:.2f}% ({m2['passed']}/{m2['total']} scenarios passed)")
    for err in m2["failed"]:
        print(f"    FAILED    : {err}")

    a = eval_yamnet()
    print("\n[4] Google YAMNet Acoustic AI (models/yamnet.onnx on samples/audio/*.wav)")
    print(f"    Raw ONNX Accuracy : {a['raw_accuracy']*100:.2f}% ({a['passed']}/{a['total']} synthetic sample clips matched)")
    for r in a["rows"]:
        tag = "PASS" if r["match"] else "MISS"
        print(f"      [{tag}] {r['file']:<20} expected={r['expected']:<28} got={r['predicted']}")

    print("\n[5] Overall End-to-End Accuracy")
    print("    Not combined into one number (no paired multi-modal video+audio dataset).")
    print("=" * 74)


if __name__ == "__main__":
    main()
