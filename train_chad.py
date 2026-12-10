#!/usr/bin/env python
"""
Train & Evaluate ConvLSTMPredictor on CHAD (Charlotte Anomaly Dataset)
======================================================================
Trains freshly from scratch (no synthetic or prior-dataset weights) using CHAD_Meta
official Split 1 (normal-only Train, held-out Test):
  1. Parses annotations/*.pkl (tracked Person_ID + XYWH bboxes @ 30 FPS) and
     anomaly_labels/*.npy (frame-level 0/1 labels) per video independently.
  2. Samples at STEP_HZ = 10.0 Hz into TensorBuilder (3 x 64 x 64: presence, velocity, posture)
     without concatenating unrelated videos.
  3. Splits train_split_1.txt (278 normal videos) by whole video stratified by camera (~80/20).
  4. Trains ConvLSTMPredictor (161,779 params, AdamW weight_decay=1e-4, batch=16, seq_len=24,
     detections mode) for up to 600 steps with validation loss monitoring & early stopping (patience=5).
  5. Calibrates anomaly threshold strictly on validation normal clips (never touching test labels).
  6. Saves best checkpoint to models/convlstm_chad.pt (never overwrites models/convlstm_ae.pt).
  7. Evaluates ROC-AUC, Accuracy, Precision, Recall, F1, Confusion Matrix, and score distributions
     on untouched test_split_1.txt (134 videos).
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from modules.convlstm_anomaly import (  # noqa: E402
    CHANNELS,
    GRID,
    SEQ_LEN,
    STEP_HZ,
    ConvLSTMAnomalyDetector,
    ConvLSTMPredictor,
    TensorBuilder,
    load_checkpoint,
    pick_device,
    quantize,
    rolling_sustained,
    save_checkpoint,
    stream_raw_scores,
    weighted_mse,
)
from train_convlstm import auc_score, scores_from_raw  # noqa: E402

CHAD_FPS = 30.0
CAM_DIMS = {
    "1": (1920, 1080),
    "2": (1920, 1080),
    "3": (1920, 1080),
    "4": (1280, 720),
}


def load_split_list(path: Path) -> List[str]:
    if not path.is_file():
        sys.exit(f"ERROR: Missing split file {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_chad_clip_tensor(
    clip_name: str,
    ann_path: Path,
    lbl_path: Path,
    step_hz: float = STEP_HZ,
    src_fps: float = CHAD_FPS,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Converts one CHAD video's annotation pickle + frame-level .npy labels into
    (N, 3, 64, 64) uint8 tensors & aligned (N,) 0/1 labels at 10.0 Hz.
    Velocity is updated on every 30 FPS frame via TensorBuilder and sampled at 10 Hz.
    """
    cam = clip_name.split("_")[0]
    fw, fh = CAM_DIMS.get(cam, (1920, 1080))

    with open(ann_path, "rb") as f:
        ann = pickle.load(f)
    lbl = np.load(lbl_path)
    n_frames = len(lbl)

    builder = TensorBuilder()
    tensors: List[np.ndarray] = []
    labels: List[int] = []
    det_counts: List[int] = []

    next_t = 0.0
    for idx in range(n_frames):
        t = idx / src_fps
        frame_dict = ann.get(idx) or {}
        dets: List[Dict[str, Any]] = []
        for pid, vals in frame_dict.items():
            box = vals[0]
            bx, by, bw, bh = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            x1 = max(0.0, min(float(fw - 1), bx))
            y1 = max(0.0, min(float(fh - 1), by))
            x2 = max(0.0, min(float(fw - 1), bx + bw))
            y2 = max(0.0, min(float(fh - 1), by + bh))
            if (x2 - x1) < 4.0 or (y2 - y1) < 4.0:
                continue
            dets.append({
                "track_id": int(pid),
                "class_name": "Person",
                "confidence": 0.90,
                "bbox": [x1, y1, x2, y2],
            })

        if t + 1e-9 >= next_t:
            tensors.append(quantize(builder.build(dets, fw, fh, next_t)))
            labels.append(int(lbl[idx] > 0))
            det_counts.append(len(dets))
            next_t += 1.0 / step_hz
        else:
            # Advance tracker speeds continuously at 30 FPS even between 10 Hz emissions
            builder.build(dets, fw, fh, t)

    arr = np.stack(tensors) if tensors else np.zeros((0, CHANNELS, GRID, GRID), np.uint8)
    lab_arr = np.array(labels, dtype=np.int8)
    stats = {
        "clip": clip_name,
        "raw_frames": n_frames,
        "steps_10hz": len(arr),
        "anomalous_steps": int(lab_arr.sum()),
        "mean_persons": round(float(np.mean(det_counts)), 2) if det_counts else 0.0,
        "active_steps": int(sum(1 for c in det_counts if c > 0)),
    }
    return arr, lab_arr, stats


def prepare_chad_tensors(data_root: Path, tensor_dir: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, Any]]:
    ann_dir = data_root / "annotations"
    lbl_dir = data_root / "anomaly_labels"
    splits_dir = data_root / "splits"

    train_list = load_split_list(splits_dir / "train_split_1.txt")
    test_list = load_split_list(splits_dir / "test_split_1.txt")

    cache_train = tensor_dir / "train_tensors.npz"
    cache_test = tensor_dir / "test_tensors.npz"
    cache_labels = tensor_dir / "test_labels.npz"
    meta_file = tensor_dir / "chad_meta.json"

    if cache_train.is_file() and cache_test.is_file() and cache_labels.is_file() and meta_file.is_file():
        print(f"[Cache] Loading pre-built CHAD tensors from {tensor_dir} ...", flush=True)
        tr_z = np.load(cache_train)
        te_z = np.load(cache_test)
        lb_z = np.load(cache_labels)
        train_data = {k: tr_z[k] for k in tr_z.files}
        test_data = {k: (te_z[k], lb_z[k]) for k in te_z.files}
        return train_data, test_data, json.loads(meta_file.read_text(encoding="utf-8"))

    tensor_dir.mkdir(parents=True, exist_ok=True)
    train_data: Dict[str, np.ndarray] = {}
    test_tensors: Dict[str, np.ndarray] = {}
    test_labels: Dict[str, np.ndarray] = {}
    train_stats: List[Dict[str, Any]] = []
    test_stats: List[Dict[str, Any]] = []
    skipped_short: List[str] = []

    t0 = time.time()
    print(f"[Preprocess] Converting CHAD train_split_1 ({len(train_list)} clips) -> 10 Hz tensors ...", flush=True)
    for idx, name in enumerate(train_list, 1):
        ann_p = ann_dir / f"{name}.pkl"
        lbl_p = lbl_dir / f"{name}.npy"
        if not ann_p.is_file() or not lbl_p.is_file():
            sys.exit(f"ERROR: Missing annotation/label for {name}")
        arr, lab, st = build_chad_clip_tensor(name, ann_p, lbl_p)
        if int(lab.sum()) > 0:
            sys.exit(f"SAFETY ABORT: Train clip {name} contains {int(lab.sum())} anomalous labels!")
        if len(arr) < SEQ_LEN + 8:
            skipped_short.append(f"Train/{name}({len(arr)})")
            continue
        train_data[name] = arr
        train_stats.append(st)
        if idx % 50 == 0 or idx == len(train_list):
            print(f"  Train processed: {idx}/{len(train_list)} ({time.time() - t0:.1f}s)", flush=True)

    print(f"[Preprocess] Converting CHAD test_split_1 ({len(test_list)} clips) -> 10 Hz tensors ...", flush=True)
    for idx, name in enumerate(test_list, 1):
        ann_p = ann_dir / f"{name}.pkl"
        lbl_p = lbl_dir / f"{name}.npy"
        if not ann_p.is_file() or not lbl_p.is_file():
            sys.exit(f"ERROR: Missing annotation/label for {name}")
        arr, lab, st = build_chad_clip_tensor(name, ann_p, lbl_p)
        if len(arr) < 12:
            skipped_short.append(f"Test/{name}({len(arr)})")
            continue
        test_tensors[name] = arr
        test_labels[name] = lab
        test_stats.append(st)
        if idx % 50 == 0 or idx == len(test_list):
            print(f"  Test processed:  {idx}/{len(test_list)} ({time.time() - t0:.1f}s)", flush=True)

    np.savez_compressed(cache_train, **train_data)
    np.savez_compressed(cache_test, **test_tensors)
    np.savez_compressed(cache_labels, **test_labels)
    prep_meta = {
        "step_hz": STEP_HZ,
        "src_fps": CHAD_FPS,
        "prep_sec": round(time.time() - t0, 1),
        "train_clips_kept": len(train_data),
        "test_clips_kept": len(test_tensors),
        "skipped_short": skipped_short,
        "train_raw_frames": int(sum(s["raw_frames"] for s in train_stats)),
        "train_steps_10hz": int(sum(s["steps_10hz"] for s in train_stats)),
        "train_active_steps": int(sum(s["active_steps"] for s in train_stats)),
        "test_raw_frames": int(sum(s["raw_frames"] for s in test_stats)),
        "test_steps_10hz": int(sum(s["steps_10hz"] for s in test_stats)),
        "test_anomalous_steps": int(sum(s["anomalous_steps"] for s in test_stats)),
    }
    meta_file.write_text(json.dumps(prep_meta, indent=2), encoding="utf-8")
    test_data = {k: (test_tensors[k], test_labels[k]) for k in test_tensors}
    return train_data, test_data, prep_meta


def split_by_video_stratified(train_names: List[str], val_every: int = 5) -> Tuple[List[str], List[str]]:
    """Splits normal training clips by whole video, stratified across Cameras 1-4."""
    by_cam: Dict[str, List[str]] = {"1": [], "2": [], "3": [], "4": []}
    for n in sorted(train_names):
        cam = n.split("_")[0]
        by_cam.setdefault(cam, []).append(n)

    tr_out, va_out = [], []
    for cam, names in sorted(by_cam.items()):
        for i, n in enumerate(names):
            if (i + 1) % val_every == 0:
                va_out.append(n)
            else:
                tr_out.append(n)
    return tr_out, va_out


def build_eval_windows(streams: List[np.ndarray], seq_len: int = SEQ_LEN, stride: int = 24, max_windows: int = 256) -> torch.Tensor:
    wins = []
    for s in streams:
        if len(s) < seq_len:
            continue
        for start in range(0, len(s) - seq_len + 1, stride):
            wins.append(s[start:start + seq_len])
    if not wins:
        return torch.zeros((0, seq_len, CHANNELS, GRID, GRID), dtype=torch.float32)
    if len(wins) > max_windows:
        idx = np.linspace(0, len(wins) - 1, max_windows, dtype=int)
        wins = [wins[i] for i in idx]
    return torch.from_numpy(np.stack(wins)).float() / 255.0


@torch.inference_mode()
def evaluate_loss(model: ConvLSTMPredictor, val_windows: torch.Tensor, device: torch.device, batch: int = 16) -> float:
    model.eval()
    losses = []
    for i in range(0, len(val_windows), batch):
        seq = val_windows[i:i + batch].to(device)
        loss = weighted_mse(model(seq), seq[:, 1:], seq[:, :-1])
        losses.append(float(loss.item()) * len(seq))
    return sum(losses) / max(1, len(val_windows))


def sample_batch(streams: List[np.ndarray], batch: int, seq_len: int, rng: np.random.Generator, device: torch.device) -> torch.Tensor:
    out = np.empty((batch, seq_len, CHANNELS, GRID, GRID), np.uint8)
    lens = np.array([max(1, len(s) - seq_len + 1) for s in streams], float)
    pick = rng.choice(len(streams), size=batch, p=lens / lens.sum())
    for b, si in enumerate(pick):
        max_start = max(1, len(streams[si]) - seq_len + 1)
        st = int(rng.integers(0, max_start))
        out[b] = streams[si][st:st + seq_len]
    return torch.from_numpy(out).to(device).float() / 255.0


def train_with_early_stopping(
    train_streams: List[np.ndarray],
    val_streams: List[np.ndarray],
    device: torch.device,
    max_steps: int = 600,
    batch: int = 16,
    seq_len: int = SEQ_LEN,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    eval_every: int = 25,
    patience: int = 5,
    seed: int = 42,
) -> Tuple[ConvLSTMPredictor, Dict[str, Any]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = ConvLSTMPredictor().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max_steps, pct_start=0.1)

    val_windows = build_eval_windows(val_streams, seq_len=seq_len, stride=24, max_windows=256)
    if len(val_windows) == 0:
        sys.exit("ERROR: No valid validation windows available.")

    best_val_loss = float("inf")
    best_step = 0
    best_state = None
    no_improve = 0
    early_stopped = False
    loss_history: List[Dict[str, Any]] = []

    print(
        f"\n[Train] Params={sum(p.numel() for p in model.parameters()):,} | "
        f"max_steps={max_steps} | batch={batch} | seq_len={seq_len} | "
        f"val_windows={len(val_windows)} | patience={patience} | device={device}",
        flush=True,
    )

    t0 = time.time()
    recent_train_losses: List[float] = []
    for step in range(1, max_steps + 1):
        model.train()
        seq = sample_batch(train_streams, batch, seq_len, rng, device)
        loss = weighted_mse(model(seq), seq[:, 1:], seq[:, :-1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        recent_train_losses.append(float(loss.item()))

        if step % eval_every == 0 or step == max_steps:
            train_loss = float(np.mean(recent_train_losses))
            recent_train_losses.clear()
            val_loss = evaluate_loss(model, val_windows, device, batch=batch)
            loss_history.append({
                "step": step,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "elapsed_sec": round(time.time() - t0, 1),
            })
            improved = val_loss < best_val_loss - 1e-6
            marker = " *" if improved else ""
            print(
                f"  step {step:4d}/{max_steps} | train_loss={train_loss:.5f} | "
                f"val_loss={val_loss:.5f} | {time.time() - t0:5.1f}s{marker}",
                flush=True,
            )

            if improved:
                best_val_loss = val_loss
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    early_stopped = True
                    print(
                        f"[Train] Early stopping at step {step}: validation loss did not improve for "
                        f"{patience} consecutive checks (best step={best_step}, best val_loss={best_val_loss:.5f}).",
                        flush=True,
                    )
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    post_best_vals = [h["val_loss"] for h in loss_history if h["step"] > best_step]
    val_rose_after_best = bool(post_best_vals and max(post_best_vals) > best_val_loss)

    summary = {
        "best_step": best_step,
        "best_val_loss": round(best_val_loss, 6),
        "final_step": loss_history[-1]["step"],
        "final_train_loss": loss_history[-1]["train_loss"],
        "final_val_loss": loss_history[-1]["val_loss"],
        "early_stopped": early_stopped,
        "val_rose_after_best": val_rose_after_best,
        "loss_history": loss_history,
        "train_config": {
            "max_steps": max_steps,
            "batch": batch,
            "seq_len": seq_len,
            "lr": lr,
            "weight_decay": weight_decay,
            "eval_every": eval_every,
            "patience": patience,
            "optimizer": "AdamW",
            "scheduler": "OneCycleLR",
            "mode": "detections",
        },
    }
    return model, summary


def calibrate_on_validation(model: ConvLSTMPredictor, device: torch.device, val_streams: List[np.ndarray], target_fpr: float = 0.01) -> Dict[str, float]:
    raws = []
    for s in val_streams:
        r, act = stream_raw_scores(model, device, s)
        r = rolling_sustained(r)
        valid = r[act & np.isfinite(r)]
        if len(valid):
            raws.append(valid)
    all_r = np.concatenate(raws) if raws else np.array([])
    if len(all_r) < 100:
        sys.exit(f"ERROR: Only {len(all_r)} active validation steps — too small for reliable calibration.")
    return {
        "median": float(np.median(all_r)),
        "p99": float(np.quantile(all_r, 1.0 - target_fpr)),
        "p95": float(np.quantile(all_r, 0.95)),
        "mean": float(all_r.mean()),
        "std": float(all_r.std()),
        "n": float(len(all_r)),
    }


def dist_stats(arr: np.ndarray) -> Dict[str, float]:
    if len(arr) == 0:
        return {}
    return {
        "count": int(len(arr)),
        "min": round(float(np.min(arr)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "p95": round(float(np.quantile(arr, 0.95)), 4),
        "p99": round(float(np.quantile(arr, 0.99)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def evaluate_on_test(
    model: ConvLSTMPredictor,
    cal: Dict[str, float],
    device: torch.device,
    test_data: Dict[str, Tuple[np.ndarray, np.ndarray]],
    threshold: float = 0.50,
) -> Dict[str, Any]:
    all_scores: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    by_cam: Dict[str, Tuple[List[np.ndarray], List[np.ndarray]]] = {
        c: ([], []) for c in ("1", "2", "3", "4")
    }

    for clip_name, (frames, lab) in test_data.items():
        raw, act = stream_raw_scores(model, device, frames)
        scores = scores_from_raw(raw, act, cal)
        keep = np.isfinite(raw)
        s_k = scores[keep]
        l_k = lab[keep]
        all_scores.append(s_k)
        all_labels.append(l_k)
        cam = clip_name.split("_")[0]
        if cam in by_cam:
            by_cam[cam][0].append(s_k)
            by_cam[cam][1].append(l_k)

    s = np.concatenate(all_scores)
    y = np.concatenate(all_labels)
    pred = (s >= threshold).astype(np.int8)

    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall) / max(1e-12, precision + recall)
    acc = (tp + tn) / max(1, len(y))
    roc_auc = auc_score(s, y)

    cam_auc = {}
    for cam, (cs, cl) in by_cam.items():
        if cs:
            sc_a, lb_a = np.concatenate(cs), np.concatenate(cl)
            cam_auc[f"cam_{cam}"] = {
                "steps": int(len(lb_a)),
                "anomalous_steps": int(lb_a.sum()),
                "roc_auc": round(float(auc_score(sc_a, lb_a)), 4),
            }

    return {
        "threshold_norm": threshold,
        "threshold_raw_equivalent": round(float(cal["p99"]), 5),
        "roc_auc": round(float(roc_auc), 4),
        "accuracy": round(float(acc), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "normal_score_dist": dist_stats(s[y == 0]),
        "abnormal_score_dist": dist_stats(s[y == 1]),
        "total_evaluated_steps_10hz": int(len(y)),
        "per_camera": cam_auc,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Train & evaluate ConvLSTM on CHAD (Split 1)")
    p.add_argument("--data-root", default=str(BASE_DIR / "data"))
    p.add_argument("--out", default=str(BASE_DIR / "models" / "convlstm_chad.pt"))
    p.add_argument("--max-steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--target-fpr", type=float, default=0.20, help="Validation normal FPR target used for norm=0.50 calibration (default: 0.20)")
    p.add_argument("--recalibrate-only", action="store_true", help="Load existing checkpoint weights and only recalibrate threshold on validation clips + evaluate on test")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    if not (0.0 < args.target_fpr < 0.5):
        sys.exit(f"ERROR: --target-fpr must be in (0, 0.5), got {args.target_fpr}")

    out_path = Path(args.out)
    if out_path.resolve() == (BASE_DIR / "models" / "convlstm_ae.pt").resolve():
        sys.exit("SAFETY ABORT: Refusing to overwrite models/convlstm_ae.pt.")

    data_root = Path(args.data_root)
    tensor_dir = data_root / "chad_tensors_10hz"
    train_data, test_data, prep_meta = prepare_chad_tensors(data_root, tensor_dir)

    train_names, val_names = split_by_video_stratified(list(train_data.keys()), val_every=5)
    train_streams = [train_data[n] for n in train_names]
    val_streams = [train_data[n] for n in val_names]

    n_train_steps = sum(len(s) for s in train_streams)
    n_val_steps = sum(len(s) for s in val_streams)
    n_test_steps = sum(len(s[0]) for s in test_data.values())
    print(
        f"\n[Split] Train: {len(train_streams)} videos ({n_train_steps} @10Hz steps) | "
        f"Val: {len(val_streams)} videos ({n_val_steps} @10Hz steps) | "
        f"Test: {len(test_data)} videos ({n_test_steps} @10Hz steps)",
        flush=True,
    )

    device = pick_device(args.device)
    if args.recalibrate_only:
        if not out_path.is_file():
            sys.exit(f"ERROR: --recalibrate-only requires existing checkpoint at {out_path}")
        model, _, old_meta = load_checkpoint(out_path, device)
        train_summary = old_meta.get("train_summary", {})
        print(f"\n[Recalibrate] Loaded existing weights from {out_path} (best_step={train_summary.get('best_step')})", flush=True)
    else:
        model, train_summary = train_with_early_stopping(
            train_streams,
            val_streams,
            device=device,
            max_steps=args.max_steps,
            batch=args.batch,
            seq_len=SEQ_LEN,
            eval_every=args.eval_every,
            patience=args.patience,
        )

    cal = calibrate_on_validation(model, device, val_streams, target_fpr=args.target_fpr)
    print(
        f"\n[Calibration] Validation-only (n={int(cal['n'])} active steps, target_fpr={args.target_fpr:.2f}): "
        f"median={cal['median']:.4f}, p95={cal['p95']:.4f}, thr(norm=0.50)={cal['p99']:.4f}",
        flush=True,
    )

    eval_res = evaluate_on_test(model, cal, device, test_data, threshold=0.50)

    meta = {
        "source": "CHAD_Split1",
        "input_mode": "detections",
        "calibration_target_fpr": float(args.target_fpr),
        "train_videos": len(train_names),
        "val_videos": len(val_names),
        "test_videos": len(test_data),
        "n_train_steps_10hz": n_train_steps,
        "n_val_steps_10hz": n_val_steps,
        "n_test_steps_10hz": n_test_steps,
        "prep_meta": prep_meta,
        "train_summary": train_summary,
        "eval_test": eval_res,
    }
    save_checkpoint(out_path, model, cal, meta)
    print(f"\n[Saved] Checkpoint written to {out_path}", flush=True)

    det = ConvLSTMAnomalyDetector(checkpoint=out_path)
    assert det.trained and det.mode == "detections", "Checkpoint failed ConvLSTMAnomalyDetector verification!"
    print("[Verify] ConvLSTMAnomalyDetector loaded checkpoint cleanly (mode=detections).", flush=True)

    print("\n" + "=" * 72)
    print("FINAL CHAD TRAINING & EVALUATION REPORT")
    print("=" * 72)
    print(f"Train videos / 10Hz steps : {len(train_streams)} / {n_train_steps}")
    print(f"Val videos / 10Hz steps   : {len(val_streams)} / {n_val_steps}")
    print(f"Test videos / 10Hz steps  : {len(test_data)} / {n_test_steps} (evaluated after warmup: {eval_res['total_evaluated_steps_10hz']})")
    print(f"Best step / val_loss      : step {train_summary['best_step']} (val_loss={train_summary['best_val_loss']:.5f})")
    print(f"Final train / val         : {train_summary['final_train_loss']:.5f} / {train_summary['final_val_loss']:.5f}")
    print(f"Early stopped             : {train_summary['early_stopped']} | Val rose after best: {train_summary['val_rose_after_best']}")
    print(f"Val threshold (p99)       : raw={eval_res['threshold_raw_equivalent']} -> norm={eval_res['threshold_norm']}")
    print(f"ROC-AUC                   : {eval_res['roc_auc']:.4f}")
    print(f"Accuracy                  : {eval_res['accuracy']:.4f}")
    print(f"Precision                 : {eval_res['precision']:.4f}")
    print(f"Recall                    : {eval_res['recall']:.4f}")
    print(f"F1-Score                  : {eval_res['f1_score']:.4f}")
    print(f"Confusion Matrix          : {eval_res['confusion_matrix']}")
    print(f"Normal score dist         : {eval_res['normal_score_dist']}")
    print(f"Abnormal score dist       : {eval_res['abnormal_score_dist']}")
    print(f"Per-camera AUC            : {eval_res['per_camera']}")
    print("=" * 72)


if __name__ == "__main__":
    main()
