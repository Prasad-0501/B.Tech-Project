#!/usr/bin/env python
"""
Train, calibrate and evaluate the ConvLSTM anomaly model (modules/convlstm_anomaly.py)
======================================================================================

 A) Quick start (no footage needed - builds a synthetic "normal pedestrians" world,
    trains, calibrates, and prints an AUC benchmark vs. baselines):

        python train_convlstm.py synthetic-demo

 B) Train on YOUR normal footage (recommended for the final report / demo):

        python train_convlstm.py extract --videos data/normal_videos --out data/normal_tensors
        python train_convlstm.py train   --data data/normal_tensors --steps 3000

    Input modes for `extract` (the checkpoint remembers which one it was trained with):
        --mode detections   YOLO+ByteTrack boxes -> tensor   (default; lighting/scene invariant, needs less data)
        --mode camera       raw camera frames -> tensor      (no YOLO needed; needs normal footage of YOUR camera)

    Use 20+ minutes of NORMAL footage from the same camera view you will demo on.
    Public sets that fit this: UCSD Ped2 / CUHK Avenue / ShanghaiTech (train splits are normal only).

 C) Evaluate on labelled test clips:

        python train_convlstm.py extract --videos data/test_videos --out data/test_tensors
        python train_convlstm.py eval --data data/test_tensors --labels data/labels.json

    labels.json = {"clip1": [[12.0, 18.5], [40, 44]], "clip2": []}
    (anomalous intervals in seconds; clips not listed or with [] count as normal)

The model is saved to models/convlstm_ae.pt together with its score calibration.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from modules.convlstm_anomaly import (  # noqa: E402
    DEFAULT_CKPT, GRID, SEQ_LEN, STEP_HZ, CameraTensorBuilder, ConvLSTMPredictor, TensorBuilder, dequantize,
    load_checkpoint, normalize_score, pick_device, quantize, rolling_sustained, save_checkpoint, stream_raw_scores,
    topk_score, weighted_mse,
)

FRAME_W, FRAME_H = 640, 480
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


# ===========================================================================
# 1. Synthetic pedestrian world (smoke test / baseline benchmark)
# ===========================================================================
def body_height(y_foot: float) -> float:
    return 70.0 + 130.0 * float(np.clip((y_foot - 150.0) / 330.0, 0.0, 1.0))   # perspective


class SyntheticWorld:
    """Pedestrians crossing a walkway at 0.4-1.4 body-heights/s, with detector noise and misses.
    Anomalies: 'run' (2.5-4.5 bh/s), 'erratic' (random sharp heading changes), 'fall' (posture flips)."""

    def __init__(self, seed: int, hz: float = STEP_HZ):
        self.rng = np.random.default_rng(seed)
        self.dt = 1.0 / hz
        self.agents: Dict[int, dict] = {}
        self.next_id = 1

    def spawn(self, kind: str = "normal", t: float = 0.0) -> None:
        r = self.rng
        side = 1 if r.random() < 0.5 else -1
        y = float(r.uniform(220, 460))
        ang = float(r.normal(0, 0.12))
        a = dict(id=self.next_id, kind=kind, x=-30.0 if side > 0 else FRAME_W + 30.0, y=y,
                 dx=side * math.cos(ang), dy=math.sin(ang), speed=float(np.clip(r.normal(0.9, 0.2), 0.4, 1.4)),
                 stop_until=0.0, tick=0, born=t, fallen_at=None)
        if kind == "run":
            a["speed"] = float(r.uniform(2.5, 4.5))
        elif kind == "erratic":
            a.update(x=float(r.uniform(150, 490)), y=float(r.uniform(260, 420)), speed=float(r.uniform(1.5, 2.5)),
                     die=t + float(r.uniform(4, 6)))
        elif kind == "fall":
            a["fall_t"] = t + float(r.uniform(1.5, 3.0))
        self.next_id += 1
        self.agents[a["id"]] = a

    def step(self, t: float) -> Tuple[List[dict], int]:
        r = self.rng
        if sum(1 for a in self.agents.values() if a["kind"] == "normal") < 4 and r.random() < 0.05:
            self.spawn("normal", t)

        dets, label = [], 0
        for a in list(self.agents.values()):
            h = body_height(a["y"])
            kind, v, fallen = a["kind"], a["speed"], False

            if kind == "normal":
                if t < a["stop_until"]:
                    v = 0.0
                elif r.random() < 0.004:
                    a["stop_until"] = t + float(r.uniform(2, 6))
            elif kind == "erratic":
                if a["tick"] % 5 == 0:
                    turn = math.radians(float(r.uniform(90, 180)) * (1 if r.random() < 0.5 else -1))
                    c, s = math.cos(turn), math.sin(turn)
                    a["dx"], a["dy"] = a["dx"] * c - a["dy"] * s, a["dx"] * s + a["dy"] * c
                if t > a["die"]:
                    del self.agents[a["id"]]
                    continue
            elif kind == "fall":
                if t >= a["fall_t"]:
                    fallen, v = True, 0.0
                    if a["fallen_at"] is None:
                        a["fallen_at"] = t
                    if t - a["fallen_at"] > 3.0:
                        del self.agents[a["id"]]
                        continue
            a["tick"] += 1

            step_px = v * h * self.dt
            a["x"] += a["dx"] * step_px
            a["y"] += a["dy"] * step_px + float(r.normal(0, 0.3))
            if kind == "erratic":
                if not 40 < a["x"] < FRAME_W - 40:
                    a["dx"] = -a["dx"]
                if not 230 < a["y"] < 450:
                    a["dy"] = -a["dy"]
                a["x"] = float(np.clip(a["x"], 40, FRAME_W - 40))
                a["y"] = float(np.clip(a["y"], 230, 450))
            elif not -80 < a["x"] < FRAME_W + 80:
                del self.agents[a["id"]]
                continue

            hh, ww = (0.35 * h, 1.7 * h) if fallen else (h, h / 2.4)
            box = np.array([a["x"] - ww / 2, a["y"] - hh, a["x"] + ww / 2, a["y"]]) + r.normal(0, 0.02 * h, 4)
            x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
            x2, y2 = min(FRAME_W - 1, int(box[2])), min(FRAME_H - 1, int(box[3]))
            if x2 - x1 < 8 or y2 - y1 < 8 or r.random() < 0.04:      # off-screen or missed detection
                continue
            dets.append({"track_id": a["id"], "class_name": "Person", "confidence": float(r.uniform(0.5, 0.95)),
                         "bbox": [x1, y1, x2, y2]})

            if kind in ("run", "erratic"):
                label = 1
            elif kind == "fall" and fallen:
                since = t - a["fallen_at"]
                label = 1 if since <= 0.4 else (-1 if label == 0 else label)   # onset only; lying phase ignored
        return dets, label


def make_stream(seed: int, n_steps: int, anomaly: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Returns uint8 tensors (N,3,64,64) and per-step labels (1 anomaly, 0 normal, -1 ignore)."""
    world, builder = SyntheticWorld(seed), TensorBuilder()
    inject_at = int(world.rng.integers(120, max(121, n_steps - 120))) if anomaly else -1
    frames = np.zeros((n_steps, 3, GRID, GRID), np.uint8)
    labels = np.zeros(n_steps, np.int8)
    for i in range(n_steps):
        t = i * world.dt
        if i == inject_at:
            world.spawn(anomaly, t)
        dets, lab = world.step(t)
        frames[i] = quantize(builder.build(dets, FRAME_W, FRAME_H, t))
        labels[i] = lab
    return frames, labels


# ===========================================================================
# 2. Real-video extraction (YOLO + ByteTrack -> tensors)
# ===========================================================================
def extract_video(path: Path, detect_fn, step_hz: float = STEP_HZ, size=(FRAME_W, FRAME_H)) -> Tuple[np.ndarray, float]:
    """Tracking runs on every frame (ByteTrack needs it); a tensor is emitted every 1/step_hz seconds."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 5 <= fps <= 120 else 25.0
    builder, out, idx, next_t = TensorBuilder(), [], 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        idx += 1
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)    # same geometry as runtime stream
        dets = detect_fn(frame)
        if t + 1e-9 >= next_t:
            out.append(quantize(builder.build(dets, size[0], size[1], next_t)))
            next_t += 1.0 / step_hz
    cap.release()
    return (np.stack(out) if out else np.zeros((0, 3, GRID, GRID), np.uint8)), fps


def extract_video_camera(path: Path, step_hz: float = STEP_HZ) -> Tuple[np.ndarray, float]:
    """Raw camera frames -> illumination-robust motion tensors at step_hz (no detector involved)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 5 <= fps <= 120 else 25.0
    builder, out, idx, next_t = CameraTensorBuilder(), [], 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        idx += 1
        if t + 1e-9 >= next_t:
            out.append(quantize(builder.build(frame)))
            next_t += 1.0 / step_hz
    cap.release()
    return (np.stack(out) if out else np.zeros((0, 3, GRID, GRID), np.uint8)), fps


def cmd_extract(a) -> None:
    eng = None
    if a.mode == "detections":
        from modules.m1_yolo_tracker import YOLOTrackerEngine   # lazy: only needed here
        kw = dict(model_path=a.model, conf_threshold=0.45, imgsz=a.imgsz)
        try:
            eng = YOLOTrackerEngine(device=a.device, **kw)
        except TypeError:
            eng = YOLOTrackerEngine(**kw)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    vids = sorted(p for p in Path(a.videos).iterdir() if p.suffix.lower() in VIDEO_EXTS)
    if not vids:
        sys.exit(f"No videos found in {a.videos}")
    for v in vids:
        t0 = time.time()
        if eng is not None:
            eng.reset_tracking()
            frames, fps = extract_video(v, lambda f: eng.detect_frame(f, use_tracking=True))
        else:
            frames, fps = extract_video_camera(v)
        np.savez_compressed(out_dir / f"{v.stem}.npz", tensors=frames, step_hz=STEP_HZ, fps=fps, mode=a.mode)
        print(f"  {v.name}: {len(frames)} steps ({len(frames) / STEP_HZ:.0f}s of video) in {time.time() - t0:.0f}s")
    print(f"Saved tensors to {out_dir}")


# ===========================================================================
# 3. Training + calibration
# ===========================================================================
def split_streams(streams: List[np.ndarray], val_frac: float = 0.2, seq_len: int = SEQ_LEN):
    train, val = [], []
    for s in streams:
        cut = int(len(s) * (1 - val_frac))
        if cut > seq_len + 1:
            train.append(s[:cut])
        if len(s) - cut - seq_len > 40:
            val.append(s[cut + seq_len:])
    return train, val


def sample_batch(streams, batch, seq_len, rng, device) -> torch.Tensor:
    out = np.empty((batch, seq_len, 3, GRID, GRID), np.uint8)
    lens = np.array([len(s) - seq_len for s in streams], float)
    pick = rng.choice(len(streams), size=batch, p=lens / lens.sum())
    for b, si in enumerate(pick):
        st = int(rng.integers(0, len(streams[si]) - seq_len))
        out[b] = streams[si][st:st + seq_len]
    return torch.from_numpy(out).to(device).float() / 255.0


def calibrate(model, device, val_streams, target_fpr: float = 0.01) -> Dict[str, float]:
    raws = []
    for s in val_streams:
        r, act = stream_raw_scores(model, device, s)
        r = rolling_sustained(r)
        raws.append(r[act & np.isfinite(r)])
    raws = np.concatenate(raws) if raws else np.array([])
    if len(raws) < 50:
        sys.exit("Not enough validation frames with people in them to calibrate. Use more/longer footage.")
    return {"median": float(np.median(raws)), "p99": float(np.quantile(raws, 1 - target_fpr)),
            "mean": float(raws.mean()), "std": float(raws.std()), "n": float(len(raws))}


def train_model(streams, device, steps=3000, batch=16, seq_len=SEQ_LEN, lr=2e-3, seed=0, log_every=50):
    train, val = split_streams(streams, seq_len=seq_len)
    if not train or not val:
        sys.exit("Need more footage: each stream must be longer than ~60 s of 10 Hz steps.")
    n_train = sum(len(s) for s in train)
    print(f"Training on {n_train} steps ({n_train / STEP_HZ / 60:.1f} min), validating on "
          f"{sum(len(s) for s in val)} steps, device={device}")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ConvLSTMPredictor().to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)

    t0, run = time.time(), 0.0
    model.train()
    for it in range(1, steps + 1):
        seq = sample_batch(train, batch, seq_len, rng, device)
        loss = weighted_mse(model(seq), seq[:, 1:], seq[:, :-1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run = loss.item() if it == 1 else 0.95 * run + 0.05 * loss.item()
        if it % log_every == 0 or it == steps:
            print(f"  step {it:5d}/{steps}  loss {run:.5f}  ({time.time() - t0:.0f}s)", flush=True)
    model.eval()
    return model, val


# ===========================================================================
# 4. Evaluation
# ===========================================================================
def auc_score(scores: np.ndarray, labels: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    uniq, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ema(x: np.ndarray, a: float = 0.5) -> np.ndarray:
    out, m = np.zeros_like(x), 0.0
    for i, v in enumerate(x):
        m = a * m + (1 - a) * v
        out[i] = m
    return out


def persistence_raws(frames_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Baseline with NO learning: predict that the next frame equals the current one."""
    x = torch.from_numpy(frames_u8).float() / 255.0
    err = ((x[1:] - x[:-1]) ** 2).sum(1)
    raw = np.concatenate([[np.nan], topk_score(err).numpy()])
    act = (x[:, 0].amax((1, 2)) > 0.05).numpy()
    raw[:8] = np.nan
    return raw.astype(np.float32), act


def scores_from_raw(raw: np.ndarray, act: np.ndarray, cal: Dict[str, float]) -> np.ndarray:
    sus = rolling_sustained(raw)
    return np.nan_to_num(np.array([normalize_score(r, cal) if np.isfinite(r) else np.nan for r in sus]))


def cal_from(raws_acts) -> Dict[str, float]:
    r = np.concatenate([rolling_sustained(r)[a & np.isfinite(rolling_sustained(r))] for r, a in raws_acts])
    return {"median": float(np.median(r)), "p99": float(np.quantile(r, 0.99))}


KIND_SEED = {"run": 11, "erratic": 23, "fall": 37}   # fixed (str hash() is randomized per process)


def evaluate_synthetic(model, cal, device, val_streams, n_per_type=4, steps=500, seed=9000) -> Dict[str, Dict[str, float]]:
    untrained = ConvLSTMPredictor().to(device).eval()      # same architecture, random weights (what the old module did)
    cal_rand = cal_from([stream_raw_scores(untrained, device, s) for s in val_streams])
    cal_pers = cal_from([persistence_raws(s) for s in val_streams])

    results = {}
    for kind in ("run", "erratic", "fall"):
        acc = {"Trained ConvLSTM": ([], []), "Persistence baseline": ([], []), "Untrained ConvLSTM": ([], [])}
        for k in range(n_per_type):
            frames, labels = make_stream(seed + 100 * k + KIND_SEED[kind], steps, anomaly=kind)
            for name, (raw, act), c in (
                ("Trained ConvLSTM", stream_raw_scores(model, device, frames), cal),
                ("Persistence baseline", persistence_raws(frames), cal_pers),
                ("Untrained ConvLSTM", stream_raw_scores(untrained, device, frames), cal_rand),
            ):
                s = scores_from_raw(raw, act, c)
                keep = np.isfinite(raw) & (labels >= 0)
                acc[name][0].append(s[keep])
                acc[name][1].append(labels[keep])
        results[kind] = {n: auc_score(np.concatenate(s), np.concatenate(l)) for n, (s, l) in acc.items()}
    return results


def print_auc_table(res) -> None:
    names = list(next(iter(res.values())).keys())
    print("\nFrame-level ROC-AUC on held-out synthetic anomalies (higher is better, 0.5 = chance)")
    print(f"{'anomaly':<10}" + "".join(f"{n:>24}" for n in names))
    for kind, row in res.items():
        print(f"{kind:<10}" + "".join(f"{row[n]:>24.3f}" for n in names))


# ===========================================================================
# 5. Commands
# ===========================================================================
def load_npz_dir(path: Path) -> Dict[str, np.ndarray]:
    files = sorted(Path(path).glob("*.npz"))
    if not files:
        sys.exit(f"No .npz tensors in {path} - run the 'extract' command first.")
    return {f.stem: np.load(f)["tensors"] for f in files}


def npz_dir_mode(path: Path) -> str:
    modes = {str(np.load(f)["mode"]) if "mode" in np.load(f).files else "detections" for f in Path(path).glob("*.npz")}
    if len(modes) != 1:
        sys.exit(f"Tensors in {path} mix input modes {modes}; extract them again with one --mode.")
    return modes.pop()


def cmd_synthetic_demo(a) -> None:
    device = pick_device(a.device)
    print(f"Generating {a.streams} synthetic normal streams x {a.stream_len} steps ...")
    streams = [make_stream(1000 + i, a.stream_len)[0] for i in range(a.streams)]
    model, val = train_model(streams, device, a.steps, a.batch, seed=a.seed)
    cal = calibrate(model, device, val)
    print(f"Calibration on normal validation data: median={cal['median']:.4f}  p99={cal['p99']:.4f}  (n={int(cal['n'])})")
    res = evaluate_synthetic(model, cal, device, val)
    print_auc_table(res)
    meta = {"source": "synthetic", "input_mode": "detections", "steps": a.steps, "n_streams": a.streams,
            "auc": {k: {n: (0.0 if math.isnan(x) else float(x)) for n, x in v.items()} for k, v in res.items()}}
    save_checkpoint(Path(a.out), model, cal, meta)
    print(f"\nSaved {a.out}\nNOTE: this checkpoint is trained on SYNTHETIC data - retrain on your own footage for the final system.")


def cmd_train(a) -> None:
    device = pick_device(a.device)
    streams = list(load_npz_dir(Path(a.data)).values())
    model, val = train_model(streams, device, a.steps, a.batch, seed=a.seed)
    cal = calibrate(model, device, val, a.target_fpr)
    print(f"Calibration on normal validation data: median={cal['median']:.4f}  p99={cal['p99']:.4f}  (n={int(cal['n'])})")
    save_checkpoint(Path(a.out), model, cal, {"source": "real", "input_mode": npz_dir_mode(Path(a.data)),
                                              "steps": a.steps, "n_streams": len(streams)})
    print(f"Saved {a.out}")


def cmd_eval(a) -> None:
    device = pick_device(a.device)
    model, cal, meta = load_checkpoint(Path(a.ckpt), device)
    data = load_npz_dir(Path(a.data))
    labels_json = json.loads(Path(a.labels).read_text()) if a.labels else {}
    labels_json = {Path(k).stem: v for k, v in labels_json.items()}
    all_s, all_l = [], []
    for name, frames in data.items():
        raw, act = stream_raw_scores(model, device, frames)
        s = scores_from_raw(raw, act, cal)
        lab = np.zeros(len(frames), np.int8)
        for lo, hi in labels_json.get(name, []):
            lab[int(lo * STEP_HZ):int(hi * STEP_HZ) + 1] = 1
        keep = np.isfinite(raw)
        auc = auc_score(s[keep], lab[keep])
        print(f"  {name:<30} steps={len(frames):5d}  anomalous={int(lab.sum()):4d}  max score={np.nanmax(s):.2f}  AUC={auc:.3f}")
        all_s.append(s[keep]); all_l.append(lab[keep])
    s, l = np.concatenate(all_s), np.concatenate(all_l)
    print(f"\nOverall frame-level AUC: {auc_score(s, l):.3f}   (alert threshold 0.5 -> "
          f"false-alarm rate {np.mean(s[l == 0] >= 0.5):.1%}, detection rate {np.mean(s[l == 1] >= 0.5):.1%})")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, steps=3000):
        sp.add_argument("--device", default="auto")
        sp.add_argument("--steps", type=int, default=steps)
        sp.add_argument("--batch", type=int, default=16)
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--out", default=str(DEFAULT_CKPT))

    s = sub.add_parser("synthetic-demo", help="train on a synthetic world and print an AUC benchmark")
    common(s, 1500)
    s.add_argument("--streams", type=int, default=16)
    s.add_argument("--stream-len", type=int, default=500)
    s.set_defaults(fn=cmd_synthetic_demo)

    e = sub.add_parser("extract", help="videos -> YOLO/ByteTrack -> tensors (.npz)")
    e.add_argument("--videos", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--model", default=str(BASE_DIR / "yolov8n.pt"))
    e.add_argument("--imgsz", type=int, default=640)
    e.add_argument("--device", default="auto")
    e.add_argument("--mode", choices=["detections", "camera"], default="detections")
    e.set_defaults(fn=cmd_extract)

    t = sub.add_parser("train", help="train on extracted NORMAL footage and calibrate")
    common(t)
    t.add_argument("--data", required=True)
    t.add_argument("--target-fpr", type=float, default=0.01)
    t.set_defaults(fn=cmd_train)

    v = sub.add_parser("eval", help="AUC on labelled test clips")
    v.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    v.add_argument("--data", required=True)
    v.add_argument("--labels")
    v.add_argument("--device", default="auto")
    v.set_defaults(fn=cmd_eval)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
