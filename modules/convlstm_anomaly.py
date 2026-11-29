"""
Trained ConvLSTM Spatiotemporal Anomaly Detector  (replaces the random-weight ConvLSTM)
=======================================================================================
Idea (standard video-anomaly-detection paradigm):
    Train a ConvLSTM to PREDICT THE NEXT FRAME of the scene on NORMAL footage only.
    At run time, a large prediction error means "this motion is not what normal
    looks like"  ->  anomaly score.  Nothing about anomalies is needed for training.

Input representation (built from YOLO + ByteTrack detections, 3 x 64 x 64):
    ch0  presence  : filled ellipse per tracked object, intensity = detection confidence
    ch1  velocity  : same ellipse, intensity = speed in BODY-HEIGHTS/s  (camera-distance invariant)
    ch2  posture   : same ellipse, intensity = bbox aspect ratio h/w     (falls / crouching)

Two interchangeable input modes (same 3 x 64 x 64 shape, chosen by the checkpoint):
    "detections" : the YOLO-derived tensor above (scene/lighting invariant -> best for small data)
    "camera"     : straight from the raw camera frame, no YOLO needed  (see CameraTensorBuilder)

Temporal sampling is FIXED at STEP_HZ (default 10 Hz) both in training and at run time,
so the learned dynamics do not depend on your machine's FPS.

Files:
    models/convlstm_ae.pt   checkpoint (weights + score calibration), made by train_convlstm.py
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = Path(os.environ.get("M2_CONVLSTM_MODEL", str(BASE_DIR / "models" / "convlstm_ae.pt")))

GRID = 64
CHANNELS = 3
STEP_HZ = 10.0          # model cadence (training == inference)
SEQ_LEN = 24            # training window length (2.4 s of context)
TOPK = 48               # anomaly = mean of the K worst-predicted pixels
SUSTAIN = 5             # ...then the MEDIAN of the last 5 steps (0.5 s): one-frame detector glitches are ignored
BORDER = 3              # ignore outer cells (objects entering/leaving are unpredictable)
FG_THRESH = 0.05
TRACKED_CLASSES = {"Person", "Bicycle", "Car", "Motorcycle", "Bus", "Truck"}


# ---------------------------------------------------------------------------
# 1. Detections -> 3 x 64 x 64 tensor
# ---------------------------------------------------------------------------
class TensorBuilder:
    """Stateful (keeps per-track speed). Same class is used for training AND inference."""

    def __init__(self, grid: int = GRID, classes=TRACKED_CLASSES,
                 max_speed_bh: float = 4.0, max_ar: float = 3.0):
        self.grid = grid
        self.classes = set(classes)
        self.max_speed_bh = max_speed_bh
        self.max_ar = max_ar
        self._last: Dict[int, Tuple[float, float, float, float]] = {}

    def reset(self) -> None:
        self._last.clear()

    def build(self, detections: Sequence[Dict[str, Any]], frame_w: int, frame_h: int, t: float) -> np.ndarray:
        g = self.grid
        out = np.zeros((CHANNELS, g, g), np.float32)
        sx, sy = g / float(max(1, frame_w)), g / float(max(1, frame_h))

        for d in detections:
            if d.get("class_name") not in self.classes:
                continue
            x1, y1, x2, y2 = d["bbox"]
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            tid = int(d.get("track_id", -1))

            speed = 0.0
            prev = self._last.get(tid)
            if prev is not None:
                dt = t - prev[0]
                if dt > 1e-3:
                    inst = math.hypot(cx - prev[1], cy - prev[2]) / dt / bh   # body-heights / s
                    speed = 0.5 * prev[3] + 0.5 * inst
                else:
                    speed = prev[3]
            self._last[tid] = (t, cx, cy, speed)

            centre = (int(round(cx * sx)), int(round(cy * sy)))
            axes = (max(1, int(round(bw * 0.5 * sx))), max(1, int(round(bh * 0.5 * sy))))
            vals = (float(d.get("confidence", 1.0)),
                    min(1.0, speed / self.max_speed_bh),
                    min(1.0, (bh / bw) / self.max_ar))
            for ch, v in enumerate(vals):
                cv2.ellipse(out[ch], centre, axes, 0, 0, 360, v, -1)

        # forget tracks not seen for 2 s
        if self._last:
            self._last = {k: v for k, v in self._last.items() if t - v[0] < 2.0}

        out = cv2.GaussianBlur(out.transpose(1, 2, 0), (3, 3), 0.8).transpose(2, 0, 1)
        return np.ascontiguousarray(out, dtype=np.float32)


class CameraTensorBuilder:
    """
    Direct-from-camera motion tensor (no detector). Illumination-robust on purpose:
        ch0  scene structure : grayscale normalised to zero-mean / fixed-contrast, so a global brightness or
                               contrast change (dusk, auto-exposure, lights on/off) leaves the tensor unchanged
        ch1  |I_t - I_(t-1)| : instantaneous motion        (x4 gain)
        ch2  |I_t - I_(t-3)| : multi-step motion persistence (x4 gain)
    """

    def __init__(self, grid: int = GRID, gain: float = 4.0):
        self.grid, self.gain = grid, gain
        self.reset()

    def reset(self) -> None:
        self._prev: Optional[np.ndarray] = None
        self._lag: deque = deque(maxlen=3)

    def build(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        g = cv2.resize(gray, (self.grid, self.grid), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        g = np.clip((g - float(g.mean())) / (float(g.std()) + 0.02) * 0.15 + 0.5, 0.0, 1.0)
        prev = g if self._prev is None else self._prev
        d1 = np.abs(g - prev)
        d3 = np.abs(g - self._lag[0]) if len(self._lag) == 3 else d1
        self._prev = g
        self._lag.append(g)
        return np.stack([g, np.clip(d1 * self.gain, 0, 1), np.clip(d3 * self.gain, 0, 1)]).astype(np.float32)


def quantize(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def dequantize(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float32) / 255.0


# ---------------------------------------------------------------------------
# 2. Model: ConvLSTM next-frame predictor
# ---------------------------------------------------------------------------
class ConvLSTMCell(nn.Module):
    def __init__(self, in_ch: int, hid_ch: int, k: int = 3):
        super().__init__()
        self.hid = hid_ch
        self.conv = nn.Conv2d(in_ch + hid_ch, 4 * hid_ch, k, padding=k // 2)
        nn.init.zeros_(self.conv.bias)
        with torch.no_grad():
            self.conv.bias[hid_ch:2 * hid_ch] = 1.0   # forget-gate bias: remember by default

    def init_state(self, batch: int, h: int, w: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
        z = torch.zeros(batch, self.hid, h, w, device=device)
        return z, z.clone()

    def forward(self, x, state):
        h, c = state
        i, f, g, o = torch.chunk(self.conv(torch.cat([x, h], 1)), 4, dim=1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class ConvLSTMPredictor(nn.Module):
    """x_t -> encoder -> 2x ConvLSTM -> decoder -> residual -> prediction of x_{t+1}."""

    def __init__(self, in_ch: int = CHANNELS, base: int = 16, hidden: int = 32, layers: int = 2):
        super().__init__()
        self.cfg = dict(in_ch=in_ch, base=base, hidden=hidden, layers=layers)
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, 2, 1), nn.ReLU(True),
            nn.Conv2d(base, hidden, 3, 2, 1), nn.ReLU(True))
        self.cells = nn.ModuleList([ConvLSTMCell(hidden, hidden) for _ in range(layers)])
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(hidden, base, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(base, in_ch, 4, 2, 1))

    def init_state(self, batch: int, size: int, device):
        s = size // 4
        return [c.init_state(batch, s, s, device) for c in self.cells]

    def step(self, x, states):
        z = self.enc(x)
        new = []
        for cell, st in zip(self.cells, states):
            h, c = cell(z, st)
            new.append((h, c))
            z = h
        return x + self.dec(z), new          # residual: predict the CHANGE

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """seq (B,T,C,H,W) -> predictions of frames 1..T-1  (B,T-1,C,H,W)."""
        B, T = seq.shape[:2]
        states = self.init_state(B, seq.shape[-1], seq.device)
        preds = []
        for t in range(T - 1):
            p, states = self.step(seq[:, t], states)
            preds.append(p)
        return torch.stack(preds, 1)


def weighted_mse(pred: torch.Tensor, target: torch.Tensor, cur: torch.Tensor, fg_weight: float = 20.0):
    """Frames are mostly empty; up-weight foreground pixels so the model can't win by predicting zeros."""
    fg = ((target > 0.02) | (cur > 0.02)).float()
    return ((1.0 + fg_weight * fg) * (pred - target) ** 2).mean()


def topk_score(err_map: torch.Tensor, k: int = TOPK, border: int = BORDER) -> torch.Tensor:
    """err_map (...,H,W) -> mean of the k largest errors inside the border-cropped area."""
    e = err_map[..., border:-border, border:-border].flatten(-2)
    return e.topk(min(k, e.shape[-1]), dim=-1).values.mean(-1)


def rolling_sustained(raws: np.ndarray, k: int = SUSTAIN) -> np.ndarray:
    """Median of the last k finite raw errors (NaN while warming up). Used identically at run time and in calibration."""
    out = np.full(len(raws), np.nan, np.float32)
    for i in range(len(raws)):
        w = raws[max(0, i - k + 1): i + 1]
        w = w[np.isfinite(w)]
        if len(w):
            out[i] = np.median(w)
    return out


def normalize_score(raw: float, cal: Dict[str, float]) -> float:
    """raw error -> [0,1].  0.5 == the 99th percentile of NORMAL footage."""
    med, p99 = cal["median"], cal["p99"]
    r = max(0.0, raw - med) / max(1e-9, p99 - med)
    return (r * r) / (1.0 + r * r)


# ---------------------------------------------------------------------------
# 3. Streaming scorer (shared by training-time calibration, evaluation and run time)
# ---------------------------------------------------------------------------
class StreamingScorer:
    def __init__(self, model: ConvLSTMPredictor, device, warmup: int = 8,
                 refresh_every: int = 100, prime: int = 12):
        self.model, self.device = model, device
        self.warmup, self.refresh_every, self.prime = warmup, refresh_every, prime
        self.reset()

    def reset(self) -> None:
        self.states = None
        self._pred = None
        self._since = 0
        self._active_prev = False
        self._buf: deque = deque(maxlen=self.prime)

    @torch.inference_mode()
    def step(self, x_np: np.ndarray) -> Tuple[Optional[float], Optional[np.ndarray], bool]:
        """Returns (raw_error | None while warming up, error_map (H,W) | None, scene_active)."""
        xt = torch.from_numpy(x_np).to(self.device).unsqueeze(0)
        active = bool(x_np[0].max() > FG_THRESH)
        raw, emap = None, None
        if self._pred is not None and self._since >= self.warmup:
            err = ((self._pred - xt) ** 2).sum(1)[0]
            emap = err.cpu().numpy()
            raw = float(topk_score(err)) if (active or self._active_prev) else 0.0
        self._active_prev = active

        if self.states is None:
            self.states = self.model.init_state(1, xt.shape[-1], self.device)
        self._buf.append(xt)
        self._pred, self.states = self.model.step(xt, self.states)
        self._since += 1
        if self._since >= self.refresh_every:       # keep state distribution close to training (T<=24)
            self._reprime()
        return raw, emap, active

    @torch.inference_mode()
    def _reprime(self) -> None:
        states = self.model.init_state(1, GRID, self.device)
        pred = None
        for x in self._buf:
            pred, states = self.model.step(x, states)
        self.states, self._pred, self._since = states, pred, len(self._buf)


def stream_raw_scores(model, device, frames_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Run a whole stream (N,3,H,W uint8) through the streaming scorer.
    Returns raw error per step (NaN during warm-up) and a boolean 'scene active' per step."""
    sc = StreamingScorer(model, device)
    raws = np.full(len(frames_u8), np.nan, np.float32)
    act = np.zeros(len(frames_u8), bool)
    for i, f in enumerate(frames_u8):
        r, _, a = sc.step(dequantize(f))
        act[i] = a
        if r is not None:
            raws[i] = r
    return raws, act


# ---------------------------------------------------------------------------
# 4. Checkpoint I/O
# ---------------------------------------------------------------------------
def save_checkpoint(path: Path, model: ConvLSTMPredictor, calibration: Dict[str, float], meta: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": model.cfg,
                "calibration": {k: float(v) for k, v in calibration.items()}, "meta": meta}, path)


def load_checkpoint(path: Path, device) -> Tuple[ConvLSTMPredictor, Dict[str, float], Dict[str, Any]]:
    ck = torch.load(path, map_location=device, weights_only=True)
    model = ConvLSTMPredictor(**ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck["calibration"], ck.get("meta", {})


def pick_device(pref: str = "auto"):
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


# ---------------------------------------------------------------------------
# 5. Run-time detector used by Module 2
# ---------------------------------------------------------------------------
class ConvLSTMAnomalyDetector:
    """
    update(detections, frame_w, frame_h, ts) -> dict(score, raw_error, ready, trained, error_map, presence, ...)
    * steps the network at STEP_HZ regardless of how often it is called (cached in between)
    * without a checkpoint it reports trained=False and score=0 (no fake/random output)
    """

    def __init__(self, checkpoint: Optional[Path] = None, device: str = "auto",
                 step_hz: float = STEP_HZ, smooth: float = 0.5):
        self.step_dt = 1.0 / step_hz
        self.smooth = smooth
        self.builder = TensorBuilder()
        self.cam_builder = CameraTensorBuilder()
        self.mode = "detections"
        self.trained = False
        self.cal: Dict[str, float] = {}
        self.meta: Dict[str, Any] = {}
        self.scorer: Optional[StreamingScorer] = None
        self._lock = threading.Lock()
        self._last_t: Optional[float] = None
        self._ema = 0.0
        self._recent: deque = deque(maxlen=SUSTAIN)
        self._last_result = self._empty_result()

        ckpt = Path(checkpoint) if checkpoint is not None else DEFAULT_CKPT
        if ckpt.is_file():
            try:
                self.device = pick_device(device)
                model, self.cal, self.meta = load_checkpoint(ckpt, self.device)
                self.scorer = StreamingScorer(model, self.device)
                self.mode = str(self.meta.get("input_mode", "detections"))
                self.trained = True
                print(f"[ConvLSTM] Loaded {ckpt.name} (data: {self.meta.get('source', '?')}, input: {self.mode}, "
                      f"p99 raw={self.cal['p99']:.4f}, device={self.device})", flush=True)
            except Exception as exc:
                print(f"[ConvLSTM] Failed to load {ckpt}: {exc}", flush=True)
        else:
            print(f"[ConvLSTM] No checkpoint at {ckpt} -> anomaly score disabled. "
                  f"Run: python train_convlstm.py synthetic-demo   (or train on your own footage)", flush=True)

    def _empty_result(self) -> Dict[str, Any]:
        z = np.zeros((GRID, GRID), np.float32)
        return {"score": 0.0, "raw_error": 0.0, "ready": False, "trained": self.trained if hasattr(self, "trained") else False,
                "stepped": False, "error_map": z, "presence": z, "latency_ms": 0.0}

    def reset(self) -> None:
        with self._lock:
            self.builder.reset()
            self.cam_builder.reset()
            if self.scorer:
                self.scorer.reset()
            self._last_t, self._ema = None, 0.0
            self._recent.clear()
            self._last_result = self._empty_result()

    def update(self, detections: Sequence[Dict[str, Any]], frame_w: int, frame_h: int, ts: float,
               camera_frame: Optional[np.ndarray] = None) -> Dict[str, Any]:
        with self._lock:
            if self.mode == "camera" and camera_frame is None:      # nothing to look at yet
                res = dict(self._last_result)
                res["stepped"] = False
                return res
            if self._last_t is not None:
                gap = ts - self._last_t
                if gap < self.step_dt * 0.98:                  # not time for a new step yet
                    res = dict(self._last_result)
                    res["stepped"] = False
                    return res
                if gap > 1.5 or gap < 0:                       # stall / source switch / clock jump
                    self.builder.reset()
                    self.cam_builder.reset()
                    if self.scorer:
                        self.scorer.reset()
                    self._ema = 0.0
                    self._recent.clear()
            self._last_t = ts

            t0 = time.perf_counter()
            if self.mode == "camera":
                x = self.cam_builder.build(camera_frame)
            else:
                x = self.builder.build(detections, frame_w, frame_h, ts)
            res = self._empty_result()
            res["presence"] = x[0]
            res["trained"] = self.trained
            res["stepped"] = True

            if self.scorer is not None:
                raw, emap, _ = self.scorer.step(x)
                if raw is not None:
                    self._recent.append(raw)
                    sustained = float(np.median(self._recent))
                    res.update(ready=True, raw_error=sustained,
                               score=round(float(normalize_score(sustained, self.cal)), 3))
                    ref = max(1e-9, 2.0 * self.cal["p99"])
                    res["error_map"] = np.clip(emap / ref, 0.0, 1.0).astype(np.float32)
            res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            self._last_result = res
            return dict(res)
