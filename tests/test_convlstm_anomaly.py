"""
Tests for the trained ConvLSTM anomaly module and the update() de-duplication fix.
Run:  python tests/test_convlstm_anomaly.py      (or: pytest tests/test_convlstm_anomaly.py)
"""

import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from modules.convlstm_anomaly import (  # noqa: E402
    GRID, STEP_HZ, ConvLSTMAnomalyDetector, ConvLSTMPredictor, TensorBuilder,
    load_checkpoint, normalize_score, save_checkpoint,
)

PERSON = lambda tid, x, y=300, h=160, conf=0.9: {  # noqa: E731
    "track_id": tid, "class_name": "Person", "confidence": conf,
    "bbox": [x - h // 5, y - h // 2, x + h // 5, y + h // 2], "centroid": [x, y]}


def _tmp_ckpt(path: Path, cal=None, meta=None) -> Path:
    torch.manual_seed(0)
    save_checkpoint(path, ConvLSTMPredictor(), cal or {"median": 0.001, "p99": 0.02}, meta or {"source": "test"})
    return path


def _textured_frames(n=8, seed=0):
    rng = np.random.default_rng(seed)
    base = (rng.random((120, 160)) * 160 + 40).astype(np.uint8)
    out = []
    for i in range(n):
        f = base.copy()
        f[40:70, 10 + 10 * i:40 + 10 * i] = 250                 # a bright block moving right
        out.append(np.stack([f, f, f], -1))
    return out


def test_tensor_builder_channels():
    b = TensorBuilder()
    x0 = b.build([PERSON(1, 100)], 640, 480, 0.0)
    x1 = b.build([PERSON(1, 160)], 640, 480, 0.1)          # moved 60 px in 0.1 s = 3.75 body-heights/s
    assert x0.shape == (3, GRID, GRID) and x0.dtype == np.float32
    assert x0[0].max() > 0.5 and x0[1].max() < 0.05          # presence yes, no velocity on first sight
    assert x1[1].max() > 0.3                                  # velocity channel reacts
    assert 0.0 <= x1.min() and x1.max() <= 1.0
    assert b.build([], 640, 480, 0.2).max() == 0.0            # empty scene -> empty tensor


def test_tensor_builder_ignores_non_tracked_classes():
    x = TensorBuilder().build([{"track_id": 1, "class_name": "Bottle", "confidence": 0.9,
                                "bbox": [10, 10, 60, 90]}], 640, 480, 0.0)
    assert x.max() == 0.0


def test_model_shapes_and_streaming_equals_sequence():
    torch.manual_seed(0)
    m = ConvLSTMPredictor().eval()
    seq = torch.rand(2, 6, 3, GRID, GRID)
    with torch.no_grad():
        full = m(seq)
        st = m.init_state(2, GRID, seq.device)
        step_preds = []
        for t in range(5):
            p, st = m.step(seq[:, t], st)
            step_preds.append(p)
    assert full.shape == (2, 5, 3, GRID, GRID)
    assert torch.allclose(full, torch.stack(step_preds, 1), atol=1e-5)   # streaming == training forward


def test_checkpoint_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        p = _tmp_ckpt(Path(d) / "m.pt")
        model, cal, meta = load_checkpoint(p, torch.device("cpu"))
        assert cal["p99"] == 0.02 and meta["source"] == "test"
        assert model(torch.rand(1, 3, 3, GRID, GRID)).shape == (1, 2, 3, GRID, GRID)


def test_untrained_reports_disabled_not_random():
    det = ConvLSTMAnomalyDetector(checkpoint=Path("/nonexistent/none.pt"))
    for i in range(30):
        r = det.update([PERSON(1, 100 + 5 * i)], 640, 480, ts=i * 0.1)
    assert r["trained"] is False and r["ready"] is False and r["score"] == 0.0


def test_fixed_step_rate_independent_of_call_rate():
    with tempfile.TemporaryDirectory() as d:
        det = ConvLSTMAnomalyDetector(checkpoint=_tmp_ckpt(Path(d) / "m.pt"), device="cpu")
        steps = 0
        for i in range(300):                                   # called at 100 Hz for 3 s
            r = det.update([PERSON(1, 100 + i)], 640, 480, ts=i * 0.01)
            steps += int(r["stepped"])
        assert 28 <= steps <= 31, steps                        # ~10 Hz -> ~30 steps


def test_stall_resets_state():
    with tempfile.TemporaryDirectory() as d:
        det = ConvLSTMAnomalyDetector(checkpoint=_tmp_ckpt(Path(d) / "m.pt"), device="cpu")
        for i in range(40):
            det.update([PERSON(1, 100)], 640, 480, ts=i * 0.1)
        r = det.update([PERSON(1, 100)], 640, 480, ts=40 * 0.1 + 5.0)   # 5 s stall
        assert r["ready"] is False                              # warming up again after reset


def test_score_normalisation_is_monotonic_and_anchored():
    cal = {"median": 0.01, "p99": 0.05}
    assert normalize_score(0.0, cal) == 0.0
    assert abs(normalize_score(0.05, cal) - 0.5) < 1e-9        # p99 of normal -> 0.5
    assert normalize_score(0.5, cal) > normalize_score(0.1, cal) > normalize_score(0.05, cal)


def test_analyzer_processes_each_detection_set_once():
    from modules.m2_behavior_zones import YOLOConvLSTMBehaviorAnalyzer
    a = YOLOConvLSTMBehaviorAnalyzer(convlstm_checkpoint=Path("/nonexistent/none.pt"))
    dets = [PERSON(7, 300)]
    r1 = a.update(dets, 640, 480, det_version=5)
    n1 = len(a.trajectories[7])
    r2 = a.update(dets, 640, 480, det_version=5)               # same version: video + telemetry both ask
    assert r2 is r1 and len(a.trajectories[7]) == n1
    a.update(dets, 640, 480, det_version=6)                    # new detections -> processed
    assert len(a.trajectories[7]) == n1 + 1
    a.update(dets, 640, 480)                                   # legacy callers (no version) still work
    assert len(a.trajectories[7]) == n1 + 2


def test_untrained_analyzer_keeps_rule_based_behaviour():
    from modules.m2_behavior_zones import YOLOConvLSTMBehaviorAnalyzer
    a = YOLOConvLSTMBehaviorAnalyzer(convlstm_checkpoint=Path("/nonexistent/none.pt"))
    r = a.update([PERSON(1, 150, 250)], 640, 480)               # inside default 'vault' zone
    assert r["primary_behavior"] == "RESTRICTED_INTRUSION"
    assert r["spatiotemporal_anomaly"] == 0.0 and r["convlstm_trained"] is False


def test_regression_convlstm_net_imports_and_runs():
    """The original crash: `Any` was not imported in convlstm_net.py -> NameError on import."""
    from modules.convlstm_net import ConvLSTMBehaviorClassifier
    net = ConvLSTMBehaviorClassifier().eval()
    out = net.predict_sequence(np.random.rand(16, 3, 64, 64).astype(np.float32))
    assert set(out) >= {"predicted_class", "confidence", "probabilities", "feature_heatmap"}


def test_camera_builder_is_brightness_invariant_and_frozen_has_no_motion():
    from modules.convlstm_anomaly import CameraTensorBuilder
    frames = _textured_frames()

    def run(fn):
        b = CameraTensorBuilder()
        return np.stack([b.build(fn(f)) for f in frames])

    ref = run(lambda f: f)
    dim = run(lambda f: (f * 0.6).astype(np.uint8))
    assert np.abs(ref - dim).mean() < 0.02                      # dimming the scene must not change the input
    b = CameraTensorBuilder()
    frozen = np.stack([b.build(frames[0]) for _ in range(8)])
    assert frozen[:, 1:].max() == 0.0 and ref[1:, 1:].max() > 0.2


def test_camera_mode_detector():
    with tempfile.TemporaryDirectory() as d:
        ck = _tmp_ckpt(Path(d) / "m.pt", meta={"source": "test", "input_mode": "camera"})
        det = ConvLSTMAnomalyDetector(checkpoint=ck, device="cpu")
        assert det.mode == "camera"
        assert det.update([], 640, 480, ts=0.0)["stepped"] is False         # no frame -> nothing to do
        frames, ready = _textured_frames(30), False
        for i, f in enumerate(frames):
            r = det.update([], 640, 480, ts=i * 0.1, camera_frame=f)
            ready = ready or r["ready"]
        assert ready and 0.0 <= r["score"] <= 1.0


def test_update_calling_conventions():
    from modules.m2_behavior_zones import YOLOConvLSTMBehaviorAnalyzer
    dets = [PERSON(1, 300)]
    frame = _textured_frames(1)[0]
    for call in (lambda a: a.update(dets, 640, 480),                           # legacy positional
                 lambda a: a.update(frame, dets),                              # frame first
                 lambda a: a.update(camera_frame=frame, detections=dets, frame_w=640, frame_h=480),
                 lambda a: a.update(camera_frame=frame, detections=None)):     # frame only
        a = YOLOConvLSTMBehaviorAnalyzer(convlstm_checkpoint=Path("/nonexistent/none.pt"))
        r = call(a)
        assert "primary_behavior" in r and "class_probabilities" in r


def test_supervised_net_is_off_by_default_and_advisory():
    from modules.m2_behavior_zones import YOLOConvLSTMBehaviorAnalyzer
    a = YOLOConvLSTMBehaviorAnalyzer(convlstm_checkpoint=Path("/nonexistent/none.pt"))
    r = a.update([PERSON(1, 300)], 640, 480)
    assert a.net is None and r["supervised_net"]["enabled"] is False


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        t0 = time.time()
        fn()
        print(f"PASS  {fn.__name__}  ({time.time() - t0:.2f}s)")
    print(f"\n{len(fns)} tests passed")
