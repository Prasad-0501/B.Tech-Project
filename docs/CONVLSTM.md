# ConvLSTM in this project (how it works now)

**Decision path:** YOLO + ByteTrack -> kinematic rules (zones, dwell, speed, posture, multi-person interaction)
**+ trained ConvLSTM anomaly score** (`modules/convlstm_anomaly.py`) -> M4 fusion -> M5 dispatcher.

## What the ConvLSTM does
A ConvLSTM is trained on NORMAL footage only to predict the next 64x64 frame. At run time the prediction error
(median of the last 5 steps, 10 Hz, calibrated so 0.5 = 99th percentile of normal) is the anomaly score (0..1).
Score >= 0.80 raises the learned behaviour class `ANOMALOUS_MOTION`. No checkpoint -> score is 0 and disabled
(never random output).

Input modes (stored in the checkpoint):
* `detections` - boxes/speed/posture from YOLO tracks (default, needs little data)
* `camera`     - raw camera frame, no YOLO; brightness/contrast invariant (your "decoupled from YOLO" idea)

## Train / evaluate
    python train_convlstm.py synthetic-demo                      # 2-3 min on a GPU, writes models/convlstm_ae.pt
    python train_convlstm.py extract --videos data/normal --out data/normal_t [--mode camera]
    python train_convlstm.py train   --data data/normal_t --steps 3000
    python train_convlstm.py extract --videos data/test --out data/test_t [--mode camera]
    python train_convlstm.py eval    --data data/test_t --labels data/labels.json
labels.json: {"clip1": [[12.0, 18.5]], "clip2": []}   (anomalous seconds)

## Supervised classifier (modules/convlstm_net.py)
Experimental, OFF by default (`M2_ENABLE_SUPERVISED_NET=1` to enable, advisory only). Measured problems:
a frozen picture was classified RUNNING_FLEEING (76%); dimming a clip flipped NORMAL_WALKING -> THEFT; the
"theft" training range (frames 215-245 of the phone-snatch video) straddles a camera cut.
