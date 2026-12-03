# Evaluation: n_core_sh17_neg on the val split

- Dataset version: `5b040e8b8a38` (profile `core_sh17_neg`)
- Images: 160
- Weights SHA256: `c2cc92d3a8833e3d4b1fa48aceaaccab04c1df0549df36874472df63391e486b`
- Settings: {"imgsz": 960, "batch": 16, "conf": 0.001, "iou": 0.6}
- Evaluated at: 2026-12-03T05:36:59+00:00

| Class | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| **all** | 887 | 0.938 | 0.913 | 0.947 | 0.743 |
| person | 338 | 0.966 | 0.962 | 0.983 | 0.862 |
| helmet | 236 | 0.940 | 0.860 | 0.894 | 0.740 |
| vest | 254 | 0.979 | 0.932 | 0.973 | 0.787 |
| forklift | 59 | 0.868 | 0.898 | 0.937 | 0.584 |

Speed per image on `0` (not a deployment benchmark): preprocess 3.0 ms, inference 9.1 ms, postprocess 2.0 ms.

Small classes have few instances, so their numbers are noisy.
