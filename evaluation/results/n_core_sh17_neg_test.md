# Evaluation: n_core_sh17_neg on the test split

- Dataset version: `5b040e8b8a38` (profile `core_sh17_neg`)
- Images: 200
- Weights SHA256: `c2cc92d3a8833e3d4b1fa48aceaaccab04c1df0549df36874472df63391e486b`
- Settings: {"imgsz": 960, "batch": 16, "conf": 0.001, "iou": 0.6}
- Evaluated at: 2026-12-03T05:37:13+00:00

| Class | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| **all** | 1188 | 0.936 | 0.847 | 0.905 | 0.702 |
| person | 481 | 0.988 | 0.904 | 0.966 | 0.802 |
| helmet | 294 | 0.968 | 0.830 | 0.894 | 0.724 |
| vest | 340 | 0.981 | 0.900 | 0.954 | 0.760 |
| forklift | 73 | 0.806 | 0.753 | 0.807 | 0.521 |

Speed per image on `0` (not a deployment benchmark): preprocess 2.8 ms, inference 8.4 ms, postprocess 1.8 ms.

Small classes have few instances, so their numbers are noisy.
