# Evaluation: n_core_sh17_hard on the val split

- Dataset version: `33a0cf27bb90` (profile `core_sh17_hard`)
- Images: 160
- Weights SHA256: `57960c425e5e63e3cb666d566ac96990abee39c38af5dfc2cd04c2442121049d`
- Settings: {"imgsz": 960, "batch": 16, "conf": 0.001, "iou": 0.6}
- Evaluated at: 2026-12-02T09:39:15+00:00

| Class | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| **all** | 887 | 0.972 | 0.905 | 0.945 | 0.743 |
| person | 338 | 0.980 | 0.950 | 0.979 | 0.844 |
| helmet | 236 | 0.965 | 0.828 | 0.900 | 0.751 |
| vest | 254 | 0.987 | 0.925 | 0.962 | 0.781 |
| forklift | 59 | 0.955 | 0.915 | 0.938 | 0.595 |

Speed per image on `0` (not a deployment benchmark): preprocess 2.8 ms, inference 9.7 ms, postprocess 1.6 ms.

Small classes have few instances, so their numbers are noisy.
