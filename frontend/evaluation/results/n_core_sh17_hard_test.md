# Evaluation: n_core_sh17_hard on the test split

- Dataset version: `33a0cf27bb90` (profile `core_sh17_hard`)
- Images: 200
- Weights SHA256: `57960c425e5e63e3cb666d566ac96990abee39c38af5dfc2cd04c2442121049d`
- Settings: {"imgsz": 960, "batch": 16, "conf": 0.001, "iou": 0.6}
- Evaluated at: 2026-12-02T09:39:29+00:00

| Class | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| **all** | 1188 | 0.907 | 0.874 | 0.906 | 0.700 |
| person | 481 | 0.955 | 0.929 | 0.958 | 0.788 |
| helmet | 294 | 0.937 | 0.850 | 0.894 | 0.724 |
| vest | 340 | 0.943 | 0.926 | 0.954 | 0.759 |
| forklift | 73 | 0.794 | 0.790 | 0.817 | 0.529 |

Speed per image on `0` (not a deployment benchmark): preprocess 2.8 ms, inference 8.6 ms, postprocess 1.7 ms.

Small classes have few instances, so their numbers are noisy.
